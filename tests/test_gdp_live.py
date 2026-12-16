import json, numpy as np, pandas as pd, pytest
from pipeline import gdp_live as G, nowcast_run as R
from tests.test_nowcast import make

def test_live_targets_follow_the_calendar():
    q = lambda s: pd.Period(s, "Q")
    # 20 Nov 2026: Sep quarter ended, GDP not out -> previous Sep, current Dec, next Mar
    t = R.live_targets(q("2026Q2"), pd.Timestamp("2026-11-20"))
    assert {h: str(x[0]) for h, x in t.items()} == {"prev": "2026Q3", "now": "2026Q4", "next": "2027Q1"}
    # 2 Dec 2026 after the print: no unpublished previous quarter
    t = R.live_targets(q("2026Q3"), pd.Timestamp("2026-12-02"))
    assert "prev" not in t and str(t["now"][0]) == "2026Q4" and str(t["next"][0]) == "2027Q1"
    # 5 Jan 2027: Dec quarter ended, unpublished
    t = R.live_targets(q("2026Q3"), pd.Timestamp("2027-01-05"))
    assert str(t["prev"][0]) == "2026Q4" and str(t["now"][0]) == "2027Q1"

def test_yoy_uses_published_quarters_then_estimates():
    g = pd.Series([0.5, 0.5, 0.5, 0.5], index=pd.period_range("2026Q1", periods=4, freq="Q"))
    L = {"now": {"target": "2027Q1", "point": 1.0}}
    R.add_yoy(g, L)
    assert L["now"]["yoy"] == pytest.approx(((1.005 ** 3) * 1.01 - 1) * 100, abs=0.01)
    L = {"next": {"target": "2027Q3", "point": 1.0}}           # needs 2027Q1-Q2 estimates that are not there
    R.add_yoy(g, L); assert L["next"]["yoy"] is None

@pytest.fixture(scope="module")
def blob():
    g, panel, specs = make(quarters=122)
    specs = {k: {**v, "group": "good" if k.startswith("good") else "noise"} for k, v in specs.items()}
    gp = g.iloc[:120]
    variants = {k: R.VARIANTS[k] for k in ("combo_trend", "ridge_cv_trend", "trend_only")}
    res = R.run_models(gp, panel, specs, pd.Timestamp("2020-03-05"), start=pd.Period("2008Q1", "Q"), loo=(), profile_offsets=(), variants=variants)
    return gp, panel, specs, json.loads(json.dumps(R.backtest_blob(res, gp), default=float))

def test_backtest_blob_scores_every_model_against_trend_on_common_quarters(blob):
    gp, panel, specs, b = blob
    sc = b["scores"]["combo_trend"]["prev"]
    assert sc["n"] >= 40 and sc["ratio"] < 1          # the synthetic inputs are informative, so the model should beat trend
    assert b["scores"]["trend_only"]["prev"]["ratio"] == pytest.approx(1.0)

def test_build_picks_the_lowest_error_model_and_publishes_benchmark_and_ranges(blob, tmp_path):
    gp, panel, specs, b = blob
    cands = [v for v in ("combo_trend", "ridge_cv_trend")]
    out = G.build(gp, panel, specs, pd.Timestamp("2020-03-05"), blob=b, vint=tmp_path)
    for h, x in out["horizons"].items():
        best = min(cands, key=lambda v: b["scores"][v][h]["rmse"])
        assert x["model"] == best and x["lo"] < x["point"] < x["hi"] and x["range"] == 68 and x["trend"] is not None
    assert set(out["horizons"]) == {"now", "next"} and "last_print" in out      # GDP to 2019Q4 is published by 5 Mar 2020: no previous quarter
    out2 = G.build(gp.iloc[:-1], panel, specs, pd.Timestamp("2020-01-20"), blob=b, vint=tmp_path)
    assert set(out2["horizons"]) == {"prev", "now", "next"} and out2["horizons"]["prev"]["target"] == "2019Q4"
    assert out["backtest"]["models"] and out["backtest"]["actual"]

def test_last_print_compares_the_published_figure_with_the_last_pre_print_estimate(tmp_path):
    g = pd.Series([0.5, 0.3], index=pd.period_range("2026Q2", periods=2, freq="Q"))
    (tmp_path / "2026-11-30.json").write_text(json.dumps({"live": {"m": {"prev": {"target": "2026Q3", "point": 0.29}}}}))
    (tmp_path / "2026-12-01.json").write_text(json.dumps({"live": {"m": {"prev": {"target": "2026Q3", "point": 0.35}}}}))
    (tmp_path / "2026-12-03.json").write_text(json.dumps({"live": {"m": {"prev": {"target": "2026Q3", "point": 9.0}}}}))   # after the print: ignored
    x = G.last_preprint(g, "m", tmp_path)
    assert x["estimate"] == 0.35 and x["vintage"] == "2026-12-01" and x["error"] == pytest.approx(0.05)

def test_daily_never_raises_and_waits_for_a_backtest(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "BACKTEST", tmp_path / "missing.json")
    assert G.daily(pd.Series(dtype=float), pd.Timestamp("2026-12-02"))["status"] == "awaiting_backtest"

def test_build_records_a_daily_vintage_that_last_preprint_can_read(blob, tmp_path):
    gp, panel, specs, b = blob
    out = G.build(gp.iloc[:-1], panel, specs, pd.Timestamp("2020-01-20"), blob=b, vint=tmp_path)
    (tmp_path / "2020-01-20.json").write_text(json.dumps(out["vintage"], default=float))
    x = G.last_preprint(gp, out["horizons"]["prev"]["model"], [tmp_path])
    assert x["quarter"] == "2019Q4" and x["estimate"] == out["horizons"]["prev"]["point"]

def test_ranges_widen_earlier_in_the_quarter():
    blob = {"profile": {"m": [[-105, 0.6], [-15, 0.5], [30, 0.45], [62, 0.4]]}}
    assert G.info_scale(blob, 62, "prev") == pytest.approx(1.0)
    assert G.info_scale(blob, 10, "prev") == pytest.approx(0.45 / 0.4)
    assert G.info_scale({}, 10, "prev") == 1.0

def _raw(adj, **more):
    """A build() result as it looks before anything is removed (invented numbers)."""
    return {"status": "ok", "as_of": "2026-12-03", "inputs": ["nab_trading"], "inputs_not_used_today": ["x"], "vintage": {},
            "horizons": {"now": {"target": "2026Q4", "point": 0.31, "weights": {"nab_trading": 0.4}, "model": "trend_adj",
                                 "adjustment": {"D": -1.11, "beta": 0.1777, "adj": adj, "groups": {"pmi": -1.66, "business": -0.93}, "raw": 12.3, **more}}}}

FORBIDDEN = ("D", "beta", "groups", "groups_withheld", "fade", "applied")

def test_sanitize_publishes_only_direction_and_rounded_size_of_the_adjustment():
    c = G.sanitize(_raw(-0.197))
    assert c["horizons"]["now"]["adjustment"] == {"direction": "leaning weaker", "adj": -0.2}
    s = json.dumps(c)
    for hidden in ("nab_trading", "12.3", "1.11", "0.1777", "1.66", "0.93", "0.197", "inputs", "groups"):
        assert hidden not in s
    assert c["horizons"]["now"]["point"] == 0.31 and "privately" in c["basis"]

@pytest.mark.parametrize("adj,size,direction", [(-0.049, 0.0, "neutral"), (0.0, 0.0, "neutral"), (0.051, 0.1, "leaning stronger"), (-0.6, -0.6, "leaning weaker")])
def test_direction_follows_the_rounded_size(adj, size, direction):
    a = G.public_adjustment({"D": 1.0, "adj": adj})
    assert a == {"direction": direction, "adj": size} and "-0.0" not in json.dumps(a)
    assert G.public_adjustment(a) == a                                      # applying it twice changes nothing

def test_total_adjustment_is_the_faded_one_and_a_missing_index_is_not_called_neutral():
    assert G.public_adjustment({"D": -1.0, "adj": -0.3, "fade": 0.3, "applied": -0.09})["adj"] == -0.1
    assert G.public_adjustment({"D": None, "adj": 0.0}) is None and G.public_adjustment(None) is None

def test_daily_strips_an_old_blended_file_and_the_public_only_result(tmp_path, monkeypatch):
    p = tmp_path / "gdp_blended.json"; p.write_text(json.dumps(_raw(-0.197)))
    monkeypatch.setattr(G, "BLENDED", p); monkeypatch.setattr(G, "VINTAGES", (tmp_path / "a", tmp_path / "b"))
    out = G.daily(pd.Series(dtype=float), pd.Timestamp("2026-12-04"))
    assert set(out["horizons"]["now"]["adjustment"]) == {"direction", "adj"}
    from pipeline import inputs
    monkeypatch.setattr(G, "BLENDED", tmp_path / "none.json"); monkeypatch.setattr(G, "BACKTEST", p)
    monkeypatch.setattr(inputs, "load", lambda *a: ({}, {}, [], None)); monkeypatch.setattr(G, "_ana", lambda: (None, None))
    monkeypatch.setattr(G, "build", lambda *a, **k: _raw(-0.197))
    out = G.daily(pd.Series(dtype=float), pd.Timestamp("2026-12-04"))
    assert out["source"] == "public" and set(out["horizons"]["now"]["adjustment"]) == {"direction", "adj"}

def test_published_files_and_page_carry_none_of_the_removed_fields():
    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items(): yield k; yield from keys(v)
        elif isinstance(x, list):
            for v in x: yield from keys(v)
    for f in ("docs/data/gdp_blended.json", "docs/data/dashboard.json"):
        d = json.load(open(f)); d = d.get("gdp", d)
        assert not set(keys(d)) & set(FORBIDDEN), f
        for x in d.get("horizons", {}).values():
            assert set(x.get("adjustment") or {}) <= {"direction", "adj"}, f
    for f in ("web/dashboard.template.html", "docs/dashboard.html"):
        t = open(f).read()
        assert "adjustment.D" not in t and "adjustment.groups" not in t and "groups_withheld" not in t, f

def test_page_lists_every_private_survey_input():
    import yaml
    label = {"flash_pmi_composite": "composite output", "pmi_services": "services", "pmi_manufacturing": "manufacturing",
             "nab_business_confidence": "confidence", "nab_forward_orders": "forward orders", "nab_trading": "trading",
             "nab_profitability": "profitability", "nab_employment": "employment", "nab_capacity_util": "capacity utilisation",
             "wmi_econ_next12": "economic conditions over the next 12 months", "wmi_fin_vs_year": "family finances compared with a year ago",
             "wmi_buy_item": "time to buy a major household item", "wmi_unemp_exp": "unemployment expectations"}
    used = yaml.safe_load(open("config/private_inputs.yaml"))["store_inputs"]
    t = open("web/dashboard.template.html").read(); t = t[t.index("<h3>Inputs</h3>"):]; t = t[:t.index("</article>")]
    assert set(used) == set(label)                                          # a new survey input must be added to the page as well
    assert all(v in t for v in label.values()) and "never feed" not in t

def test_rounded_estimate_option_makes_trend_plus_adjustment_equal_the_estimate(blob, tmp_path, monkeypatch):
    gp, panel, specs, b = blob
    real = G.run_live
    def fake(g, panel, specs, today, model, *a, **k):
        r = real(g, panel, specs, today, "trend_only", *a, **k)
        return r if model == "trend_only" else {**r, "point": r["point"] - 0.137, "adjustment": {"D": -1.0, "beta": 0.137, "adj": -0.137, "groups": {}}}
    monkeypatch.setattr(G, "run_live", fake)
    a = G.build(gp, panel, specs, pd.Timestamp("2020-03-05"), blob=b, vint=tmp_path)
    c = G.build(gp, panel, specs, pd.Timestamp("2020-03-05"), blob=b, vint=tmp_path, round_estimate=True)
    for h, x in c["horizons"].items():
        assert x["point"] == pytest.approx(x["trend"] - 0.1, abs=0.0101) and x["point"] - a["horizons"][h]["point"] == pytest.approx(0.037, abs=0.0101)
        assert x["hi"] - x["lo"] == pytest.approx(a["horizons"][h]["hi"] - a["horizons"][h]["lo"], abs=0.0201)
    assert c["vintage"] == a["vintage"]                                     # the stored record keeps the model's own estimate

def test_daily_prefers_a_fresh_blended_file_and_ignores_a_stale_one(tmp_path, monkeypatch):
    p = tmp_path / "gdp_blended.json"
    p.write_text(json.dumps({"status": "ok", "as_of": "2026-12-03", "horizons": {"now": {"target": "2026Q4", "point": 0.25, "model": "trend_adj"}}}))
    monkeypatch.setattr(G, "BLENDED", p); monkeypatch.setattr(G, "VINTAGES", (tmp_path / "a", tmp_path / "b"))
    out = G.daily(pd.Series(dtype=float), pd.Timestamp("2026-12-04"))
    assert out["source"] == "blended" and (tmp_path / "b" / "2026-12-04.json").exists()
    monkeypatch.setattr(G, "BACKTEST", tmp_path / "missing.json")
    assert G.daily(pd.Series(dtype=float), pd.Timestamp("2026-12-09"))["status"] == "awaiting_backtest"     # stale: falls back to public

def test_yoy_from_chain_volume_levels_is_exact_for_the_published_part():
    idx = pd.period_range("2025Q3", periods=5, freq="Q")                   # 2025Q3 .. 2026Q3
    lv = pd.Series([100.0, 100.4, 100.8, 101.2, 101.5], index=idx)
    g = pd.Series((lv / lv.shift(1) - 1).dropna().values * 100, index=idx[1:]).round(1)
    L = {"now": {"target": "2026Q4", "point": 0.25}, "next": {"target": "2027Q1", "point": 0.36}}
    R.add_yoy(g, L, lv)
    assert L["now"]["yoy"] == pytest.approx((101.5 / 100.4 * 1.0025 - 1) * 100, abs=0.006) and L["now"]["yoy_basis"] == "levels"
    assert L["next"]["yoy"] == pytest.approx((101.5 / 100.8 * 1.0025 * 1.0036 - 1) * 100, abs=0.006)
    L2 = {"now": {"target": "2026Q4", "point": 0.25}}
    R.add_yoy(g, L2)                                                        # no level: compounding of the rounded q/q
    assert "yoy_basis" not in L2["now"] and L2["now"]["yoy"] is not None

def test_published_range_is_the_central_68_percent():
    assert abs(G.Q_LO - 0.16) < 1e-9 and abs(G.Q_HI - 0.84) < 1e-9 and G.RANGE == 0.68

PANEL_S = {"nab_trading": None, "hours_worked": None}

def test_weak_survey_flag_is_yes_or_no_and_never_the_index(monkeypatch):
    f = lambda D: G.weak_surveys({"adjustment": {"D": D}}, None, PANEL_S, None, None, None, "now", {})
    assert f(-1.0) is True and f(-0.99) is False and f(-2.5) is True
    monkeypatch.setattr(G.R, "_live_adjustment", lambda *a: {"D": -3.0}); assert G.weak_surveys({"adjustment": None}, None, PANEL_S, None, None, None, "prev", {}) is True      # a model without the index is covered too
    monkeypatch.setattr(G.R, "_live_adjustment", lambda *a: None); assert G.weak_surveys({"adjustment": None}, None, PANEL_S, None, None, None, "prev", {}) is None
    s = G.sanitize({"status": "ok", "horizons": {"now": {"target": "2030Q1", "weak_surveys": True, "adjustment": {"D": -7.7, "applied": -9.0, "beta": 5.5}}}}); n = s["horizons"]["now"]
    assert n["weak_surveys"] is True and "7.7" not in str(s) and "5.5" not in str(s) and set(n["adjustment"]) == {"direction", "adj"}      # adj was public already; the index and its coefficient never are

def test_public_fallback_never_speaks_about_surveys():
    f = lambda panel: G.weak_surveys({"adjustment": {"D": -3.0}}, None, panel, None, None, None, "now", {})
    assert f({"hours_worked": None, "housing_lending": None}) is None and f({}) is None
    assert all(f({k: None, "hours_worked": None}) is True for k in ("nab_trading", "flash_pmi_composite", "wmi_buy_item"))
