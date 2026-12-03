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

def test_sanitize_lets_only_blended_estimates_through():
    out = {"status": "ok", "as_of": "2026-12-03", "inputs": ["nab_trading"], "inputs_not_used_today": ["x"], "vintage": {},
           "horizons": {"now": {"target": "2026Q4", "point": 0.25, "weights": {"nab_trading": 0.4}, "model": "trend_adj",
                                "adjustment": {"D": -1.2, "adj": -0.2, "groups": {"pmi": -1.6, "business": -0.9}, "raw": 46.1}}}}
    c = G.sanitize(out)
    s = json.dumps(c)
    assert "nab_trading" not in s and "46.1" not in s and "inputs" not in c and c["horizons"]["now"]["point"] == 0.25
    # the PMI group is made only of S&P Global series, so even its average z-score stays private; mixed groups are blends and pass
    assert c["horizons"]["now"]["adjustment"]["groups"] == {"business": -0.9} and c["horizons"]["now"]["adjustment"]["groups_withheld"] == ["pmi"]
    assert "-1.6" not in s and "privately" in c["basis"]

def test_private_only_groups_are_read_from_the_configs():
    assert "pmi" in G.private_only_groups() and "labour" not in G.private_only_groups() and "business" not in G.private_only_groups()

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
