"""Offline end-to-end test of the whole build with mocked sources. It checks the wiring and the shape of the
published JSON that the dashboard page depends on. It does not test live data (the daily build does that)."""
import json, os
import numpy as np, pandas as pd, pytest, yaml
from pipeline import build, abs_api, rba, verify

def _synthetic_unemployment(seed=1):
    r = np.random.default_rng(seed); v = 4 + r.normal(0, .05, 480)
    for o in (120, 240, 360):
        v[o:o + 8] += np.linspace(.25, 2.0, 8); v[o + 8:o + 40] += np.linspace(2.0, 0, 32)
    return pd.Series(v, index=pd.period_range("1980-01", periods=480, freq="M"))

def _csv(name, s):
    q = s.index.freqstr.startswith("Q")
    body = "\n".join(f"{name},{str(p).replace('Q', '-Q') if q else p},{v}" for p, v in s.items())
    return ("MEASURE,TIME_PERIOD,OBS_VALUE\n" + body).encode()

@pytest.fixture
def built(tmp_path, monkeypatch):
    repo = os.getcwd()
    cfg = yaml.safe_load(open("config/series.yaml")); ass = yaml.safe_load(open("config/assumptions.yaml"))
    u = _synthetic_unemployment()
    g = pd.Series(np.random.default_rng(2).normal(.7, .4, 150), index=pd.period_range("1989Q1", periods=150, freq="Q")); g.iloc[40:42] = -.4
    tm = pd.Series(np.linspace(2, 3.8, 120), index=pd.period_range("2016-11", periods=120, freq="M"))
    cash = pd.Series([4.6, 4.85], index=pd.to_datetime(["2026-09-30", "2026-11-04"]))
    raw = {"UR": _csv("UR", u), "GDP": _csv("GDP", g), "TM": _csv("TM", tm)}
    monkeypatch.setattr(abs_api, "list_dataflows", lambda: [("UR", "x"), ("GDP", "y"), ("TM", "z")])
    monkeypatch.setattr(abs_api, "fetch_csv", lambda f, key="all", **k: ("mock://" + f, raw[f]))
    monkeypatch.setattr(rba, "fetch_series", lambda *a: (b"x", cash, "FIRMMCRTD | Cash Rate Target"))
    monkeypatch.setattr(rba, "announced", lambda c: (c, "mock"))
    monkeypatch.setattr(verify, "check_sahm_vs_fred", lambda today: (verify._res("fred (mocked)", True, "mock"), False))
    for k, (fl, m) in {"unemployment_rate": ("UR", "UR"), "gdp_qoq": ("GDP", "GDP"), "trimmed_mean_annual": ("TM", "TM")}.items():
        cfg["abs"][k].update(dataflow_id=fl, match=[m], exclude=[], max_age_days=10**6, bounds=[-50, 50], key=None)
    cfg["rba"]["cash_rate_target"]["max_age_days"] = 10**6
    monkeypatch.chdir(tmp_path); (tmp_path / "config").mkdir()
    # a calendar relative to today, so this test (which runs before every daily refresh) never fails because the real one has run out
    from pipeline import plain
    d = lambda n: (pd.Timestamp.today().normalize() + pd.Timedelta(days=n)).date()
    (tmp_path / "cal.yaml").write_text(yaml.safe_dump({"checked": d(0), "labour_force": {"x": d(9)}, "cpi": {"x": d(12)}, "gdp": {}, "rba_decisions": [pd.Timestamp("2026-11-03").date(), d(30)]}))
    (tmp_path / "st.yaml").write_text(yaml.safe_dump({"2026-11-03": {"says": "says it will watch the data", "source": "https://x.test"}}))
    monkeypatch.setattr(plain, "CALENDAR", tmp_path / "cal.yaml"); monkeypatch.setattr(plain, "STATEMENTS", tmp_path / "st.yaml")
    build.run(cfg, ass)
    return json.loads((tmp_path / "docs/data/dashboard.json").read_text()), tmp_path, u

def test_json_has_everything_the_dashboard_reads(built):
    d, _, u = built
    assert d["status"] == "ok" and all(c["ok"] for c in d["checks"])
    assert {"cash", "pi", "u", "nairu", "rstar", "pit", "okun"} <= set(d["taylor"]["inputs"])
    s = d["sahm"]
    assert {"u", "series", "recessions", "calibrated", "watch", "trigger_levels", "threshold_table", "episodes"} <= set(s)
    assert {"us", "uo", "av", "la", "lb", "ct", "prev", "last", "next", "next2"} <= set(s["watch"])
    assert set(d["latest"]) == {"unemployment_rate", "gdp_qoq", "trimmed_mean_annual", "cash_rate_target"}
    assert len(s["series"]) > 400 and all(len(r) == 4 for r in s["series"])

def test_plain_wording_is_published_with_the_numbers(built):
    d, _, _ = built
    p = d["plain"]
    assert len(p["summary"]) == 2 and not any("first update" in s or "Compared" in s for s in p["summary"]) and p["taylor"].startswith("A standard rule of thumb") and "raised the rate to 4.85% on 3 November" in p["taylor"] and p["sahm"] and {"low", "high"} <= set(d["taylor"]["range"])
    assert p["gdp"] is None and p["inflation"] is None                  # those two models are not available in this offline run, so nothing is said

def test_a_wording_fault_never_blocks_the_numbers(tmp_path, monkeypatch, built):
    from pipeline import plain
    d, root, _ = built
    monkeypatch.setattr(plain, "build", lambda *a, **k: 1 / 0)
    cfg = yaml.safe_load(open(plain.ROOT / "config/series.yaml")); ass = yaml.safe_load(open(plain.ROOT / "config/assumptions.yaml"))
    for k, (fl, m) in {"unemployment_rate": ("UR", "UR"), "gdp_qoq": ("GDP", "GDP"), "trimmed_mean_annual": ("TM", "TM")}.items():
        cfg["abs"][k].update(dataflow_id=fl, match=[m], exclude=[], max_age_days=10**6, bounds=[-50, 50], key=None)
    cfg["rba"]["cash_rate_target"]["max_age_days"] = 10**6
    build.run(cfg, ass)
    x = json.loads((root / "docs/data/dashboard.json").read_text())
    assert "plain" not in x and x["sahm"]["watch"] == d["sahm"]["watch"] and [c["check"] for c in x["checks"] if not c["ok"]] == ["plain-English wording generated"]

def test_published_sahm_series_matches_the_unit_tested_function(built):
    from pipeline import models
    d, _, u = built
    ref = models.sahm(u, include_current=False)
    last = d["sahm"]["series"][-1]
    assert last[3] == pytest.approx(ref["sahm"].iloc[-1], abs=1e-3) and last[1] == pytest.approx(ref["avg"].iloc[-1], abs=1e-3)
    assert d["sahm"]["watch"]["last"] == str(u.index[-1]) and d["sahm"]["watch"]["next"] == str(u.index[-1] + 1)

def test_review_file_is_written_and_lists_every_check(built):
    d, root, _ = built
    text = (root / "docs/data/review.txt").read_text()
    assert "INTEGRITY CHECKS" in text and text.count("PASS") >= len(d["checks"])

def test_a_failed_critical_check_publishes_nothing(tmp_path, monkeypatch):
    cfg = yaml.safe_load(open("config/series.yaml")); ass = yaml.safe_load(open("config/assumptions.yaml"))
    u = _synthetic_unemployment()
    raw = {"UR": _csv("UR", u)}
    monkeypatch.setattr(abs_api, "list_dataflows", lambda: [("UR", "x")])
    monkeypatch.setattr(abs_api, "fetch_csv", lambda f, key="all", **k: ("mock://" + f, raw["UR"]))
    monkeypatch.setattr(rba, "fetch_series", lambda *a: (b"x", pd.Series([4.85], index=pd.to_datetime(["2020-01-01"])), "x | Cash Rate Target"))
    monkeypatch.setattr(rba, "announced", lambda c: (c, "mock"))
    monkeypatch.setattr(verify, "check_sahm_vs_fred", lambda today: (verify._res("fred (mocked)", True, "mock"), False))
    for k in ("unemployment_rate", "gdp_qoq", "trimmed_mean_annual"):
        cfg["abs"][k].update(dataflow_id="UR", match=["UR"], exclude=[], key=None, bounds=[-50, 50], max_age_days=10**6)
    cfg["abs"]["gdp_qoq"]["freq"] = "M"; cfg["abs"]["trimmed_mean_annual"]["freq"] = "M"
    monkeypatch.chdir(tmp_path); (tmp_path / "config").mkdir()
    with pytest.raises(SystemExit):          # RBA value is years old, so the freshness check must stop the build
        build.run(cfg, ass)
    assert not (tmp_path / "docs/data/dashboard.json").exists()

def test_banner_gdp_is_withheld_unless_the_level_agrees_with_published_growth(monkeypatch):
    import pandas as pd
    from pipeline import build, component_model as CM
    idx = pd.period_range("2025Q3", periods=5, freq="Q")
    lv = pd.Series([100.0, 100.4, 100.8, 101.2, 101.5], index=idx)
    monkeypatch.setattr(CM, "gdp_level", lambda df=None: lv)
    g = pd.Series([0.4, 0.4, 0.4, 0.3], index=idx[1:])
    ga, chk = build.headline_gdp(g)
    assert chk["ok"] and ga["period"] == "2026Q3" and abs(ga["value"] - 1.5) < 1e-9 and ga["qoq"] == 0.3
    ga, chk = build.headline_gdp(pd.Series([0.4, 0.4, 0.4, 0.6], index=idx[1:]))      # level and published q/q disagree
    assert ga is None and not chk["ok"] and not chk["critical"]
    ga, chk = build.headline_gdp(pd.Series([0.4, 0.4, 0.4, 0.3, 0.5], index=pd.period_range("2025Q4", periods=5, freq="Q")))
    assert ga is None                                                                  # level a quarter behind the published series
