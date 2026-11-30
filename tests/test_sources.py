import pandas as pd, pytest
from pipeline import abs_api, verify

CSV = b"""DATAFLOW,MEASURE,SEX,ADJUSTMENT,REGION,TIME_PERIOD,OBS_VALUE
ABS:LF(1.0),M13: Unemployment rate,3: Persons,20: Seasonally Adjusted,AUS: Australia,2026-09,4.7
ABS:LF(1.0),M13: Unemployment rate,3: Persons,20: Seasonally Adjusted,AUS: Australia,2026-10,4.9
ABS:LF(1.0),M13: Unemployment rate,3: Persons,10: Original,AUS: Australia,2026-10,4.8
ABS:LF(1.0),M13: Unemployment rate,1: Males,20: Seasonally Adjusted,AUS: Australia,2026-10,4.9
"""

def test_select_series_requires_exactly_one():
    s, ident = abs_api.select_series(CSV, ["Unemployment rate", "Persons", "Seasonally Adjusted"], ["Original"], "M")
    assert list(s.values) == [4.7, 4.9] and s.index[-1] == pd.Period("2026-10", "M")
    with pytest.raises(RuntimeError):
        abs_api.select_series(CSV, ["Unemployment rate"], [], "M")

def test_quarterly_periods_parse():
    q = b"MEASURE,TIME_PERIOD,OBS_VALUE\nGDP,2026-Q2,0.4\nGDP,2026-Q3,0.5\n"
    s, _ = abs_api.select_series(q, ["GDP"], [], "Q")
    assert s.index[-1] == pd.Period("2026Q3", "Q")

def test_check_series_flags_gap_stale_and_range():
    idx = pd.PeriodIndex(["2026-01", "2026-02", "2026-04"], freq="M")
    s = pd.Series([4.0, 4.1, 40.0], index=idx)
    out = verify.check_series("u", s, {"freq": "M", "bounds": [0, 25], "max_age_days": 40}, pd.Timestamp("2026-12-01"))
    failed = {c["check"] for c in out if not c["ok"]}
    assert len(failed) == 3

def test_revision_check():
    a = pd.Series([4.0, 4.1], index=["x", "y"]); b = pd.Series([4.0, 5.5], index=["x", "y"])
    assert not verify.check_revisions("u", b, a, 1.0)["ok"] and verify.check_revisions("u", a, a, 1.0)["ok"]
