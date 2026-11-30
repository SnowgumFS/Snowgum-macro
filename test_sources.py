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

import yaml

# Series labels copied from the live ABS discovery run of 30 Nov 2026 (dimension values, not data).
_HDR = ("DATAFLOW,MEASURE: Measure,SEX: Sex,AGE: Age,TSEST: Adjustment Type,REGION: Region,FREQ: Frequency,"
        "UNIT_MEASURE: Unit of Measure,UNIT_MULT: Unit of Multiplier,DECIMALS: Decimals,TIME_PERIOD,OBS_VALUE\n")
_LF = [
    ("M13: Unemployment rate", "3: Persons", "20: Seasonally Adjusted", "AUS: Australia", "4.9"),
    ("M13: Unemployment rate", "3: Persons", "20: Seasonally Adjusted", "4: South Australia", "5.0"),
    ("M13: Unemployment rate", "3: Persons", "20: Seasonally Adjusted", "5: Western Australia", "4.0"),
    ("M14: Unemployment rate - looking for full-time work", "3: Persons", "20: Seasonally Adjusted", "AUS: Australia", "4.3"),
    ("M15: Unemployment rate - looking for part-time work", "3: Persons", "20: Seasonally Adjusted", "AUS: Australia", "8.0"),
    ("M13: Unemployment rate", "3: Persons", "30: Trend", "AUS: Australia", "4.8"),
    ("M13: Unemployment rate", "2: Females", "20: Seasonally Adjusted", "AUS: Australia", "4.7"),
]

def _lf_csv(version):
    rows = "".join(f"ABS:LF({version}),{m},{s},1599: Total (age),{a},{r},M: Monthly,PCT: Percent,0: Units,1: One,2026-10,{v}\n"
                   for m, s, a, r, v in _LF)
    return (_HDR + rows).encode()

def test_configured_unemployment_spec_resolves_to_exactly_one_series():
    spec = yaml.safe_load(open("config/series.yaml"))["abs"]["unemployment_rate"]
    s, ident = abs_api.select_series(_lf_csv("1.0.0"), spec["match"], spec["exclude"], spec["freq"])
    assert list(s.values) == [4.9] and "AUS: Australia" in ident and "Seasonally Adjusted" in ident

def test_identity_ignores_dataflow_version_bumps():
    spec = yaml.safe_load(open("config/series.yaml"))["abs"]["unemployment_rate"]
    a = abs_api.select_series(_lf_csv("1.0.0"), spec["match"], spec["exclude"], spec["freq"])[1]
    b = abs_api.select_series(_lf_csv("1.1.2"), spec["match"], spec["exclude"], spec["freq"])[1]
    assert a == b

def test_configured_gdp_spec_resolves_to_exactly_one_series():
    # Labels copied from the live ANA_AGG discovery run of 30 Nov 2026.
    hdr = "DATAFLOW,MEASURE: Measure,DATA_ITEM: Data Item,TSEST: Adjustment Type,REGION: Region,FREQ: Frequency,UNIT_MEASURE: Unit of Measure,UNIT_MULT: Unit of Multiplier,TIME_PERIOD,OBS_VALUE\n"
    rows = [("M2: Chain volume measures - Percentage changes", "20: Seasonally Adjusted", "AUS: Australia", "0.4"),
            ("M2: Chain volume measures - Percentage changes", "30: Trend", "AUS: Australia", "0.5"),
            ("M2: Chain volume measures - Percentage changes", "10: Original", "AUS: Australia", "0.3"),
            ("M1: Chain volume measures", "20: Seasonally Adjusted", "AUS: Australia", "700000"),
            ("M6: Index - Percentage changes", "20: Seasonally Adjusted", "AUS: Australia", "1.1")]
    csv = hdr + "".join(f"ABS:ANA_AGG(1.0.0),{m},GPM: Gross domestic product,{a},{r},Q: Quarterly,PCT: Percent,0: Units,2026-Q2,{v}\n" for m, a, r, v in rows)
    spec = yaml.safe_load(open("config/series.yaml"))["abs"]["gdp_qoq"]
    s, ident = abs_api.select_series(csv.encode(), spec["match"], spec["exclude"], spec["freq"])
    assert list(s.values) == [0.4] and s.index[-1] == pd.Period("2026Q2", "Q") and "Seasonally Adjusted" in ident

def test_freshness_limits_survive_the_gap_before_each_release():
    cfg = yaml.safe_load(open("config/series.yaml"))["abs"]
    # age of the latest published period on the day before the next release (conservative worst cases)
    assert cfg["gdp_qoq"]["max_age_days"] >= 156            # quarter-end to ~2 months after next quarter-end
    assert cfg["unemployment_rate"]["max_age_days"] >= 49   # Oct-31 to ~Dec 18
    assert cfg["trimmed_mean_annual"]["max_age_days"] >= 66 # Oct-31 to ~Jan 5 (holiday-delayed)

def test_configured_cpi_spec_ignores_revised_flags():
    # Real labels from the CPI flow, including the observation-status flag that split one series in two on 30 Nov 2026.
    hdr = ("DATAFLOW,MEASURE: Measure,INDEX: Index,TSEST: Adjustment Type,REGION: Region,FREQ: Frequency,"
           "UNIT_MEASURE: Unit of Measure,DECIMALS: Decimals,BASE_PERIOD: Reference Base Period,TIME_PERIOD,OBS_VALUE,OBS_STATUS: Observation Status\n")
    meas = "3: Percentage change from previous year"
    base = "PCT: Percent,,25: Sep 2025 = 100.0"
    rows = [f"ABS:CPI(2.0.0),{meas},999902: Trimmed Mean,20: Seasonally Adjusted,50: Australia,M: Monthly,{base},2026-08,3.6,",
            f"ABS:CPI(2.0.0),{meas},999902: Trimmed Mean,20: Seasonally Adjusted,50: Australia,M: Monthly,{base},2026-09,3.6,r: revised",
            f"ABS:CPI(2.0.0),{meas},999902: Trimmed Mean,20: Seasonally Adjusted,50: Australia,M: Monthly,{base},2026-10,3.8,",
            f"ABS:CPI(2.0.0),2: Percentage change from previous period,999902: Trimmed Mean,20: Seasonally Adjusted,50: Australia,M: Monthly,{base},2026-10,0.3,",
            f"ABS:CPI(2.0.0),{meas},999902: Trimmed Mean,30: Trend,50: Australia,M: Monthly,{base},2026-10,3.7,"]
    spec = yaml.safe_load(open("config/series.yaml"))["abs"]["trimmed_mean_annual"]
    s, ident = abs_api.select_series((hdr + "\n".join(rows) + "\n").encode(), spec["match"], spec["exclude"], spec["freq"])
    assert list(s.values) == [3.6, 3.6, 3.8] and s.index.is_unique and "revised" not in ident

def test_revision_check():
    a = pd.Series([4.0, 4.1], index=["x", "y"]); b = pd.Series([4.0, 5.5], index=["x", "y"])
    assert not verify.check_revisions("u", b, a, 1.0)["ok"] and verify.check_revisions("u", a, a, 1.0)["ok"]
