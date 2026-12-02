"""Checks that the new investment inputs resolve to exactly one series on a grid built from the REAL dimension codes and
labels in docs/data/candidate_series.txt (BUILDING_ACTIVITY and CAPEX). This proves the match terms are formatted correctly and
not ambiguous across the listed dimensions. It cannot prove a given series exists in the live ABS data: validate-inputs does that."""
import itertools, yaml, pytest
from pipeline import abs_api

def csv_for(dims):
    rows = ["" + ",".join(f"D{i}" for i in range(len(dims))) + ",TIME_PERIOD,OBS_VALUE"]
    for combo in itertools.product(*dims):
        for t, v in (("2025-Q1", "1"), ("2025-Q2", "2")):
            rows.append(",".join('"' + c + '"' for c in combo) + f",{t},{v}")
    return "\n".join(rows).encode()

L = lambda pairs: [f"{c}: {n}" for c, n in pairs]
BUILDING = [L([("M1", "Value of work done during quarter"), ("M3", "Value of work commenced"), ("M6", "Dwelling units commenced"), ("M7", "Dwelling units completed")]),
            L([("AUS", "Australia"), ("1", "New South Wales"), ("5", "Western Australia")]),
            L([("CUR", "Current Price"), ("CVM", "Chain Volume Measures")]),
            L([("1", "New"), ("8", "Alterations and additions including conversions"), ("TOT", "Total Work")]),
            L([("1", "Private Sector"), ("5", "Public Sector"), ("9", "Total Sectors")]),
            L([("100", "Total Residential"), ("110", "Houses"), ("700", "Total Non-residential"), ("TOT", "All Buildings")]),
            L([("10", "Original"), ("20", "Seasonally Adjusted"), ("30", "Trend")]), ["Q: Quarterly"], ["AUD: Australian Dollars"]]
CAPEX = [L([("M1", "Actual Expenditure"), ("M2", "Short Term Expected Expenditure"), ("M3", "Long Term Expected Expenditure")]),
         L([("CUR", "Current Price"), ("CVM", "Chain Volume Measures")]),
         L([("1", "Buildings and Structures"), ("2", "Equipment, Plant and Machinery"), ("TOT", "Total")]),
         L([("P01", "Mining"), ("P95", "Non-Mining, including Education and Health"), ("TOT", "Total, including Education and Health")]),
         L([("10", "Original"), ("20", "Seasonally Adjusted"), ("30", "Trend")]),
         L([("AUS", "Australia"), ("1", "New South Wales")]), ["Q: Quarterly"], ["AUD: Australian Dollars"]]

@pytest.mark.parametrize("name,grid", [("building_commenced", BUILDING), ("dwelling_commencements", BUILDING),
                                      ("capex_actual", CAPEX)])
def test_each_new_input_matches_exactly_one_series(name, grid):
    spec = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"][name]
    s, ident = abs_api.select_series(csv_for(grid), spec["match"], spec.get("exclude", []), spec["freq"])
    assert len(s) == 2 and ident.count("|") == len(grid) - 1

def test_new_inputs_are_in_their_own_group_and_have_lags():
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]
    for k in ("building_commenced", "dwelling_commencements", "capex_actual"):
        assert cfg[k]["group"] == "investment" and cfg[k]["lag_days"] >= 55 and cfg[k]["transform"] == "dlog"
    # verified against ABS release dates: capex 58 days (Sep 2025 qtr, 27 Nov 2025); business indicators 61 days (1 Dec 2025)
    assert cfg["capex_actual"]["lag_days"] == 59 and cfg["capex_actual"]["lag_verified"]
    assert cfg["inventories"]["lag_days"] == 61 and cfg["inventories"]["group"] == "investment"

def test_previous_quarter_as_of_sees_the_releases_just_before_gdp():
    from pipeline import nowcast as n
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]
    assert n.ASOF["prev"] == n.GDP_LAG - 1
    for k in ("capex_actual", "inventories", "construction_work_done"):
        assert cfg[k]["lag_days"] <= n.ASOF["prev"], k

def test_unadjusted_expected_capex_is_not_in_the_model_inputs():
    """Validation showed ABS publishes expected capex only as Original (not seasonally adjusted); it must not be bridged with dlog."""
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))
    assert "capex_expected_short" not in cfg["abs"]

def test_credit_uses_the_live_series_not_the_discontinued_one():
    spec = yaml.safe_load(open("config/nowcast_inputs.yaml"))["rba"]["credit_growth"]
    assert spec["series"][0][0] == "DLCACFS" and "DLCACS" not in str(spec["series"])


def test_validate_only_inputs_are_reported_but_never_reach_a_model(monkeypatch):
    import pandas as pd
    from pipeline import inputs
    s = pd.Series(range(60), index=pd.period_range("2020-01", periods=60, freq="M"), dtype=float)
    monkeypatch.setattr(inputs, "fetch_rba", lambda spec, today=None: (s, "FAKE | fake"))
    spec = {"url": "x", "series": [["A", "a"]], "op": "single", "transform": "level", "freq": "M", "lag_days": 1}
    cfg = {"abs": {}, "rba": {"held": {**spec, "validate_only": True}, "live": dict(spec)}}
    panel, specs, rows, _ = inputs.load(cfg, pd.Timestamp("2026-12-01"))
    assert "held" not in panel and "held" not in specs and "live" in panel
    assert [r[0] for r in rows] == ["held", "live"]

def test_deflate_sums_complete_quarters_and_divides_by_the_price_index():
    import pandas as pd
    from pipeline import inputs
    m = pd.Series([10.0, 10, 10, 20, 20, 20, 30], index=pd.period_range("2024-01", periods=7, freq="M"))
    p = pd.Series([100.0, 200.0, 300.0], index=pd.period_range("2024Q1", periods=3, freq="Q"))
    out = inputs.deflate(m, p, "M", "Q")
    assert list(out.index.astype(str)) == ["2024Q1", "2024Q2"]          # 2024Q3 has one month only: not yet a quarter
    assert out.iloc[0] == 30.0 and out.iloc[1] == 30.0                  # 60 / 2.0
    mm = inputs.deflate(m, pd.Series(200.0, index=m.index), "M", "M")
    assert (mm == m / 2).all()

def test_volume_inputs_are_configured_with_their_price_indexes():
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]
    assert cfg["goods_exports_volume"]["deflate"]["dataflow_id"] == "ITPI_EXP" and cfg["goods_exports_volume"]["freq"] == "Q"
    assert cfg["goods_imports_volume"]["deflate"]["dataflow_id"] == "ITPI_IMP" and cfg["goods_imports_volume"]["transform"] == "dlog_neg"
    assert cfg["household_spending_real"]["deflate"]["dataflow_id"] == "CPI"


def test_year_ended_transforms():
    import pandas as pd, numpy as np
    from pipeline import inputs
    m = pd.Series(np.exp(np.arange(30) * 0.01), index=pd.period_range("2020-01", periods=30, freq="M"))
    y = inputs.transform(m, "yoy")
    assert y.index[0] == pd.Period("2021-01", "M") and np.allclose(y.values, 12.0)
    u = pd.Series(np.arange(10, dtype=float), index=pd.period_range("2020Q1", periods=10, freq="Q"))
    assert (inputs.transform(u, "diff_yoy") == 4.0).all()
