import numpy as np, pandas as pd, pytest, yaml
from pipeline import inputs as i

def test_transforms_known_answers():
    s = pd.Series([100.0, 110.0, 99.0], index=pd.period_range("2020-01", periods=3, freq="M"))
    assert i.transform(s, "dlog").iloc[0] == pytest.approx(100 * np.log(1.1))
    assert i.transform(s, "diff").tolist() == [10.0, -11.0]
    with pytest.raises(ValueError):
        i.transform(s - 100, "dlog")

def test_monthly_mean_drops_an_incomplete_latest_month():
    d = pd.bdate_range("2026-09-01", "2026-11-12")
    m = i.monthly_mean(pd.Series(1.0, index=d))
    assert str(m.index[-1]) == "2026-10"                      # November stops on the 12th, so it is excluded
    d2 = pd.bdate_range("2026-09-01", "2026-11-30")
    assert str(i.monthly_mean(pd.Series(1.0, index=d2)).index[-1]) == "2026-11"

def test_config_is_well_formed_and_lags_are_positive():
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))
    for n, s in {**cfg["abs"], **cfg["rba"]}.items():
        assert s["transform"] in ("dlog", "diff", "level") and s["lag_days"] > 0, n
    for n, s in cfg["abs"].items():
        assert s["freq"] in ("M", "Q") and s["match"] and s["dataflow_id"], n

def test_config_match_terms_find_exactly_one_series_in_real_labels():
    # Labels copied verbatim from the live discovery output of 30 Nov 2026.
    from pipeline import abs_api
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]
    def csv(rows, cols):
        body = "\n".join(",".join(r + ["2025-01", "1"]) for r in rows)
        return (",".join(cols + ["TIME_PERIOD", "OBS_VALUE"]) + "\n" + body).encode()
    hsi = csv([["7: Household spending", "TOT: Total", "CUR: Current Price", "20: Seasonally Adjusted", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"],
               ["7: Household spending", "TOT: Total", "CUR: Current Price", "30: Trend", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"],
               ["7: Household spending", "10: Food", "CUR: Current Price", "20: Seasonally Adjusted", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"],
               ["8: Household spending - Percentage change from previous period", "TOT: Total", "CUR: Current Price", "20: Seasonally Adjusted", "AUS: Australia", "M: Monthly", "PCT: Percent"]],
              ["MEASURE", "CATEGORY", "PRICE_ADJUSTMENT", "TSEST", "STATE", "FREQ", "UNIT_MEASURE"])
    s, ident = abs_api.select_series(hsi, cfg["household_spending"]["match"], [], "M")
    assert "TOT: Total" in ident and "20: Seasonally Adjusted" in ident
    itgs = csv([["M1: Current Prices", "1000: Goods Credit; Total goods", "20: Seasonally Adjusted", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"],
                ["M1: Current Prices", "1000: Goods Credit; Total goods", "30: Trend", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"],
                ["M1: Current Prices", "2000: Goods Debit; Total goods", "20: Seasonally Adjusted", "AUS: Australia", "M: Monthly", "AUD: Australian Dollars"]],
               ["MEASURE", "DATA_ITEM", "TSEST", "REGION", "FREQ", "UNIT_MEASURE"])
    assert "Credit" in abs_api.select_series(itgs, cfg["goods_exports"]["match"], [], "M")[1]
    assert "Debit" in abs_api.select_series(itgs, cfg["goods_imports"]["match"], [], "M")[1]

def test_report_flags_short_history_and_failures():
    spec = {"freq": "Q", "lag_days": 50, "transform": "dlog"}
    short = pd.Series(np.arange(10.0), index=pd.period_range("2020Q1", periods=10, freq="Q"))
    long_ = pd.Series(np.arange(60.0), index=pd.period_range("2000Q1", periods=60, freq="Q"))
    t = i.report([("a", "id", short, short, spec, None), ("b", "id", long_, long_, spec, None), ("c", None, None, None, spec, "no match")], pd.Timestamp("2026-11-30"))
    assert "NOT USABLE YET" in t and "USABLE in a backtest" in t and "FAILED: no match" in t and "1 of 3 inputs usable" in t
