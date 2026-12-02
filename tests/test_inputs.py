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
        # a lag is days after the END of the reference month; only a survey published inside its own month may be negative
        assert s["transform"] in ("dlog", "dlog_neg", "diff", "level", "yoy", "diff_yoy") and (s["lag_days"] > 0 or (s.get("group") == "surveys" and s["lag_days"] > -28)), n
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
    long_ = pd.Series(np.arange(60.0), index=pd.period_range("2011Q4", periods=60, freq="Q"))
    t = i.report([("a", "id", short, short, spec, None), ("b", "id", long_, long_, spec, None), ("c", None, None, None, spec, "no match")], pd.Timestamp("2026-11-30"))
    assert "NOT USABLE" in t and "USABLE in a backtest and live" in t and "FAILED: no match" in t and "1 of 3 inputs usable" in t


def test_imports_are_negative_and_need_dlog_neg():
    s = pd.Series([-100.0, -110.0, -121.0], index=pd.period_range("2020-01", periods=3, freq="M"))
    with pytest.raises(ValueError):
        i.transform(s, "dlog")
    assert i.transform(s, "dlog_neg").iloc[0] == pytest.approx(100 * np.log(1.1))
    with pytest.raises(ValueError):
        i.transform(-s, "dlog_neg")

def test_a_gap_never_produces_a_change_that_spans_it():
    s = pd.Series([100.0, 110.0, 130.0, 140.0], index=pd.PeriodIndex(["2020Q1", "2020Q2", "2020Q4", "2021Q1"], freq="Q"))
    out = i.transform(s, "dlog")
    assert list(map(str, out.index)) == ["2020Q2", "2021Q1"]          # 2020Q4 (follows the gap) is not computed; 2021Q1 is a clean quarter step
    assert i.gap_periods(s, "Q") == ["2020Q3"]

def test_report_marks_stale_series_unusable_even_with_long_history():
    spec = {"freq": "M", "lag_days": 40, "transform": "dlog"}
    raw = pd.Series(np.arange(1, 400, dtype=float), index=pd.period_range("1990-01", periods=399, freq="M"))   # ends 2023-03
    t = i.report([("stale", "id", raw, raw, spec, None)], pd.Timestamp("2026-11-30"))
    assert "NOT USABLE" in t and "STALE" in t and "0 of 1 inputs usable" in t

def test_short_history_input_with_its_own_minimum_is_usable():
    spec = {"freq": "M", "lag_days": 42, "transform": "dlog", "min_quarters": 16}
    raw = pd.Series(np.arange(1, 61, dtype=float), index=pd.period_range("2021-11", periods=60, freq="M"))      # 5 years, to 2026-10
    t = i.report([("hsi", "id", raw, raw, spec, None)], pd.Timestamp("2026-11-30"))
    assert "USABLE in a backtest and live" in t and "1 of 1 inputs usable" in t


def test_assess_gives_reasons():
    spec = {"freq": "M", "lag_days": 40, "transform": "dlog"}
    raw = pd.Series(np.arange(1, 100, dtype=float), index=pd.period_range("2010-01", periods=99, freq="M"))     # ends 2018-03
    ok, why, age = i.assess(raw, raw, spec, pd.Timestamp("2026-11-30"))
    assert not ok and any("STALE" in w for w in why) and age > 2000


# ---- added 2026-12-01: month completeness, near-miss diagnostic, extreme-latest flag, discontinued-series alternatives ----
def test_month_in_progress_is_dropped_even_if_data_reach_its_last_days():
    d = pd.date_range("2026-10-01", "2026-11-27")             # reaches within 4 days of month-end, but November is not over
    assert str(i.monthly_mean(pd.Series(1.0, index=d)).index[-1]) == "2026-11"                        # old behaviour without `today`
    assert str(i.monthly_mean(pd.Series(1.0, index=d), today="2026-11-30").index[-1]) == "2026-10"     # month still running
    assert str(i.monthly_mean(pd.Series(1.0, index=d), today="2026-12-01").index[-1]) == "2026-11"     # month finished and data reach the end

def test_zero_match_error_names_the_bad_term_and_shows_closest_labels():
    import pytest
    from pipeline import abs_api
    csv = ("A,B,TIME_PERIOD,OBS_VALUE\n" + "\n".join(f'"M2: Expected","{b}",2025-Q1,1' for b in ("10: Original", "20: Seasonally Adjusted")) + "\n").encode()
    with pytest.raises(RuntimeError) as e:
        abs_api.select_series(csv, ["M2: Expected |", "| 30: Trend"], [], "Q")
    msg = str(e.value)
    assert "matched 0 series" in msg and "'| 30: Trend': 0" in msg and "closest labels (1 of 2 terms)" in msg and "20: Seasonally Adjusted" in msg

def test_extreme_latest_flags_record_values_only():
    import numpy as np
    r = np.random.default_rng(0).normal(0, 1, 60)
    assert i.extreme_latest(pd.Series(np.append(r, r.min() - 1))).startswith("latest value") and "LOWEST" in i.extreme_latest(pd.Series(np.append(r, r.min() - 1)))
    assert "HIGHEST" in i.extreme_latest(pd.Series(np.append(r, r.max() + 1)))
    assert i.extreme_latest(pd.Series(np.append(r, 0.0))) == "" and i.extreme_latest(pd.Series(r[:10])) == ""

def test_live_alternatives_lists_only_still_updating_series_matching_hint():
    rows = [["Title", "Credit; Old", "Credit; New", "Housing"], ["Description", "d", "d", "d"], ["Units", "$b", "$b", "$b"], ["Series ID", "OLD", "NEW", "H"]]
    start = 4
    data = [["01/01/2019", "1", "", "5"], ["31/10/2026", "", "9", "6"]]
    out = i.live_alternatives(rows, start, data, "credit")
    assert out == ["NEW = Credit; New [$b] last 31/10/2026"]

def test_report_prints_a_series_note_and_the_watch_flag():
    import numpy as np
    r = np.random.default_rng(1).normal(0, 1, 60); r[-1] = r.min() - 2
    idx = pd.period_range("2010Q1", periods=61, freq="Q"); raw = pd.Series(100 + np.arange(61.0), index=idx)
    spec = {"freq": "Q", "transform": "dlog", "lag_days": 70, "note": "budget tax change"}
    txt = i.report([("x", "ident", raw, pd.Series(np.append(r, 0)[:60], index=idx[1:]), spec, None)], pd.Timestamp("2026-01-01"))
    assert "NOTE: budget tax change" in txt
    s2 = pd.Series(np.append(r, r.min() - 5), index=pd.period_range("2010Q1", periods=61, freq="Q"))
    txt2 = i.report([("x", "ident", raw, s2, spec, None)], pd.Timestamp("2026-01-01"))
    assert "WATCH" in txt2 and "LOWEST" in txt2 and "NOTE: budget tax change" in txt2


def test_large_flows_are_narrowed_with_a_key():
    cfg = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]
    for n, sp in cfg.items():
        if sp["dataflow_id"] in ("BA_GCCSA",):
            assert sp.get("key", "all") != "all", n
        if sp.get("deflate", {}).get("dataflow_id") == "CPI":
            assert sp["deflate"].get("key", "all") != "all", n

def test_http_does_not_retry_a_missing_series(monkeypatch):
    from pipeline import http
    calls = []
    class R: status_code = 404
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    import pytest
    with pytest.raises(RuntimeError): http.get("https://example.test/x")
    assert len(calls) == 1
