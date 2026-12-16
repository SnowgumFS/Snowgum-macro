import numpy as np, pandas as pd, pytest
from pipeline import inflation_trend as T

def synthetic(n=160, seed=0):
    """Trend that drifts slowly plus large one-off noise: the model should recover the trend far better than the raw series."""
    rng = np.random.default_rng(seed); idx = pd.period_range("1985Q1", periods=n, freq="Q")
    tau = 2.5 + np.cumsum(rng.normal(0, 0.15, n))
    ann = tau + rng.normal(0, 1.0, n)
    q = ((1 + ann / 100) ** 0.25 - 1) * 100               # back to quarterly % change
    return pd.Series(q, index=idx), pd.Series(tau, index=idx)

def test_filter_recovers_the_trend_better_than_the_raw_series():
    pi_q, tau = synthetic()
    y = T.annualise(pi_q, 4)
    q, s2 = T.fit_q(y.values)
    tr, _, _, _ = T.kalman(y.values, q, s2)
    e_model = np.sqrt(np.mean((tr[40:] - tau.values[40:]) ** 2)); e_raw = np.sqrt(np.mean((y.values[40:] - tau.values[40:]) ** 2))
    assert e_model < 0.5 * e_raw and 0.001 < q < 0.2

def test_real_time_trend_uses_no_future_data():
    pi_q, _ = synthetic()
    y = T.annualise(pi_q, 4)
    a = T.real_time_trend(y)
    y2 = y.copy(); y2.iloc[-1] = 50.0                       # a shock in the last quarter must not change any earlier value
    b = T.real_time_trend(y2)
    assert np.allclose(a["trend"].iloc[:-1], b["trend"].iloc[:-1])

def test_track_record_beats_last_year_when_noise_is_large():
    pi_q, _ = synthetic()
    out = T.build(pi_q)
    tr = out["track_record"]
    assert tr["n"] > 60 and tr["ratio_vs_last_year"] < 1.0
    assert out["lo80"] < out["trend"] < out["hi80"] and out["history"]

def test_track_record_significance_allows_for_the_four_quarter_overlap():
    from pipeline import nowcast
    pi_q, _ = synthetic()
    tr, d = T.track_record(pi_q, T.real_time_trend(T.annualise(pi_q, 4)))
    e = {k: (d["actual"] - d[k]).values for k in ("trend", "last_year", "target")}
    for k in ("last_year", "target"):
        assert tr[f"p_vs_{k}"] == pytest.approx(nowcast.dm_test(e[k], e["trend"], h=4)[1]) != pytest.approx(nowcast.dm_test(e[k], e["trend"])[1])
    assert tr["dm_h"] == 4

def test_the_sector_trend_uses_the_same_corrected_test():
    from pipeline import inflation_mct as M
    pi_q, _ = synthetic()
    rt = T.real_time_trend(T.annualise(pi_q, 4))
    assert M.track(pi_q, rt["trend"]) == T.track_record(pi_q, rt)[0]

def test_momentum_annualises_monthly_changes():
    m = pd.Series([0.2] * 12, index=pd.period_range("2026-01", periods=12, freq="M"))
    x = T.momentum(m)
    assert x["m3"] == pytest.approx((1.002 ** 12 - 1) * 100) and x["m6"] == pytest.approx(x["m3"]) and x["month"] == "2026-12"

def test_daily_never_raises(monkeypatch):
    def boom(): raise RuntimeError("no network")
    monkeypatch.setattr(T, "fetch", boom)
    assert T.daily()["status"] == "error"


def test_quarterly_fetch_falls_through_to_the_next_flow(monkeypatch):
    calls = []
    csv = "MEASURE: M,INDEX: I,TSEST: T,REGION: R,FREQ: F,TIME_PERIOD: t,OBS_VALUE: v\n2: Percentage change from previous period,999902: Trimmed Mean,20: Seasonally Adjusted,50: Weighted average,Q: Quarterly,2026-Q3,0.8\n"
    def fake(flow, key, start="1976"):
        calls.append((flow, key))
        if flow == "CPI_Q" and key == T.KEY_Q: raise RuntimeError("HTTP 404")
        return "u", csv.encode()
    monkeypatch.setattr(T.abs_api, "fetch_csv", fake)
    s, ident = T.fetch_quarterly()
    assert calls[:2] == [("CPI_Q", T.KEY_Q), ("CPI_Q", "..999902..Q")] and float(s.iloc[-1]) == 0.8
