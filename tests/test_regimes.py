import numpy as np, pandas as pd
from pipeline import regimes as r, nowcast as n
from tests.test_nowcast import make

def synthetic(informative_only_in_big_moves=True, seed=0, n_q=120):
    """GDP = trend + a signal that is only large in a few turning points; the 'model' sees the signal with noise."""
    rng = np.random.default_rng(seed); idx = pd.period_range("1995Q1", periods=n_q, freq="Q")
    shock = np.zeros(n_q); big = rng.choice(np.arange(30, n_q - 5), 12, replace=False); shock[big] = rng.choice([-1.5, 1.5], 12)
    noise = rng.normal(0, 0.25, n_q)
    trend = pd.Series(0.6, idx); actual = trend + shock + noise
    model = trend + shock * 0.8 + rng.normal(0, 0.15, n_q)
    mk = lambda s: pd.DataFrame({"actual": actual, "model": s, "bench": 0.6, "bench_roll": 0.6, "n_ind": 3, "weights": [{}] * n_q}, index=idx)
    return {"trend_only": mk(trend), "m": mk(model)}, pd.Series(actual.values, index=idx)

def test_tilt_predicts_surprise_most_at_turning_points():
    bts, g = synthetic(); d = r.frame(bts, "m"); x = r.ex_post(d)
    assert x["turning points (largest third)"]["slope"] > 0.6
    assert x["calm (smallest third of surprises)"]["slope"] < x["turning points (largest third)"]["slope"]

def test_gating_by_tilt_size_beats_trend_when_signal_is_concentrated():
    bts, g = synthetic(); d = r.frame(bts, "m"); res = r.ex_ante(d, "prev", g)
    assert res["tilt size"]["gated"]["ratio"] < 1.0
    assert res["calibrated"]["ex"]["ratio"] < 1.0 and 0 < res["calibrated"]["mean_b"] <= 1.5

def test_a_noise_model_is_not_rescued_by_the_gate_or_calibration():
    bts, g = synthetic(); rng = np.random.default_rng(9)
    bts["m"]["model"] = bts["trend_only"]["model"] + rng.normal(0, 0.5, len(g))
    d = r.frame(bts, "m"); res = r.ex_ante(d, "prev", g)
    assert res["calibrated"]["ex"]["ratio"] > 0.97          # calibration shrinks toward trend: close to 1, never a spurious win
    assert "ratio" in r.text({"prev": {"m": {"ex_post": r.ex_post(d), "ex_ante": res}}, "now": {}, "next": {}})

def test_gates_use_only_past_information():
    bts, g = synthetic(); d = r.frame(bts, "m")
    st = r._past_pct(d["tilt"].abs(), 1)
    d2 = d.copy(); d2.loc[d2.index[-1], "tilt"] = 99.0          # a huge future tilt must not change any earlier state
    st2 = r._past_pct(d2["tilt"].abs(), 1)
    assert st.iloc[:-1].fillna(-1).equals(st2.iloc[:-1].fillna(-1))

def test_run_end_to_end_on_the_synthetic_panel():
    g, panel, specs = make(quarters=122); g = g.iloc[:120]
    specs = {k: {**v, "group": "good" if k.startswith("good") else "noise"} for k, v in specs.items()}
    res = r.run(g, panel, specs, start=pd.Period("2008Q1", "Q"), models={"trend_only": r.R.VARIANTS["trend_only"], "combo_trend": r.R.VARIANTS["combo_trend"]}, horizons=("prev",))
    assert "combo_trend" in res["prev"] and "calibrated" in res["prev"]["combo_trend"]["ex_ante"]
