import numpy as np, pandas as pd, pytest
from pipeline import nowcast as n

def make(seed=0, quarters=120, noise=0.3, useful=True):
    """Monthly indicators that really drive quarterly GDP (when useful) plus pure noise indicators."""
    r = np.random.default_rng(seed)
    months = pd.period_range("1990-01", periods=quarters * 3, freq="M")
    f = pd.Series(r.normal(0, 1, len(months)), index=months).rolling(3, min_periods=1).mean()   # latent monthly activity
    M = pd.DataFrame({"good1": f + r.normal(0, noise, len(f)), "good2": f + r.normal(0, noise * 1.5, len(f)),
                      "junk1": r.normal(0, 1, len(f)), "junk2": r.normal(0, 1, len(f))}, index=months)
    qs = pd.period_range("1990Q1", periods=quarters, freq="Q")
    avg = f.groupby(f.index.asfreq("Q")).mean()
    g = (0.6 + (1.0 if useful else 0.0) * avg + r.normal(0, 0.15, len(qs))).reindex(qs)
    g.index = qs
    return g, M

def test_quarter_features_use_only_the_months_available():
    _, M = make()
    X3, X1, X0 = (n.quarter_features(M, k) for k in (3, 1, 0))
    q = pd.Period("2000Q2", "Q")
    m = pd.period_range("2000-04", periods=3, freq="M")
    assert X3.at[q, "good1"] == pytest.approx(M.loc[m, "good1"].mean())
    assert X1.at[q, "good1"] == pytest.approx(M.at[m[0], "good1"])
    prev = pd.period_range("2000-01", periods=3, freq="M")
    assert X0.at[q, "good1"] == pytest.approx(M.loc[prev, "good1"].mean())

def test_incomplete_quarter_is_not_imputed():
    _, M = make()
    M2 = M.copy(); M2.iloc[-1, :] = np.nan
    X = n.quarter_features(M2, 3)
    assert pd.isna(X.iloc[-1]).all() or X.index[-1] < M2.index[-1].asfreq("Q")

def test_no_look_ahead_forecast_unchanged_when_future_is_destroyed():
    g, M = make(); X = n.quarter_features(M, 3); t = g.index[90]
    base = n.nowcast_one(g, X, t)
    g2 = g.copy(); g2[g2.index > t] = 999.0                 # corrupt everything after t
    X2 = X.copy(); X2.loc[X2.index > t] = 999.0
    assert n.nowcast_one(g2, X2, t)[0] == pytest.approx(base[0])
    g3 = g.copy(); g3.at[t] = 999.0                          # the target itself must not enter its own forecast
    assert n.nowcast_one(g3, X, t)[0] == pytest.approx(base[0])

def test_useful_indicators_beat_the_benchmark_and_horizon_order_is_sensible():
    g, M = make()
    s = {h: n.score(n.backtest(g, M, h)) for h in ("prev", "now", "next")}
    assert s["prev"]["rel_rmse"] < 0.7 and s["prev"]["oos_r2"] > 0.5 and s["prev"]["dm_p"] < 0.05
    assert s["prev"]["rmse"] <= s["now"]["rmse"] <= s["next"]["rmse"] + 1e-9     # more information, smaller error

def test_pure_noise_indicators_do_not_beat_the_benchmark():
    g, M = make(useful=False)
    s = n.score(n.backtest(g, M, "prev"))
    assert s["rel_rmse"] > 0.95 and not (s["dm_p"] < 0.01 and s["rel_rmse"] < 1)

def test_dm_test_known_cases():
    e = np.random.default_rng(1).normal(size=60)
    stat, p = n.dm_test(e, e * 0.5)
    assert stat > 0 and p < 0.05
    assert n.dm_test(e, e)[1] != n.dm_test(e, e)[1]          # identical errors: undefined, reported as NaN
