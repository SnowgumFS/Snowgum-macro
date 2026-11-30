import numpy as np, pandas as pd, pytest
from pipeline import nowcast as n

def spec(freq="M", lag=30): return {"freq": freq, "lag_days": lag}

def make(seed=0, quarters=120, noise=0.3, useful=True, lag=30):
    """Monthly indicators that really drive quarterly GDP (when useful) plus pure-noise indicators."""
    r = np.random.default_rng(seed)
    months = pd.period_range("1990-01", periods=quarters * 3, freq="M")
    f = pd.Series(r.normal(0, 1, len(months)), index=months).rolling(3, min_periods=1).mean()
    panel = {"good1": f + r.normal(0, noise, len(f)), "good2": f + r.normal(0, noise * 1.5, len(f)),
             "junk1": pd.Series(r.normal(0, 1, len(f)), index=months), "junk2": pd.Series(r.normal(0, 1, len(f)), index=months)}
    qs = pd.period_range("1990Q1", periods=quarters, freq="Q")
    avg = f.groupby(f.index.asfreq("Q")).mean()
    g = (0.6 + (1.0 if useful else 0.0) * avg + r.normal(0, 0.15, len(qs))).reindex(qs)
    return g, panel, {k: spec("M", lag) for k in panel}

def test_publication_lag_decides_what_is_visible():
    g, panel, specs = make()
    q = pd.Period("2000Q2", "Q"); months = pd.period_range("2000-04", periods=3, freq="M")
    # prev (as-of = quarter end + 60d): a 30-day lag shows all three months.
    X = n.quarter_features(panel, specs, "prev")
    assert X.at[q, "good1"] == pytest.approx(panel["good1"].loc[months].mean())
    # now (as-of = 16 days before quarter end): with a 30-day lag only April has been published (May is out on 30 June).
    Xn = n.quarter_features(panel, specs, "now")
    assert Xn.at[q, "good1"] == pytest.approx(panel["good1"].at[months[0]])
    # a fast series (lag 5 days) has April and May.
    fast = {k: spec("M", 5) for k in panel}
    assert n.quarter_features(panel, fast, "now").at[q, "good1"] == pytest.approx(panel["good1"].loc[months[:2]].mean())
    # a slow series (lag 50 days) has no month of the current quarter yet, so it uses the previous quarter.
    slow = {k: spec("M", 50) for k in panel}
    prev = pd.period_range("2000-01", periods=3, freq="M")
    assert n.quarter_features(panel, slow, "now").at[q, "good1"] == pytest.approx(panel["good1"].loc[prev].mean())

def test_quarterly_series_with_long_lag_is_stale_by_whole_quarters():
    qs = pd.period_range("2000Q1", periods=40, freq="Q")
    s = pd.Series(np.arange(40, dtype=float), index=qs)
    X = n.quarter_features({"jv": s}, {"jv": spec("Q", 50)}, "prev")     # published 50d after quarter end; as-of is +60d
    assert X.at[pd.Period("2005Q1", "Q"), "jv"] == s.at[pd.Period("2005Q1", "Q")]
    Xn = n.quarter_features({"jv": s}, {"jv": spec("Q", 50)}, "now")     # a quarterly series out 50 days after quarter end is available for last quarter by day 75
    assert Xn.at[pd.Period("2005Q1", "Q"), "jv"] == s.at[pd.Period("2004Q4", "Q")]

def test_no_look_ahead_forecast_unchanged_when_future_is_destroyed():
    g, panel, specs = make(); X = n.quarter_features(panel, specs, "prev"); t = g.index[90]
    base = n.nowcast_one(g, X, t)
    g2 = g.copy(); g2[g2.index > t] = 999.0
    X2 = X.copy(); X2.loc[X2.index > t] = 999.0
    assert n.nowcast_one(g2, X2, t)[0] == pytest.approx(base[0])
    g3 = g.copy(); g3.at[t] = 999.0
    assert n.nowcast_one(g3, X, t)[0] == pytest.approx(base[0])

def test_useful_indicators_beat_the_benchmark_and_more_information_means_smaller_error():
    g, panel, specs = make()
    s = {h: n.score(n.backtest(g, panel, specs, h)) for h in ("prev", "now", "next")}
    assert s["prev"]["rel_rmse"] < 0.7 and s["prev"]["oos_r2"] > 0.5 and s["prev"]["dm_p"] < 0.05
    print({h: round(v["rmse"], 3) for h, v in s.items()})
    assert s["prev"]["rmse"] < s["now"]["rmse"] < s["next"]["rmse"]

def test_pure_noise_indicators_do_not_beat_the_benchmark():
    g, panel, specs = make(useful=False)
    s = n.score(n.backtest(g, panel, specs, "prev"))
    assert s["rel_rmse"] > 0.95 and not (s["dm_p"] < 0.01 and s["rel_rmse"] < 1)

def test_dm_test_known_cases():
    e = np.random.default_rng(1).normal(size=60)
    stat, p = n.dm_test(e, e * 0.5)
    assert stat > 0 and p < 0.05
    assert n.dm_test(e, e)[1] != n.dm_test(e, e)[1]


def test_short_history_series_is_kept_but_earns_weight_slowly():
    g, panel, specs = make(noise=0.1)
    short = panel["good1"].copy()
    panel2 = {"short_good": short[short.index >= pd.Period("2012-01", "M")], "long_good": panel["good2"]}
    specs2 = {k: spec("M", 30) for k in panel2}
    X = n.quarter_features(panel2, specs2, "prev"); train = list(g.index[:115])
    w_default = n._weights(g, X, train)                      # default rules: 24 obs and 8 scored quarters needed
    w_short = n._weights(g, X, train, min_obs={"short_good": 16}, min_oos={"short_good": 6})
    assert "short_good" in w_short and 0 < w_short["short_good"] < w_short["long_good"]   # earns less than a full-history twin
    assert abs(sum(w_short.values()) - 1) < 1e-9
    # and before it has the minimum overlap it contributes nothing at all
    early = list(g.index[:50])
    assert "short_good" not in n._weights(g, X, early, min_obs={"short_good": 16}, min_oos={"short_good": 6})
