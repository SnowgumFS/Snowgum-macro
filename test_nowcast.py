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


def test_weights_are_returned_and_sum_to_one():
    g, panel, specs = make(); X = n.quarter_features(panel, specs, "prev")
    point, w = n.nowcast_one(g, X, g.index[90])
    assert abs(sum(w.values()) - 1) < 1e-9 and set(w) <= set(panel)
    assert max(w["good1"], w["good2"]) > max(w["junk1"], w["junk2"])         # informative series carry the weight

def test_live_nowcast_matches_named_horizon_when_the_dates_coincide():
    g, panel, specs = make(); t = g.index[100]
    today = n._end(t) + pd.Timedelta(days=60)                  # exactly the 'prev' as-of date
    live = n.live_nowcast(g, panel, specs, t, today)
    X = n.quarter_features(panel, specs, "prev")
    assert live["point"] == pytest.approx(n.nowcast_one(g, X, t)[0])

def test_live_nowcast_for_an_unpublished_quarter_uses_only_data_published_by_today():
    g, panel, specs = make(quarters=122)                      # indicators run to Jun 2020; GDP published to 2019Q4
    gp = g.iloc[:120]; t = g.index[120]                        # target 2020Q1
    today = n._end(gp.index[-1]) + pd.Timedelta(days=65)       # 5 Mar 2020: January is out (31 Jan + 30d lag), March is not
    a = n.live_nowcast(gp, panel, specs, t, today)
    panel2 = {k: v.copy() for k, v in panel.items()}
    for v in panel2.values(): v.loc[v.index >= pd.Period("2020-03", "M")] = 999.0
    b = n.live_nowcast(gp, panel2, specs, t, today)
    assert a is not None and a["point"] == pytest.approx(b["point"])
    panel3 = {k: v.copy() for k, v in panel.items()}
    for v in panel3.values(): v.loc[v.index == pd.Period("2020-01", "M")] = 999.0     # January IS published by today, so it must matter
    c = n.live_nowcast(gp, panel3, specs, t, today)
    assert c["point"] != pytest.approx(a["point"])


def test_publication_age_of_gdp_by_horizon():
    t = pd.Period("2015Q3", "Q")
    assert n.gdp_age(60, t) == 1 and n.gdp_age(-16, t) == 1 and n.gdp_age(-107, t) == 2
    assert n.gdp_age(-31, t) == 2 and n.gdp_age(-27, t) == 1        # GDP for the last quarter is out 63 days after it ends, i.e. 28 days before this quarter ends

def test_anchor_uses_only_published_quarters():
    g = pd.Series(np.arange(30, dtype=float), index=pd.period_range("2010Q1", periods=30, freq="Q"))
    A = n.anchor_series(g, 2, window=4)
    t = pd.Period("2015Q1", "Q")                               # k=2: mean of quarters t-5..t-2
    assert A[t] == pytest.approx(np.mean([g[t - j] for j in range(2, 6)]))
    assert np.isnan(A[g.index[3]])                             # not enough history yet

def test_anchor_removes_a_regime_shift_bias_that_plain_model_keeps():
    g, panel, specs = make(quarters=120, noise=0.3)
    g = g.copy(); g.iloc[80:] = g.iloc[80:] - 1.0               # GDP growth steps down by a full point, indicators do not
    plain = n.backtest(g, panel, specs, "prev", start=pd.Period("2012Q1", "Q"))
    anch = n.backtest(g, panel, specs, "prev", start=pd.Period("2012Q1", "Q"), anchor=12)
    late = lambda b: b[b.index >= pd.Period("2013Q1", "Q")]
    assert abs(late(anch)["model"] - late(anch)["actual"]).mean() < abs(late(plain)["model"] - late(plain)["actual"]).mean()


def _with_groups(specs):
    return {k: {**v, "group": "good" if k.startswith("good") else "noise"} for k, v in specs.items()}

def test_factor_and_ridge_beat_the_benchmark_on_informative_indicators():
    g, panel, specs = make(); specs = _with_groups(specs)
    for method in ("factor", "ridge"):
        sc = n.score(n.backtest(g, panel, specs, "prev", start=pd.Period("2005Q1", "Q"), method=method))
        assert sc["rel_rmse"] < 0.8 and sc["corr"] > 0.6, (method, sc)

def test_factor_method_has_no_look_ahead():
    g, panel, specs = make(); specs = _with_groups(specs)
    X = n.quarter_features(panel, specs, "prev"); t = g.index[90]
    groups = {k: v["group"] for k, v in specs.items()}
    base = n.nowcast_one(g, X, t, method="factor", groups=groups)[0]
    g2 = g.copy(); g2[g2.index >= t] = 999.0
    X2 = X.copy(); X2.loc[X2.index > t] = 999.0
    assert n.nowcast_one(g2, X2, t, method="factor", groups=groups)[0] == pytest.approx(base)

def test_compound_and_yoy_table():
    assert n.compound([1, 1, 1, 1]) == pytest.approx((1.01 ** 4 - 1) * 100)
    g = pd.Series(np.full(20, 0.5), index=pd.period_range("2015Q1", periods=20, freq="Q"))
    bt = pd.DataFrame({"actual": g, "model": g + 0.2, "bench": 0.5, "bench_roll": 0.5, "n_ind": 3, "weights": [{}] * 20}).iloc[8:]
    y = n.yoy_table(g, bt)
    assert (y["actual"] - n.compound([0.5] * 4)).abs().max() < 1e-9
    # a +0.2 error in the latest quarter moves year-on-year growth by about +0.2 (it enters once), not by four times that
    assert (y["model"] - y["actual"]).mean() == pytest.approx(0.2, abs=0.01)

def test_yoy_for_next_horizon_uses_the_intermediate_nowcast():
    g = pd.Series(np.full(20, 0.5), index=pd.period_range("2015Q1", periods=20, freq="Q"))
    mk = lambda m: pd.DataFrame({"actual": g, "model": g + m, "bench": 0.5, "bench_roll": 0.5, "n_ind": 3, "weights": [{}] * 20}).iloc[8:]
    y = n.yoy_table(g, mk(0.4), bt_now=mk(0.1), age=2)
    assert (y["model"] - y["actual"]).mean() == pytest.approx(0.5, abs=0.02)             # 0.4 for quarter t plus 0.1 for quarter t-1

def test_error_profile_improves_as_the_quarter_end_approaches():
    g, panel, specs = make(noise=0.2)
    pr = n.profile(g, panel, specs, offsets=(-107, -16, 60), start=pd.Period("2008Q1", "Q"), anchor=12)
    assert pr["rmse"].iloc[0] > pr["rmse"].iloc[1] > pr["rmse"].iloc[2]
