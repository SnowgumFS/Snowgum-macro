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

def test_dm_test_allows_for_overlapping_forecasts():
    """Two equally good forecasts whose loss difference is an overlapping four-period sum: at h=1 the test cries wolf, at h=4 it does not."""
    rng = np.random.default_rng(3); false1 = false4 = 0; N = 400
    for _ in range(N):
        u = rng.normal(size=143); d = np.convolve(u, np.ones(4), "valid")      # 140 values, correlated up to lag 3, mean zero
        e1, e2 = np.sqrt(np.maximum(d, 0)), np.sqrt(np.maximum(-d, 0))         # e1^2 - e2^2 = d
        false1 += n.dm_test(e1, e2)[1] < 0.10; false4 += n.dm_test(e1, e2, h=4)[1] < 0.10
    assert false1 / N > 0.30 and false4 / N < 0.18

def test_dm_test_falls_back_to_newey_west_when_the_variance_is_not_positive():
    d = np.array([1.0, -1.0] * 15) + np.random.default_rng(5).normal(0.1, 0.3, 30)     # alternating: strong negative lag-1 autocovariance
    e1, e2 = np.sqrt(np.maximum(d, 0)), np.sqrt(np.maximum(-d, 0))                    # e1^2 - e2^2 = d
    k = len(d); m = d - d.mean(); g0, g1 = np.mean(m * m), np.mean(m[1:] * m[:-1])
    assert g0 + 2 * g1 < 0                                                            # the equal-weight variance is negative
    stat, p = n.dm_test(e1, e2, h=2)
    var = (g0 + 2 * 0.5 * g1 * (k - 1) / k) / k
    assert var > 0 and stat == pytest.approx(np.sqrt((k + 1 - 4 + 2 / k) / k) * d.mean() / np.sqrt(var)) and 0 < p < 1

def test_next_quarter_tests_use_a_two_quarter_horizon():
    q = pd.Period("2010Q1", "Q")
    assert n.DM_H == {h: n.gdp_age(n.horizon_def(h)[0], q) for h in n.DM_H} == {"prev": 1, "now": 1, "next": 2}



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
    today = n._end(t) + pd.Timedelta(days=n.ASOF["prev"])     # exactly the 'prev' as-of date
    live = n.live_nowcast(g, panel, specs, t, today, ragged=False)
    X = n.quarter_features(panel, specs, "prev")
    assert live["point"] == pytest.approx(n.nowcast_one(g, X, t)[0])

def test_live_nowcast_for_an_unpublished_quarter_uses_only_data_published_by_today():
    # Calendar mode (the backtest's information set): the panel deliberately holds data beyond 'today', and the lag rule must hide it.
    g, panel, specs = make(quarters=122)                      # indicators run to Jun 2020; GDP published to 2019Q4
    gp = g.iloc[:120]; t = g.index[120]                        # target 2020Q1
    today = n._end(gp.index[-1]) + pd.Timedelta(days=65)       # 5 Mar 2020: January is out (31 Jan + 30d lag), March is not
    a = n.live_nowcast(gp, panel, specs, t, today, ragged=False)
    panel2 = {k: v.copy() for k, v in panel.items()}
    for v in panel2.values(): v.loc[v.index >= pd.Period("2020-03", "M")] = 999.0
    b = n.live_nowcast(gp, panel2, specs, t, today, ragged=False)
    assert a is not None and a["point"] == pytest.approx(b["point"])
    panel3 = {k: v.copy() for k, v in panel.items()}
    for v in panel3.values(): v.loc[v.index == pd.Period("2020-01", "M")] = 999.0     # January IS published by today, so it must matter
    c = n.live_nowcast(gp, panel3, specs, t, today, ragged=False)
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


# ---- iteration 4: pandemic exclusion, trend baseline, supervised factor, CV ridge, publication-age training

PAND = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))

def make_shocked(seed=1, quarters=140, drift=0.0):
    """Informative indicators, a downward drift in growth (optional) and a violent pandemic episode unrelated to the indicators."""
    g, panel, specs = make(seed=seed, quarters=quarters, noise=0.2)
    g = g.copy()
    if drift: g = g - np.linspace(0, drift, len(g))
    g.loc[PAND[0]:PAND[1]] = [0.3, -7.0, 3.4, 2.0, -1.0, 3.5, 1.0, 0.8]
    return g, panel, specs

def _rmse(bt, lo="2012Q1", hi="2019Q4"):
    b = bt[(bt.index >= pd.Period(lo, "Q")) & (bt.index <= pd.Period(hi, "Q"))]
    return float(np.sqrt(((b["actual"] - b["model"]) ** 2).mean()))

def test_keeping_the_pandemic_out_of_estimation_protects_forecasts_made_after_it():
    g, panel, specs = make_shocked()
    kw = dict(start=pd.Period("2022Q3", "Q"))
    with_p = n.backtest(g, panel, specs, "prev", **kw); without = n.backtest(g, panel, specs, "prev", exclude=PAND, **kw)
    assert _rmse(without, "2022Q3", "2024Q4") < 0.9 * _rmse(with_p, "2022Q3", "2024Q4")

def test_anchor_skips_excluded_quarters():
    g = pd.Series(1.0, index=pd.period_range("2015Q1", periods=30, freq="Q")); g.loc[PAND[0]:PAND[1]] = -50.0
    A = n.anchor_series(g, 1, window=4, exclude=PAND)
    assert A[pd.Period("2022Q2", "Q")] == pytest.approx(1.0)                      # four normal quarters, the -50s ignored
    assert n.anchor_series(g, 1, window=4)[pd.Period("2022Q2", "Q")] < 0           # without exclusion the pandemic is in the mean
    assert np.isnan(A[g.index[-1] + 3])                                             # nothing beyond what was published

def test_ols_trend_baseline_follows_a_downward_drift_that_a_mean_cannot():
    g, panel, specs = make(seed=3, quarters=120, noise=0.2); g = g - np.linspace(0, 1.2, len(g))
    kw = dict(start=pd.Period("2008Q1", "Q"))
    plain = n.backtest(g, panel, specs, "prev", **kw)
    tr = n.backtest(g, panel, specs, "prev", trend={"window": 40}, **kw)
    base = n.backtest(g, panel, specs, "prev", method="baseline", trend={"window": 40}, **kw)
    assert _rmse(tr, "2008Q1", "2019Q4") < 0.7 * _rmse(plain, "2008Q1", "2019Q4")
    assert abs((base["actual"] - base["model"]).mean()) < 0.15 and abs((plain["actual"] - plain["model"]).mean()) > 0.15
    assert set(base["weights"].iloc[0]) == {"baseline"}

def test_a_quarter_not_yet_published_is_never_used_for_fitting():
    g, panel, specs = make(); X = n.quarter_features(panel, specs, "next"); t = g.index[90]
    base = n.nowcast_one(g, X, t, age=2)[0]
    g2 = g.copy(); g2.at[t - 1] = 999.0                                              # GDP for t-1 is not out at a 'next' horizon
    assert n.nowcast_one(g2, X, t, age=2)[0] == pytest.approx(base)
    assert n.nowcast_one(g2, X, t, age=1)[0] != pytest.approx(base)                  # but at age 1 it legitimately is
    bt = n.backtest(g, panel, specs, "next", start=pd.Period("2010Q1", "Q"))
    bt2 = n.backtest(g2, panel, specs, "next", start=pd.Period("2010Q1", "Q"))
    assert bt.at[t, "model"] == pytest.approx(bt2.at[t, "model"])

def test_pls_and_cv_ridge_beat_the_benchmark_have_no_look_ahead_and_report_weights():
    g, panel, specs = make(); specs = _with_groups(specs); groups = {k: v["group"] for k, v in specs.items()}
    X = n.quarter_features(panel, specs, "prev"); t = g.index[90]
    for method in ("pls", "ridge_cv"):
        sc = n.score(n.backtest(g, panel, specs, "prev", start=pd.Period("2005Q1", "Q"), method=method, trend={"window": 60}))
        assert sc["rel_rmse"] < 0.8 and sc["corr"] > 0.6, (method, sc)
        point, w = n.nowcast_one(g, X, t, method=method, groups=groups)
        assert abs(sum(w.values()) - 1) < 1e-9 and max(w["good1"], w["good2"]) > max(w["junk1"], w["junk2"])
        g2 = g.copy(); g2[g2.index >= t] = 999.0; X2 = X.copy(); X2.loc[X2.index > t] = 999.0
        assert n.nowcast_one(g2, X2, t, method=method, groups=groups)[0] == pytest.approx(point)

def test_a_blend_is_not_worse_than_its_best_single_input_when_the_inputs_are_informative():
    g, panel, specs = make(seed=5, noise=0.25); specs = _with_groups(specs)
    kw = dict(start=pd.Period("2005Q1", "Q"), trend={"window": 60})
    single = _rmse(n.backtest(g, panel, specs, "prev", only=("good1",), **kw), "2005Q1", "2019Q4")
    for method in ("combo_skill", "pls", "ridge_cv"):
        blend = _rmse(n.backtest(g, panel, specs, "prev", method=method, **kw), "2005Q1", "2019Q4")
        assert blend <= single * 1.05, (method, blend, single)

def test_only_restricts_the_model_to_the_named_indicators():
    g, panel, specs = make()
    bt = n.backtest(g, panel, specs, "prev", start=pd.Period("2010Q1", "Q"), only=("good2",))
    assert set(k for w in bt["weights"] for k in w) == {"good2"}

def test_winsorising_stops_one_freak_indicator_print_moving_the_forecast_much():
    g, panel, specs = make(); X = n.quarter_features(panel, specs, "prev"); t = g.index[90]
    X2 = X.copy(); X2.at[t, "good1"] = 1e6
    clipped = n.nowcast_one(g, X2, t, winsor=3.5)[0]; sane = n.nowcast_one(g, X, t)[0]
    assert abs(clipped - sane) < 8 and abs(n.nowcast_one(g, X2, t)[0] - sane) > 1000

def test_skill_weights_give_noise_inputs_nothing_where_inverse_mse_gives_them_a_share():
    g, panel, specs = make(seed=7, noise=0.25); X = n.quarter_features(panel, specs, "prev"); t = g.index[100]
    train = [q for q in g.index if q < t]
    inv, sk = n._weights(g, X, train), n._weights(g, X, train, skill=True)
    junk = lambda w: w.get("junk1", 0) + w.get("junk2", 0)
    assert junk(inv) > 0.05 and junk(sk) < junk(inv) / 3 and sk["good1"] + sk["good2"] > inv["good1"] + inv["good2"]
    assert abs(sum(sk.values()) - 1) < 1e-9

def test_with_no_informative_input_the_skill_blend_falls_back_to_the_baseline():
    g, panel, specs = make(useful=False, seed=2)
    bt = n.backtest(g, panel, specs, "prev", start=pd.Period("2010Q1", "Q"), method="combo_skill", trend={"window": 60})
    base = n.backtest(g, panel, specs, "prev", start=pd.Period("2010Q1", "Q"), method="baseline", trend={"window": 60})
    assert float(np.sqrt(((bt["actual"] - bt["model"]) ** 2).mean())) <= 1.1 * float(np.sqrt(((base["actual"] - base["model"]) ** 2).mean()))


def test_live_features_follow_the_data_not_the_assumed_calendar():
    """Ragged edge: the live row uses the months actually published; training rows use the same months of their own quarter."""
    months = pd.period_range("2000-01", "2010-08", freq="M")            # data end in August: two months of 2010Q3 are out
    s = pd.Series(np.arange(len(months), dtype=float), index=months)
    q = pd.Series(np.arange(42, dtype=float), index=pd.period_range("2000Q1", periods=42, freq="Q"))   # quarterly, through 2010Q2
    X = n.quarter_features_live({"m": s, "q": q}, {"m": {"freq": "M", "lag_days": 999}, "q": {"freq": "Q", "lag_days": 999}}, pd.Period("2010Q3", "Q"))
    t = pd.Period("2010Q3", "Q")
    assert X.at[t, "m"] == pytest.approx(s[[pd.Period("2010-07", "M"), pd.Period("2010-08", "M")]].mean())   # lag_days ignored
    h = pd.Period("2005Q2", "Q")
    assert X.at[h, "m"] == pytest.approx(s[[pd.Period("2005-04", "M"), pd.Period("2005-05", "M")]].mean())   # same two-month pattern
    assert X.at[t, "q"] == q[pd.Period("2010Q2", "Q")] and X.at[h, "q"] == q[pd.Period("2005Q1", "Q")]        # stepped back one quarter

def test_a_new_release_changes_the_live_estimate_the_day_it_lands():
    g, panel, specs = make(quarters=122); gp = g.iloc[:119]; t = gp.index[-1] + 1
    cut = {k: v[v.index <= t.asfreq("M", "start")] for k, v in panel.items()}      # only the first month of t is out
    more = {k: v[v.index <= t.asfreq("M", "start") + 1] for k, v in panel.items()}  # a second month arrives
    a = n.live_nowcast(gp, cut, specs, t, pd.Timestamp("2020-01-01"))["point"]
    b = n.live_nowcast(gp, more, specs, t, pd.Timestamp("2020-01-01"))["point"]     # same day: only the data changed
    assert a != b
