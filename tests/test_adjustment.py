import numpy as np, pandas as pd, pytest
from pipeline import adjustment as A, nowcast as n

EX = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))
CFG = {"indicators": {"a": {"sign": 1, "group": "business"}, "b": {"sign": 1, "group": "business"},
                      "c": {"sign": -1, "group": "labour"}, "d": {"sign": 1, "group": "consumer"}},
       "cap": 0.3, "cap_sensitivity": [0.15, None], "shrink_k": 10, "min_past": 12, "min_fit": 16, "min_groups": 2}

def world(n_q=100, seed=0, informative=True):
    rng = np.random.default_rng(seed); idx = pd.period_range("1998Q1", periods=n_q, freq="Q")
    cyc = pd.Series(rng.normal(0, 1, n_q), index=idx)
    X = pd.DataFrame({"a": cyc + rng.normal(0, .6, n_q), "b": cyc + rng.normal(0, .6, n_q), "c": -cyc + rng.normal(0, .6, n_q),
                      "d": cyc + rng.normal(0, .6, n_q)}, index=idx)
    trend = pd.Series(0.5, index=idx)
    actual = trend + (0.25 * cyc if informative else 0) + rng.normal(0, 0.2, n_q)
    tr = pd.DataFrame({"actual": actual, "model": trend}, index=idx)
    return tr, X, cyc

def test_signed_groups_make_the_index_track_the_cycle():
    tr, X, cyc = world()
    D, G = A.diffusion(X, CFG, EX)
    ok = D.dropna().index
    assert np.corrcoef(D[ok], cyc[ok])[0, 1] > 0.8 and set(G.columns) == {"business", "labour", "consumer"}

def test_zscores_use_only_the_past():
    tr, X, _ = world()
    z1 = A.zscores(X, EX); X2 = X.copy(); X2.iloc[-1] = 99.0
    z2 = A.zscores(X2, EX)
    assert np.allclose(z1.iloc[:-1].fillna(0), z2.iloc[:-1].fillna(0))

def test_adjustment_beats_trend_when_the_index_is_informative_and_is_capped():
    tr, X, _ = world()
    bt, _ = A.backtest(tr, X, "prev", CFG, EX)
    s = A.summary(bt, EX)
    assert s["ratio"] < 0.9 and s["direction_hit_rate"] > 0.6 and bt["adj"].abs().max() <= 0.3 + 1e-12

def test_adjustment_stays_small_when_the_index_is_noise():
    tr, X, _ = world(informative=False, seed=4)
    bt, _ = A.backtest(tr, X, "prev", CFG, EX)
    s = A.summary(bt, EX)
    assert s["ratio"] < 1.05 and s["mean_abs_adj"] < 0.08          # shrinkage and the zero floor keep a useless index near zero

def test_no_adjustment_until_enough_history():
    tr, X, _ = world()
    bt, _ = A.backtest(tr, X, "prev", CFG, EX)
    assert (bt["adj"].iloc[:20] == 0).all()

def test_fade_removes_the_adjustment_as_components_complete():
    sh = {"cons": (0.0, 0.5), "inv": (0.0, 0.3), "gov": (0.0, 0.2)}
    assert A.fade(sh, {}) == 1.0
    assert A.fade(sh, {"cons": 2 / 3}) == pytest.approx(1 - 0.5 * 2 / 3)
    assert A.fade(sh, {"cons": 1, "inv": 1, "gov": 1}) == 0.0

def test_completeness_by_horizon():
    m = {"freq": "M", "lag_days": 25}; q = {"freq": "Q", "lag_days": 58}
    assert A.completeness(m, "next") == 0.0 and A.completeness(m, "prev") == 1.0 and A.completeness(q, "prev") == 1.0
    assert 0 < A.completeness(m, "now") < 1

def test_live_uses_the_same_rule():
    tr, X, _ = world()
    err = tr["actual"] - tr["model"]
    t = X.index[-1]
    out = A.live(None, 0.5, X, err.iloc[:-1], t, CFG, EX)
    assert out["beta"] is not None and abs(out["adj"]) <= 0.3 and out["point"] == pytest.approx(0.5 + out["adj"], abs=1e-3)

def test_adjustment_variants_run_through_the_weekly_backtest_and_daily_build(tmp_path, monkeypatch):
    import json
    from pipeline import nowcast_run as R, gdp_live as G
    from tests.test_component_model import synthetic
    g, targets, panel, specs = synthetic(nq=100)
    # a diffusion-only survey that tracks GDP's deviation from trend
    months = panel[next(iter(panel))].index
    q = g.reindex(months.asfreq("Q")).values
    panel = dict(panel); specs = dict(specs)
    panel["nab_trading"] = pd.Series(q * 10, index=months); specs["nab_trading"] = {"freq": "M", "lag_days": 14, "group": "surveys", "diffusion_only": True}
    panel["hours_worked"] = pd.Series(q + np.random.default_rng(2).normal(0, .2, len(q)), index=months); specs["hours_worked"] = {"freq": "M", "lag_days": 20, "group": "labour"}
    gp = g.iloc[:-2]; tg = {k: v.iloc[:-2] for k, v in targets.items()}
    today = n._end(gp.index[-1] + 1) + pd.Timedelta(days=40)
    variants = {k: R.VARIANTS[k] for k in ("trend_only", "combo_trend", "trend_adj", "components_adj")}
    res = R.run_models(gp, panel, specs, today, start=pd.Period("2008Q1", "Q"), loo=(), profile_offsets=(), variants=variants, targets=tg)
    assert "nab_trading" not in res["horizons"]["combo_trend"]["prev"][0]["mean_weights"]          # never a bridge input
    assert res["adjust"]["now"]["summary"]["n"] > 20 and "adjustment" in res["live"]["trend_adj"]["now"]
    b = json.loads(json.dumps(R.backtest_blob(res, gp), default=float))
    assert "adjust" in b and "components_adj" in b
    out = G.build(gp, panel, specs, today, blob=b, vint=tmp_path, targets=tg)
    assert set(out["horizons"]) == {"prev", "now", "next"}
    assert "ADJUSTMENT FACTOR" in R.text(res, "synthetic")
