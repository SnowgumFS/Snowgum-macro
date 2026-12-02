import numpy as np, pandas as pd, pytest
from pipeline import component_model as M, nowcast as n

def synthetic(seed=0, nq=110):
    """Components driven by their own monthly indicators; GDP is their sum. A component bridge should beat a GDP-level trend."""
    rng = np.random.default_rng(seed); qs = pd.period_range("1995Q1", periods=nq, freq="Q")
    months = pd.period_range("1995-01", periods=nq * 3, freq="M")
    panel, specs, targets = {}, {}, {}
    for label, (_, names) in M.SPEC.items():
        if names:
            f = pd.Series(rng.normal(0, 1, len(months)), index=months)
            panel[names[0]] = f + rng.normal(0, 0.2, len(months)); specs[names[0]] = {"freq": "M", "lag_days": 20, "group": label}
            targets[label] = 0.05 + 0.15 * f.groupby(f.index.asfreq("Q")).mean().reindex(qs) + rng.normal(0, 0.03, nq)
        else:
            targets[label] = pd.Series(0.05 + rng.normal(0, 0.05, nq), index=qs)
    g = sum(targets.values())
    return g, targets, panel, specs

def test_component_sum_tracks_gdp_better_than_trend():
    g, targets, panel, specs = synthetic()
    bt, comp = M.backtest(g, targets, panel, specs, "prev", start=pd.Period("2008Q1", "Q"))
    tr = n.backtest(g, {}, {}, "prev", start=pd.Period("2008Q1", "Q"), method="baseline", trend={"window": 60})
    common = bt.index.intersection(tr.index)
    e_m = (bt.loc[common, "actual"] - bt.loc[common, "model"]); e_t = (tr.loc[common, "actual"] - tr.loc[common, "model"])
    assert len(common) > 40 and np.sqrt((e_m ** 2).mean()) < 0.7 * np.sqrt((e_t ** 2).mean())
    assert set(comp) == set(M.SPEC)

def test_components_without_indicators_fall_back_to_their_own_trend():
    g, targets, panel, specs = synthetic()
    bt, comp = M.backtest(g, targets, {}, {}, "prev", start=pd.Period("2008Q1", "Q"))      # no indicators at all
    assert len(bt) > 40 and all((c["weights"].map(lambda w: "baseline" in w)).all() for c in comp.values())

def test_live_sums_component_estimates():
    g, targets, panel, specs = synthetic()
    t = g.index[-1]; gp = g.iloc[:-1]; tg = {k: v.iloc[:-1] for k, v in targets.items()}
    pt, parts, src, det = M.live(gp, tg, panel, specs, t, n._end(t) + pd.Timedelta(days=30))
    assert set(parts) == set(M.SPEC) and pt == pytest.approx(sum(parts.values()))
    assert abs(pt - g.iloc[-1]) < 0.5

def test_targets_from_ana_exp_contributions():
    rows = []
    q = pd.period_range("2015Q1", periods=4, freq="Q")
    vals = {("FCE", "PHS"): .3, ("GFC_DWL", "PSS"): .1, ("GFC", "PSS"): .25, ("GFC", "GSS"): .05, ("FCE", "GGS"): .1,
            ("IST", "SSS"): 0., ("XGS", "SSS"): .2, ("MGS", "SSS"): -.2, ("SDE", "SSS"): 0.}
    for (item, sec), v in vals.items():
        for t in q:
            rows.append({"MEASURE: m": "TCH: c", "DATA_ITEM: d": f"{item}: i", "SECTOR: s": f"{sec}: s", "TSEST: t": "20: SA", "UNIT_MEASURE: u": "IP: p",
                         "TIME_PERIOD: t": str(t).replace("Q", "-Q"), "OBS_VALUE: v": v})
    from pipeline import components as C
    T = M.targets_from(C.load(pd.DataFrame(rows).to_csv(index=False).encode()))
    assert T["other private investment"].iloc[0] == pytest.approx(0.15) and T["imports"].iloc[0] == pytest.approx(-0.2)
    assert sum(T[k].iloc[0] for k in T) == pytest.approx(0.3 + 0.1 + 0.15 + 0.05 + 0.1 + 0.2 - 0.2)

def test_components_variant_runs_through_the_weekly_backtest_and_the_daily_build(tmp_path):
    import json
    from pipeline import nowcast_run as R, gdp_live as G
    g, targets, panel, specs = synthetic(nq=100)
    gp = g.iloc[:-2]; tg = {k: v.iloc[:-2] for k, v in targets.items()}
    today = n._end(gp.index[-1] + 1) + pd.Timedelta(days=40)        # the quarter after the last published one has ended: unpublished
    variants = {k: R.VARIANTS[k] for k in ("trend_only", "combo_trend", "components")}
    res = R.run_models(gp, panel, specs, today, start=pd.Period("2008Q1", "Q"), loo=(), profile_offsets=(), variants=variants, targets=tg)
    b = json.loads(json.dumps(R.backtest_blob(res, gp), default=float))
    assert b["scores"]["components"]["prev"]["ratio"] < 1
    out = G.build(gp, panel, specs, today, blob=b, vint=tmp_path, targets=tg)
    assert out["horizons"]["prev"]["model"] == "components" and out["horizons"]["prev"]["components"]
    cv = out["component_view"]
    assert cv["quarters"]["prev"]["rows"] and "household consumption" in cv["track_record"]
    out2 = G.build(gp, panel, specs, today, blob=b, vint=tmp_path, targets=None)       # targets unavailable: never picks components
    assert out2["horizons"]["prev"]["model"] != "components"


def test_component_shares_add_back_to_gdp():
    g, targets, panel, specs = synthetic()
    sh = M.shares(targets, g, list(g.index[:80]))
    assert sum(b for a, b in sh.values()) == pytest.approx(1.0, abs=1e-9) and sum(a for a, b in sh.values()) == pytest.approx(0.0, abs=1e-9)

def test_without_hard_data_the_components_add_up_to_the_aggregate_estimate():
    g, targets, panel, specs = synthetic()
    agg = pd.Series(0.7, index=g.index)                                   # any aggregate estimate
    bt, comp = M.backtest(g, targets, panel, specs, "next", start=pd.Period("2008Q1", "Q"), agg=agg)   # next quarter: no hard data for it
    assert np.allclose(bt["model"], 0.7) and all((c["source"] == "implied by aggregate").all() for c in comp.values())

def test_offsetting_components_get_small_pass_through():
    """Inventories that are always offset by imports should barely move GDP, even if each is perfectly measured."""
    g, targets, panel, specs = synthetic()
    targets = dict(targets)
    inv = targets["change in inventories"]
    targets["imports"] = -inv + 0.05 + (targets["imports"] - targets["imports"].mean()) * 0.01   # imports offset inventories one for one
    g = sum(targets.values())
    agg = g.rolling(4, min_periods=1).mean().shift(1).fillna(g.mean())
    bt, comp = M.backtest(g, targets, {k: v for k, v in panel.items() if k == "inventories"}, {"inventories": specs["inventories"]},
                          "prev", start=pd.Period("2008Q1", "Q"), agg=agg)
    last = [w for w in bt["weights"] if w][-1]
    assert last.get("change in inventories", 0.0) < 0.3                          # pass-through learned to be small

def test_component_news_improves_gdp_when_components_do_not_offset():
    g, targets, panel, specs = synthetic()
    agg = g.rolling(4, min_periods=1).mean().shift(1).fillna(g.mean())          # a weak aggregate: trailing mean
    bt, comp = M.backtest(g, targets, panel, specs, "prev", start=pd.Period("2008Q1", "Q"), agg=agg)
    c = bt.index
    e_m = np.sqrt(((bt["actual"] - bt["model"]) ** 2).mean()); e_a = np.sqrt(((g.reindex(c) - agg.reindex(c)) ** 2).mean())
    assert e_m < 0.85 * e_a
    assert (comp["household consumption"]["source"].loc[c] == "hard data").mean() > 0.8
    assert (comp["government consumption"]["source"].loc[c] == "implied by aggregate").all()

def test_live_with_no_data_yet_for_the_quarter_equals_the_aggregate():
    g, targets, panel, specs = synthetic()
    t = g.index[-1]; gp = g.iloc[:-1]; tg = {k: v.iloc[:-1] for k, v in targets.items()}
    early = {k: v[v.index < t.asfreq("M", "start")] for k, v in panel.items()}          # nothing published for quarter t yet
    coef = {"household consumption": 0.8, "change in inventories": 0.5}
    pt, eff, src, det = M.live(gp, tg, early, specs, t, n._end(t) - pd.Timedelta(days=80), agg=0.55, coef=coef)
    assert pt == pytest.approx(0.55) and set(src.values()) == {"implied by aggregate"}
    pt2, eff2, src2, det2 = M.live(gp, tg, panel, specs, t, n._end(t) + pd.Timedelta(days=30), agg=0.55, coef=coef)
    assert "hard data" in src2.values() and pt2 == pytest.approx(0.55 + sum(eff2.values())) and pt2 != pytest.approx(0.55)
    assert det2["household consumption"]["hard"] is not None and det2["government consumption"]["hard"] is None
