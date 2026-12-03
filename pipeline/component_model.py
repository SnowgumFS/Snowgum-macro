"""Component (expenditure-side) GDP nowcast, in the spirit of the Atlanta Fed's GDPNow.

GDP growth is the sum of the published contributions to growth of its expenditure components (verified by `check-components`:
the ABS contributions add to GDP growth within one-decimal rounding). Each component gets its OWN bridge model, fed only by the
indicators that measure it, so a hard release moves only the component it measures and is not diluted by a blend fitted to total
GDP. Components with no timely indicator (government consumption and public investment, the statistical discrepancy) use their own
trend. The GDP estimate is the sum.

Each component bridge uses the same engine as the aggregate models (skill-weighted bridges around an OLS trend, pandemic quarters
left out of estimation, inputs that show no out-of-sample skill get zero weight), so the comparison with the aggregate models is like
for like. The target for each component is its ABS contribution to growth (ANA_EXP, measure TCH, seasonally adjusted)."""
import io
import numpy as np, pandas as pd
from . import abs_api, nowcast, components as C

# label: (how to build the target from ANA_EXP contributions, indicators that measure it)
# target recipe: list of (sign, DATA_ITEM, SECTOR); 'other private investment' is private GFCF less dwellings.
SPEC = {
    "household consumption":     ([(1, "FCE", "PHS")], ["household_spending_real", "household_spending", "hours_worked", "unemployment_rate_change", "unemployment_rate_yoy", "westpac_consumer_sentiment_h3"]),
    "dwelling investment":       ([(1, "GFC_DWL", "PSS")], ["house_approvals_private_yoy", "dwelling_commencements", "building_commenced", "housing_lending", "construction_work_done"]),
    "other private investment":  ([(1, "GFC", "PSS"), (-1, "GFC_DWL", "PSS")], ["capex_actual", "construction_work_done", "nab_business_conditions_h3", "credit_growth", "credit_growth_yoy"]),
    "public investment":         ([(1, "GFC", "GSS")], []),
    "government consumption":    ([(1, "FCE", "GGS")], []),
    "change in inventories":     ([(1, "IST", "SSS")], ["inventories"]),
    "exports":                   ([(1, "XGS", "SSS")], ["goods_exports_volume", "goods_exports", "commodity_prices_aud"]),
    "imports":                   ([(1, "MGS", "SSS")], ["goods_imports_volume", "goods_imports", "household_spending_real", "capex_actual"]),
    "statistical discrepancy":   ([(1, "SDE", "SSS")], []),
}
OPTS = dict(method="combo_skill", trend={"window": 60}, exclude=(pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q")), winsor=3.5)

_ANA = {}

def load_ana(start="1959"):
    """The ANA_EXP flow (expenditure-side national accounts), downloaded once per run."""
    if start not in _ANA:
        _, raw = abs_api.fetch_csv(C.FLOW, "all", start=start)
        _ANA[start] = C.load(raw)
    return _ANA[start]

def load_targets(start="1959"):
    return targets_from(load_ana(start))

def gdp_level(df=None):
    """GDP, chain volume measures, seasonally adjusted ($m): ANA_EXP measure VCH, item GPM, sector SSS (the same series the
    component identity cross-check uses). Year-ended growth from these unrounded levels is how the ABS computes its own figure."""
    return C.pick(df if df is not None else load_ana(), "VCH", "GPM", "SSS")

def targets_from(df):
    out = {}
    for label, (recipe, _) in SPEC.items():
        parts = [sign * C.pick(df, "TCH", item, sec) for sign, item, sec in recipe]
        s = parts[0]
        for p in parts[1:]: s = s.add(p, fill_value=np.nan)
        out[label] = s.dropna()
    return out

def _sub(panel, specs, names):
    names = [n for n in names if n in panel]
    return {n: panel[n] for n in names}, {n: specs[n] for n in names}

AGG = "combo_anchored_ex"      # aggregate model whose estimate seeds the components that have no hard data yet (best aggregate on the backtest)

def shares(targets, g, train_q):
    """How each component has moved with GDP: OLS of the component's contribution on GDP growth over the training quarters.
    All components are fitted on the SAME quarters (those where GDP and every component are published), so the slopes add up to
    exactly the slope of their sum on GDP, which is 1 up to the ABS's rounding, and the implied components add back to the
    aggregate estimate they were derived from."""
    df = pd.DataFrame({c: y.reindex(train_q) for c, y in targets.items()})
    df["_g"] = g.reindex(train_q)
    df = df.dropna().astype(float)
    if len(df) < 20:
        return {c: (0.0, 1.0 / len(targets)) for c in targets}           # too little history: split evenly (only possible very early)
    out = {}
    for c in targets:
        b, a = np.polyfit(df["_g"].values, df[c].values, 1)
        out[c] = (float(a), float(b))
    return out

def has_hard_data(specs, names, horizon):
    """Does any of the component's indicators carry data for the target quarter itself at this horizon (calendar, for the backtest)?"""
    off, back = nowcast.horizon_def(horizon)
    return back == 0 and any(nowcast.reference_shift(specs[n], horizon) == 0 for n in names if n in specs)

def has_hard_data_live(panel, specs, names, target, back):
    """Live: does any indicator actually have data for the target quarter today (the ragged edge)?"""
    return back == 0 and any(nowcast._present(panel[n], target, specs[n]["freq"]) for n in names if n in panel)

def _bridged(w):
    return isinstance(w, dict) and w and "baseline" not in w

BASE = lambda o: {"method": "baseline", "trend": o.get("trend"), "exclude": o.get("exclude")}

def component_backtest(y, panel, specs, horizon, start=None, opts=OPTS):
    """One component: its bridge model where its indicators allow, otherwise (no indicators, or too little history yet) its own trend."""
    base = nowcast.backtest(y, {}, {}, horizon, start=start, **BASE(opts))
    if not panel:
        return base
    m = nowcast.backtest(y, panel, specs, horizon, start=start, **opts)
    out = base.copy()
    out.loc[m.index.intersection(out.index), ["model", "n_ind", "weights"]] = m.loc[m.index.intersection(out.index), ["model", "n_ind", "weights"]]
    return out

NEWS_RIDGE, NEWS_MIN, NEWS_MAX = 0.25, 20, 1.5  # ridge penalty (relative to the news variance, so unit-free), minimum past quarters, cap

def news_coef(N, y, lam=NEWS_RIDGE, min_n=NEWS_MIN, cap=NEWS_MAX):
    """Ridge regression (no intercept) of past GDP surprises on past component news, coefficients clipped to [0, cap].
    Returns {} until there are min_n past quarters, in which case the model is the aggregate."""
    ok = y.notna()
    N, y = N[ok], y[ok]
    cols = [c for c in N.columns if (N[c] != 0).sum() >= 8]
    if len(y) < min_n or not cols: return {}
    X = N[cols].values
    XtX = X.T @ X
    b = np.linalg.solve(XtX + lam * np.mean(np.diag(XtX)) * np.eye(len(cols)), X.T @ y.values)
    return {c: float(np.clip(v, 0.0, cap)) for c, v in zip(cols, b)}

def backtest(g, targets, panel, specs, horizon, start=None, opts=OPTS, agg=None, adj=None):
    """Per-component pseudo-real-time backtests summed to GDP. Returns (GDP-level frame in the shape of nowcast.backtest, per-component
    frames). Every component trains only on quarters published at the as-of date (the same rule as the GDP models).
    agg: the aggregate model's estimates for the same horizon (a Series by quarter). Each component starts from its IMPLIED value
    (its usual share of the aggregate, see `shares`); the implied values add back to the aggregate. When a component's hard data for
    the quarter are out, its BRIDGE gives 'news' = bridge - implied, and the GDP estimate moves by b * news, where b is learned from
    how past news actually translated into GDP (see news_coef). The first real backtest showed why: replacing components outright
    made GDP worse (RMSE 0.75 vs 0.42) even though inventories, other private investment and dwellings were individually better,
    because components offset each other (inventories against imports and the statistical discrepancy).
    adj: an adjustment to the aggregate (trend-adjustment factor, pipeline/adjustment.py). It is applied in full while no component's
    hard data are out and FADES as they arrive: base = agg + fade * adj, fade = 1 - sum_k share_k * completeness_k."""
    from . import adjustment as AJ
    comp = {}
    for label, (_, names) in SPEC.items():
        p, s = _sub(panel, specs, names)
        b = component_backtest(targets[label], p, s, horizon, start, opts)
        b["bridge"] = b["model"].astype(float)
        b["source"] = np.where(b["weights"].map(_bridged), "hard data", "own trend")
        comp[label] = b
    idx = sorted(set.intersection(*[set(b.index) for b in comp.values()]) & set(g.dropna().index))
    if agg is not None:
        idx = [q for q in idx if q in agg.index and agg[q] == agg[q]]
        off, back = nowcast.horizon_def(horizon)
        k = nowcast.gdp_age(off, pd.Period("2010Q1", "Q"))
        ex = opts.get("exclude")
        hard = {label: has_hard_data(specs, names, horizon) for label, (_, names) in SPEC.items()}
        for b in comp.values(): b["implied"] = np.nan
        compl = {label: max([AJ.completeness(specs[n], horizon) for n in names if n in specs] or [0.0]) if hard[label] else 0.0
                 for label, (_, names) in SPEC.items()}
        fades_sh = {}
        for t in idx:                                                  # implied values first, so the selection below can score them
            sh = shares(targets, g, [q for q in g.dropna().index if q <= t - k and not nowcast._in(q, ex)])
            fades_sh[t] = sh
            for label in comp:
                a, bb = sh[label]; comp[label].at[t, "implied"] = a + bb * float(agg[t])
        # NEWS: what each component's hard data say beyond its implied value. GDP = aggregate + sum of b_k * news_k, with b estimated
        # (ridge, pseudo-real time, pandemic out) by regressing past GDP surprises (actual - aggregate) on past news. This lets offsets
        # between components (an inventory build met by imports, say) shrink a component's effect on GDP instead of passing it through.
        N = pd.DataFrame({label: np.where([hard[label] and _bridged(w) for w in comp[label]["weights"].reindex(idx)],
                                          comp[label]["bridge"].reindex(idx) - comp[label]["implied"].reindex(idx), 0.0)
                          for label in comp if hard[label]}, index=idx).fillna(0.0)
        A = adj.reindex(idx).fillna(0.0) if adj is not None else pd.Series(0.0, index=idx)
        # pass-through is learned against the FULLY adjusted aggregate, so it measures what hard data add beyond the adjustment
        surprise = g.reindex(idx) - agg.reindex(idx).astype(float) - A
        model = pd.Series(agg.reindex(idx).astype(float).values, index=idx, dtype=float)
        coef_path, fade_path = {}, {}
        for t in idx:
            past = [q for q in idx if q <= t - k and not nowcast._in(q, ex)]
            b = news_coef(N.loc[past], surprise.loc[past]) if N.shape[1] else {}
            coef_path[t] = b
            eff = {c: b.get(c, 0.0) * float(N.at[t, c]) for c in N.columns}
            # The adjustment yields to a component's hard data only as far as that component's data have historically informed GDP
            # (its pass-through, capped at 1): data that carry little GDP information do not switch the survey signal off.
            f = AJ.fade(fades_sh[t], {c: compl[c] * min(1.0, b.get(c, 0.0)) for c in compl}) if adj is not None else 0.0
            fade_path[t] = f
            model[t] = float(agg[t]) + f * float(A[t]) + sum(eff.values())
            for label in comp:
                comp[label].at[t, "effect"] = eff.get(label, 0.0)
                comp[label].at[t, "source"] = "hard data" if label in N.columns and N.at[t, label] != 0 else "implied by aggregate"
                comp[label].at[t, "model"] = comp[label].at[t, "implied"] + (N.at[t, label] if label in N.columns else 0.0)
        gdp = pd.DataFrame({"actual": g.loc[idx].values, "model": model.values, "bench": np.nan, "bench_roll": np.nan,
                            "n_ind": len(comp), "weights": [coef_path[t] for t in idx]}, index=pd.PeriodIndex(idx, freq="Q"))
        gdp.index.name = "q"
        return gdp, comp
    model = sum(comp[c].loc[idx, "model"].astype(float) for c in comp)
    gdp = pd.DataFrame({"actual": g.loc[idx].values, "model": model.values, "bench": np.nan, "bench_roll": np.nan,
                        "n_ind": len(comp), "weights": [{c: 1.0 for c in comp}] * len(idx)}, index=pd.PeriodIndex(idx, freq="Q"))
    gdp.index.name = "q"
    return gdp, comp

def latest_coef(gdp):
    """The pass-through coefficients the live model should use: the most recent ones from the backtest."""
    w = [x for x in gdp["weights"] if isinstance(x, dict)]
    return dict(w[-1]) if w else {}

def diagnostics(g, targets, comp, gdp, exclude=OPTS["exclude"]):
    """Per-component accuracy, pandemic excluded: the bridge, the implied value and what was used. Also checks that the implied
    values add back to the aggregate (they should, up to the ABS's rounding)."""
    q = [t for t in gdp.index if not nowcast._in(t, exclude)]
    rows = []
    r = lambda e: float(np.sqrt(np.nanmean(np.square(e)))) if len(e) else float("nan")
    for c, b in comp.items():
        y = targets[c].reindex(q); bb = b.reindex(q)
        rows.append(dict(component=c, n=len(q), sd=float(y.std()), rmse_bridge=r(y - bb["bridge"]), rmse_implied=r(y - bb.get("implied", np.nan)),
                         rmse_used=r(y - bb["model"]), share_hard=float((bb["source"] == "hard data").mean())))
    imp = sum(comp[c]["implied"].reindex(q) for c in comp) if all("implied" in b for b in comp.values()) else None
    return rows, imp

def live(g, targets, panel, specs, target, today, back=0, opts=OPTS, agg=None, coef=None, adj=None):
    """Live estimate for one target quarter on today's ragged edge.
    Returns (GDP point, {component: effect on GDP vs the aggregate, in points}, {component: source}, {component: detail}).
    detail = {"implied": contribution implied by the aggregate, "hard": what the component's own hard data say (None if not out)}.
    Without an aggregate (agg None) falls back to the plain sum of component bridges / own trends."""
    sh = shares(targets, g, [q for q in g.dropna().index if not nowcast._in(q, opts.get("exclude"))]) if agg is not None else None
    from . import adjustment as AJ
    eff, src, parts, det, compl = {}, {}, {}, {}, {}
    for label, (_, names) in SPEC.items():
        y = targets[label]
        p, s = _sub(panel, specs, names)
        r = nowcast.live_nowcast(y, p, s, target, today, back=back, **opts) if p else None
        hard = r is not None and _bridged(r["weights"]) and has_hard_data_live(p, s, names, target, back)
        if agg is not None:
            a, b = sh[label]; implied = a + b * float(agg)
            news = (float(r["point"]) - implied) if hard else 0.0
            eff[label] = (coef or {}).get(label, 0.0) * news
            det[label] = {"implied": implied, "hard": float(r["point"]) if hard else None}
            compl[label] = max([AJ.completeness_live(p[n], s[n], target, back) for n in p] or [0.0]) if hard else 0.0
            src[label] = "hard data" if hard else "implied by aggregate"
            continue
        if r is None or not _bridged(r["weights"]):
            r = nowcast.live_nowcast(y, {}, {}, target, today, back=back, **BASE(opts))
        if r is None: return None, {}, {}, {}
        parts[label], src[label] = float(r["point"]), "hard data" if hard else "own trend"
    if agg is not None:
        f = AJ.fade(sh, {c: v * min(1.0, (coef or {}).get(c, 0.0)) for c, v in compl.items()}) if adj is not None else 0.0
        if adj is not None:
            det["_adjustment"] = {"adj": float(adj), "fade": f, "applied": f * float(adj)}
        return float(agg) + f * float(adj or 0.0) + float(sum(eff.values())), eff, src, det
    return float(sum(parts.values())), parts, src, det
