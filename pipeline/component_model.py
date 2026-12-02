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
    "household consumption":     ([(1, "FCE", "PHS")], ["household_spending", "hours_worked", "unemployment_rate_change", "westpac_consumer_sentiment_h3"]),
    "dwelling investment":       ([(1, "GFC_DWL", "PSS")], ["dwelling_commencements", "building_commenced", "housing_lending", "construction_work_done"]),
    "other private investment":  ([(1, "GFC", "PSS"), (-1, "GFC_DWL", "PSS")], ["capex_actual", "construction_work_done", "nab_business_conditions_h3", "credit_growth"]),
    "public investment":         ([(1, "GFC", "GSS")], []),
    "government consumption":    ([(1, "FCE", "GGS")], []),
    "change in inventories":     ([(1, "IST", "SSS")], ["inventories"]),
    "exports":                   ([(1, "XGS", "SSS")], ["goods_exports", "commodity_prices_aud"]),
    "imports":                   ([(1, "MGS", "SSS")], ["goods_imports", "household_spending", "capex_actual"]),
    "statistical discrepancy":   ([(1, "SDE", "SSS")], []),
}
OPTS = dict(method="combo_skill", trend={"window": 60}, exclude=(pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q")), winsor=3.5)

def load_targets(start="1959"):
    _, raw = abs_api.fetch_csv(C.FLOW, "all", start=start)
    return targets_from(C.load(raw))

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

SELECT_WINDOW, SELECT_MIN = 20, 8      # a component's bridge replaces its implied value only if it was more accurate over the last 20 scored quarters

def backtest(g, targets, panel, specs, horizon, start=None, opts=OPTS, agg=None):
    """Per-component pseudo-real-time backtests summed to GDP. Returns (GDP-level frame in the shape of nowcast.backtest, per-component
    frames). Every component trains only on quarters published at the as-of date (the same rule as the GDP models).
    agg: the aggregate model's estimates for the same horizon (a Series by quarter). With it, each component has two candidate
    estimates: its IMPLIED value (its usual share of the aggregate estimate, see `shares`) and its BRIDGE (its own hard indicators).
    The bridge replaces the implied value for a quarter only when (a) the component's hard data for that quarter are out at this
    horizon and (b) the bridge was more accurate than the implied value over the previous SELECT_WINDOW published quarters.
    So hard data take over component by component, and only where they have earned it."""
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
        for t in idx:                                                  # implied values first, so the selection below can score them
            sh = shares(targets, g, [q for q in g.dropna().index if q <= t - k and not nowcast._in(q, ex)])
            for label in comp:
                a, bb = sh[label]; comp[label].at[t, "implied"] = a + bb * float(agg[t])
        for label, b in comp.items():
            y = targets[label]
            e_br = (y.reindex(b.index) - b["bridge"]) ** 2; e_im = (y.reindex(b.index) - b["implied"]) ** 2
            for t in idx:
                use = False
                if hard[label] and _bridged(b.at[t, "weights"]):
                    past = [q for q in idx if q <= t - k and not nowcast._in(q, ex)][-SELECT_WINDOW:]
                    eb, ei = e_br.reindex(past).dropna(), e_im.reindex(past).dropna()
                    common = eb.index.intersection(ei.index)
                    use = len(common) >= SELECT_MIN and eb[common].mean() < ei[common].mean()
                b.at[t, "model"] = b.at[t, "bridge"] if use else b.at[t, "implied"]
                b.at[t, "source"] = "hard data" if use else "implied by aggregate"
    model = sum(comp[c].loc[idx, "model"].astype(float) for c in comp)
    gdp = pd.DataFrame({"actual": g.loc[idx].values, "model": model.values, "bench": np.nan, "bench_roll": np.nan,
                        "n_ind": len(comp), "weights": [{c: 1.0 for c in comp}] * len(idx)}, index=pd.PeriodIndex(idx, freq="Q"))
    gdp.index.name = "q"
    return gdp, comp

def choices(comp, idx_last=None):
    """The latest decision per component (what the live model should use when the component's hard data are out)."""
    return {c: str(b["source"].dropna().iloc[-1]) if len(b["source"].dropna()) else "implied by aggregate" for c, b in comp.items()}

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

def live(g, targets, panel, specs, target, today, back=0, opts=OPTS, agg=None, choice=None):
    """Live component estimates for one target quarter on today's ragged edge. Returns (GDP point, {component: point}, {component: source}).
    agg: today's aggregate estimate for the target; components without hard data for the quarter take their implied value from it."""
    parts, src = {}, {}
    sh = shares(targets, g, [q for q in g.dropna().index if not nowcast._in(q, opts.get("exclude"))]) if agg is not None else None
    for label, (_, names) in SPEC.items():
        y = targets[label]
        p, s = _sub(panel, specs, names)
        r = nowcast.live_nowcast(y, p, s, target, today, back=back, **opts) if p else None
        allowed = choice is None or choice.get(label) == "hard data"         # the backtest decides whether this component's bridge has earned it
        if r is not None and allowed and _bridged(r["weights"]) and (agg is None or has_hard_data_live(p, s, names, target, back)):
            parts[label], src[label] = float(r["point"]), "hard data"; continue
        if agg is not None:
            a, b = sh[label]; parts[label], src[label] = a + b * float(agg), "implied by aggregate"; continue
        r = nowcast.live_nowcast(y, {}, {}, target, today, back=back, **BASE(opts))
        if r is None:
            return None, {}, {}
        parts[label], src[label] = float(r["point"]), "own trend"
    return float(sum(parts.values())), parts, src
