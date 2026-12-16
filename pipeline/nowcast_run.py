"""First real backtest and live estimates for the GDP nowcast. Writes a report and a JSON for review.
Nothing here is shown on the public dashboard until the results have been reviewed."""
import json, pathlib
import numpy as np, pandas as pd, yaml
from . import abs_api, inputs, nowcast

START = pd.Period("2000Q1", "Q")                   # first scored quarter
COVID = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))
HORIZONS = ("prev", "now", "next")
LABEL = {"prev": "previous quarter (as-of 62 days after quarter end, the day before the GDP release)", "now": "current quarter (about 75 days in)", "next": "next quarter (about 75 days into the quarter before)"}

def load_gdp(cfg_series):
    spec = cfg_series["abs"]["gdp_qoq"]
    _, raw = abs_api.fetch_csv(spec["dataflow_id"], "all", start="1959")
    s, ident = abs_api.select_series(raw, spec["match"], spec.get("exclude", []), "Q")
    return s, ident

def score_windows(bt, h=1):
    out = {"all scored quarters": bt}
    out["excluding 2020Q1-2021Q4 (pandemic)"] = bt[(bt.index < COVID[0]) | (bt.index > COVID[1])]
    out["2012Q3 onward (household-spending era)"] = bt[bt.index >= pd.Period("2012Q3", "Q")]
    return {k: nowcast.score(v, h) for k, v in out.items()}

def interval(bt, horizon_point, n=40, lo=0.1, hi=0.9):
    e = (bt["actual"] - bt["model"]).tail(n)
    e = e[(e.index < COVID[0]) | (e.index > COVID[1])] if len(e) > 20 else e
    return float(horizon_point + e.quantile(lo)), float(horizon_point + e.quantile(hi)), int(len(e))

NAB = "nab_business_conditions_h3"
TREND = {"window": 60}            # OLS linear trend over the latest 60 usable (non-pandemic) quarters, extrapolated to the target quarter
WINSOR = 3.5                      # indicators clipped to +/- 3.5 training-window standard deviations
# Each variant is a set of options for nowcast.backtest. `exclude` keeps the pandemic quarters out of every estimation step (they are still scored,
# and also reported ex-pandemic). The ladder is built so each row changes ONE thing: LEGACY (pandemic in training, 12-quarter mean anchor) ->
# the same with the pandemic excluded -> an OLS trend baseline instead of the mean anchor -> different ways of blending the indicators.
# BENCHMARKS are not models of the indicators: a baseline alone, and the best-known single input (NAB business conditions, RBA H3) on the same footing.
VARIANTS = {
    "legacy_combo_anchored": dict(anchor=12, method="combo"),
    "combo_anchored_ex": dict(anchor=12, method="combo", exclude=COVID),
    "combo_trend": dict(method="combo_skill", trend=TREND, exclude=COVID, winsor=WINSOR),
    "factor_trend": dict(method="factor", trend=TREND, exclude=COVID, winsor=WINSOR),
    "pls_trend": dict(method="pls", trend=TREND, exclude=COVID, winsor=WINSOR),
    "ridge_cv_trend": dict(method="ridge_cv", trend=TREND, exclude=COVID, winsor=WINSOR),
    "trend_only": dict(method="baseline", trend=TREND, exclude=COVID),
    "anchor_only": dict(method="baseline", anchor=12, exclude=COVID),
    "nab_only": dict(method="combo", trend=TREND, exclude=COVID, winsor=WINSOR, only=(NAB,)),
    # Component model: a bridge per expenditure component (pipeline/component_model.py), summed. Needs the ANA_EXP targets.
    "components": dict(components=True),
    # Trend-adjustment factor (pipeline/adjustment.py): trend + a capped, shrunk adjustment from a pre-declared diffusion index of
    # surveys and labour data; and the same adjustment inside the component model, fading as each component's hard data arrive.
    "trend_adj": dict(adjust=True),
    "components_adj": dict(components=True, adjust=True),
}
BENCHMARKS = ("trend_only", "anchor_only", "nab_only")
LOO_VARIANTS = ("combo_trend", "pls_trend")
AGE = {"prev": 1, "now": 1, "next": 2}      # quarters back from the target of the latest published GDP at each horizon
PROFILE_OFFSETS = (-105, -75, -45, -15, 0, 15, 30, 45, 55, 59, 62)
PROFILE_VARIANTS = ("combo_trend", "pls_trend")

def yoy_scores(g, bt, bt_now, h):
    y = nowcast.yoy_table(g, bt, bt_now, AGE[h])
    out = {}
    for name, d in {"all": y, "ex-pandemic": y[(y.index < COVID[0]) | (y.index > COVID[1] + 3)]}.items():
        if len(d) >= 8:
            e, eb = d["actual"] - d["model"], d["actual"] - d["bench"]
            out[name] = dict(n=len(d), rmse=float(np.sqrt((e ** 2).mean())), rmse_persist=float(np.sqrt((eb ** 2).mean())),
                             r2=1 - float((e ** 2).sum() / ((d["actual"] - d["actual"].mean()) ** 2).sum()),
                             bias=float((d["model"] - d["actual"]).mean()))
    return out

def live_targets(last, today):
    """Which quarters the live estimates are for, by the CALENDAR, not just by what GDP has been published.
    previous quarter = the quarter that has ended but whose GDP is not yet published (absent once the ABS has published it);
    current quarter  = the quarter containing today;  next quarter = the one after.
    The as-of distance is always today's actual distance from each target (see nowcast.live_nowcast)."""
    cur = pd.Period(pd.Timestamp(today), "Q")
    out = {}
    if last < cur - 1:
        out["prev"] = (last + 1, 0)              # normally cur - 1; if GDP is late, the oldest unpublished quarter
    out["now"] = (cur, 0)
    out["next"] = (cur + 1, 1)
    return out

def add_yoy(g, L, level=None):
    """Year-on-year growth for each live target. With the ABS chain-volume GDP level: level(last published) / level(target - 4
    quarters), carried forward by the estimates for the quarters not yet published (exact for the published part). Without it:
    compounding the published one-decimal q/q and the estimates (small rounding error)."""
    est = {pd.Period(x["target"], "Q"): x["point"] for x in L.values()}
    lv = level.dropna() if level is not None else None
    for x in L.values():
        t = pd.Period(x["target"], "Q")
        if lv is not None and len(lv) and (t - 4) in lv.index and lv.index[-1] < t:
            path = [lv.index[-1] + k for k in range(1, (t - lv.index[-1]).n + 1)]
            gq = [float(g[p]) if p in g.index else est.get(p, np.nan) for p in path]
            if all(v == v for v in gq):
                x["yoy"] = round((float(lv.iloc[-1]) / float(lv[t - 4]) * np.prod([1 + v / 100 for v in gq]) - 1) * 100, 2)
                x["yoy_basis"] = "levels"
                continue
        q = []
        for k in range(3, -1, -1):
            p = t - k
            q.append(float(g[p]) if p in g.index else est.get(p, np.nan))
        x["yoy"] = round(nowcast.compound(q), 2) if all(v == v for v in q) else None

def backtest_blob(res, g):
    """Per-quarter backtest results for every variant and horizon, plus each model's ex-pandemic score against trend_only on the SAME
    quarters. Read by the daily build (pipeline.gdp_live) for intervals, the headline choice and the dashboard chart."""
    out = {"today": res["today"], "inputs": res["inputs"], "gdp": [[str(q), round(float(v), 3)] for q, v in g.items()], "variants": {}, "scores": {}}
    for v, hs in res["horizons"].items():
        out["variants"][v], out["scores"][v] = {}, {}
        for h, (info, bt) in hs.items():
            out["variants"][v][h] = [[str(q), round(float(r.actual), 3), round(float(r.model), 3)] for q, r in bt.iterrows()]
            tr = res["horizons"].get("trend_only", {}).get(h)
            if tr is None or not len(bt): continue
            a, b = _ex(bt), _ex(tr[1])
            common = a.index.intersection(b.index)
            if len(common) < 8: continue
            e1, e0 = (a.loc[common, "actual"] - a.loc[common, "model"]), (b.loc[common, "actual"] - b.loc[common, "model"])
            _, p = nowcast.dm_test(e0.values, e1.values, h=nowcast.DM_H[h])
            r1, r0 = float(np.sqrt((e1 ** 2).mean())), float(np.sqrt((e0 ** 2).mean()))
            x, y = a.loc[common, "model"], a.loc[common, "actual"]
            out["scores"][v][h] = dict(n=int(len(common)), rmse=r1, rmse_trend=r0, ratio=r1 / r0 if r0 else None, dm_p=None if p != p else float(p),
                                       corr=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else None)
    out["profile"] = {v: [[int(o), float(r["rmse"])] for o, r in df.iterrows()] for v, df in res.get("profile", {}).items() if len(df)}
    out["components"] = res.get("components", {})
    out["components_adj"] = res.get("components_adj", {})
    out["adjust"] = {h: {k: v for k, v in d.items() if k != "series"} for h, d in res.get("adjust", {}).items()}
    return out

def _model_panel(panel, specs):
    """Inputs for the bridge, factor and component models: everything except series declared for the diffusion index only."""
    return {k: v for k, v in panel.items() if not specs.get(k, {}).get("diffusion_only")}

def _adjust_backtest(g, panel, specs, h, start, res):
    from . import adjustment as AJ
    cfg = AJ.load_cfg()
    tr = res["horizons"]["trend_only"][h][1]
    X = nowcast.quarter_features({k: v for k, v in panel.items() if k in cfg["indicators"]}, specs, h)
    adjbt, G = AJ.backtest(tr, X, h, cfg, COVID)
    sens = {str(c): AJ.summary(AJ.backtest(tr, X, h, cfg, COVID, cap=c)[0], COVID, nowcast.DM_H[h]) for c in cfg.get("cap_sensitivity", [])}
    last = adjbt.dropna(subset=["D"]).tail(1)
    res.setdefault("adjust", {})[h] = {"summary": AJ.summary(adjbt, COVID, nowcast.DM_H[h]), "sensitivity": sens, "series": adjbt,
                                       "indicators": sorted(X.columns), "groups": sorted(G.columns),
                                       "latest": None if last.empty else {"q": str(last.index[0]), "D": float(last["D"].iloc[0]),
                                                                          "beta": None if last["beta"].iloc[0] != last["beta"].iloc[0] else float(last["beta"].iloc[0]),
                                                                          "adj": float(last["adj"].iloc[0])}}
    bt = tr.copy()
    bt["model"] = adjbt["model"].reindex(bt.index)
    bt["weights"] = [{"adjustment": float(a)} for a in adjbt["adj"].reindex(bt.index).fillna(0.0)]
    return bt

def _backtest(g, panel, specs, h, start, opt, targets, res):
    if opt.get("adjust") and not opt.get("components"):
        return _adjust_backtest(g, panel, specs, h, start, res)
    panel_m = _model_panel(panel, specs)
    if not opt.get("components"):
        return nowcast.backtest(g, panel_m, specs, h, start=start, **opt)
    from . import component_model
    if opt.get("adjust"):
        agg = res["horizons"].get("trend_only", {}).get(h)
        adj = res.get("adjust", {}).get(h, {}).get("series")
        bt, comp = component_model.backtest(g, targets, panel_m, specs, h, start=start, agg=None if agg is None else agg[1]["model"],
                                            adj=None if adj is None else adj["adj"])
    else:
        agg = res["horizons"].get(component_model.AGG, {}).get(h)
        bt, comp = component_model.backtest(g, targets, panel_m, specs, h, start=start, agg=None if agg is None else agg[1]["model"])
    rows, imp = component_model.diagnostics(g, targets, comp, bt)
    gap = None
    if imp is not None and agg is not None:
        d = (imp - agg[1]["model"].reindex(imp.index)).abs().dropna(); gap = float(d.max()) if len(d) else None
    res.setdefault("components_adj" if opt.get("adjust") else "components", {})[h] = {"coef": component_model.latest_coef(bt), "diagnostics": rows, "implied_minus_aggregate_max": gap}
    ref = res["horizons"].get("trend_only", {}).get(h)                 # GDP-level benchmarks, the same for every model
    if ref is not None:
        bt["bench"] = ref[1]["bench"].reindex(bt.index); bt["bench_roll"] = ref[1]["bench_roll"].reindex(bt.index)
    return bt.dropna(subset=["bench"])

def _live_adjustment(g, panel, specs, t, back, err_hist):
    """Today's trend-adjustment for target t from the live ragged-edge diffusion index; err_hist = past trend errors at this horizon."""
    from . import adjustment as AJ
    cfg = AJ.load_cfg()
    dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}
    if not dp or err_hist is None:
        return None
    X = nowcast.quarter_features_live(dp, {k: specs[k] for k in dp}, t, back)
    return AJ.live(g, 0.0, X, err_hist, t, cfg, COVID)

def _live(g, panel, specs, t, today, back, opt, targets, coef=None, err_hist=None):
    panel_m = _model_panel(panel, specs)
    off = (pd.Timestamp(today) - nowcast._end(t)).days
    if opt.get("adjust"):
        tr = nowcast.live_nowcast(g, panel_m, specs, t, today, back=back, **VARIANTS["trend_only"])
        if tr is None: return None
        A = _live_adjustment(g, panel, specs, t, back, err_hist) or {"adj": 0.0, "D": None, "beta": None, "groups": {}}
        if not opt.get("components"):
            return {"point": tr["point"] + A["adj"], "weights": {"trend": tr["point"]}, "adjustment": A, "off": off, "back": back, "anchor": None}
        from . import component_model
        pt, parts, src, det = component_model.live(g, targets, panel_m, specs, t, today, back=back, agg=tr["point"], coef=coef, adj=A["adj"])
        if pt is None: return None
        A = {**A, **det.pop("_adjustment", {})}
        return {"point": pt, "weights": parts, "sources": src, "detail": det, "adjustment": A, "off": off, "back": back, "anchor": None}
    if not opt.get("components"):
        return nowcast.live_nowcast(g, panel_m, specs, t, today, back=back, **opt)
    from . import component_model
    a = nowcast.live_nowcast(g, panel_m, specs, t, today, back=back, **VARIANTS[component_model.AGG])
    pt, parts, src, det = component_model.live(g, targets, panel_m, specs, t, today, back=back, agg=None if a is None else a["point"], coef=coef)
    return None if pt is None else {"point": pt, "weights": parts, "sources": src, "detail": det, "off": off, "back": back, "anchor": None}

def run_models(g, panel, specs, today, start=START, loo=("household_spending", "surveys"), profile_offsets=PROFILE_OFFSETS, variants=None, targets=None):
    res = {"today": str(pd.Timestamp(today).date()), "inputs": sorted(panel), "horizons": {}, "live": {}, "profile": {}}
    variants = {v: o for v, o in (variants or VARIANTS).items() if (not o.get("only") or any(c in panel for c in o["only"])) and (not o.get("components") or targets)}
    variants = {v: o for v, o in variants.items() if not o.get("adjust") or "trend_only" in variants}
    # order: plain models, then the adjustment (needs trend_only), then components, then components with the adjustment
    variants = dict(sorted(variants.items(), key=lambda kv: (bool(kv[1].get("components")), bool(kv[1].get("adjust")))))
    for vname, opt in variants.items():
        res["horizons"][vname] = {}
        for h in HORIZONS:
            bt = _backtest(g, panel, specs, h, start, opt, targets, res)
            info = {"scores": score_windows(bt, nowcast.DM_H[h]), "n": len(bt),
                    "mean_weights": pd.DataFrame(list(bt["weights"])).fillna(0).mean().sort_values(ascending=False).round(3).to_dict() if len(bt) else {},
                    "recent": [(str(q), round(r.actual, 2), round(r.model, 2), round(r.bench_roll, 2) if r.bench_roll == r.bench_roll else float("nan")) for q, r in bt.tail(8).iterrows()],
                    "without": {}}
            if vname in LOO_VARIANTS and not opt.get("components"):
                pm = _model_panel(panel, specs)
                for name in loo:             # a name is one input or a whole group (every input whose spec has that group)
                    drop = {k for k in pm if k == name or specs[k].get("group") == name}
                    if drop and len(pm) > len(drop):
                        p2 = {k: v for k, v in pm.items() if k not in drop}
                        info["without"][name] = score_windows(nowcast.backtest(g, p2, specs, h, start=start, **opt), nowcast.DM_H[h])
            res["horizons"][vname][h] = (info, bt)
        for h in HORIZONS:
            info, bt = res["horizons"][vname][h]
            info["yoy"] = yoy_scores(g, bt, res["horizons"][vname]["now"][1], h)
    tq = live_targets(g.index[-1], today)
    for vname, opt in variants.items():
        res["live"][vname] = {}
        for h, (t, back) in tq.items():
            trb = res["horizons"].get("trend_only", {}).get(h)
            err = None if trb is None else (trb[1]["actual"] - trb[1]["model"])
            r = _live(g, panel, specs, t, today, back, opt, targets,
                      res.get("components_adj" if opt.get("adjust") else "components", {}).get(h, {}).get("coef"), err)
            if r:
                lo, hi, n = interval(res["horizons"][vname][h][1], r["point"])
                res["live"][vname][h] = {"target": str(t), "point": round(r["point"], 3), "lo80": round(lo, 3), "hi80": round(hi, 3), "n_errors": n,
                                         "off_days": r["off"], "anchor": None if r["anchor"] is None else round(r["anchor"], 3),
                                         "weights": {k: round(float(v), 3) for k, v in sorted(r["weights"].items(), key=lambda kv: -kv[1])}}
                if r.get("adjustment"):
                    res["live"][vname][h]["adjustment"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["adjustment"].items()}
        add_yoy(g, res["live"][vname])
    for vname in PROFILE_VARIANTS:
        if profile_offsets and vname in variants:
            opt = dict(variants[vname]); fit_ex = opt.pop("exclude", None); anc = opt.pop("anchor", None); meth = opt.pop("method")
            res["profile"][vname] = nowcast.profile(g, _model_panel(panel, specs), specs, profile_offsets, start=start, anchor=anc, method=meth, exclude=COVID, fit_exclude=fit_ex, **opt)
    return res

def _ex(bt):
    return bt[(bt.index < COVID[0]) | (bt.index > COVID[1])]

def ladder(res):
    """One table per horizon: every variant against the two benchmarks on the SAME quarters, pandemic excluded from the score."""
    L = ["===== BENCHMARK LADDER (pandemic quarters excluded from the score; ratio = this row's RMSE / the reference's RMSE on the same quarters, below 1 is better; "
         "DM p tests that difference, two-sided, small-sample corrected, allowing for overlapping errors at the next-quarter horizon)"]
    flags = []
    for h in HORIZONS:
        L.append(f"  {h.upper()}: {LABEL[h]}")
        bts = {v: _ex(res["horizons"][v][h][1]) for v in res["horizons"]}
        refs = [r for r in ("trend_only", "nab_only") if r in bts]
        for v, bt in bts.items():
            if not len(bt): continue
            e = bt["actual"] - bt["model"]; late = bt[bt.index >= pd.Period("2012Q3", "Q")]
            corr = float(np.corrcoef(bt["actual"], bt["model"])[0, 1]) if bt["model"].std() > 0 else float("nan")
            t = f"    {v:23s} n {len(bt):3d}  RMSE {np.sqrt((e ** 2).mean()):.3f}  corr {corr:5.2f}  RMSE 2012Q3+ {np.sqrt(((late['actual'] - late['model']) ** 2).mean()):.3f}"
            for r in refs:
                if r == v: continue
                idx = bt.index.intersection(bts[r].index)
                if len(idx) < 8: continue
                ev, er = (bt["actual"] - bt["model"]).loc[idx], (bts[r]["actual"] - bts[r]["model"]).loc[idx]
                ratio = float(np.sqrt((ev ** 2).mean()) / np.sqrt((er ** 2).mean())); _, p = nowcast.dm_test(er, ev, h=nowcast.DM_H[h])
                t += f"  | vs {r} {ratio:.2f} (p {p:.2f})"
                if r == "nab_only" and v not in BENCHMARKS and ratio > 1.02: flags.append(f"{h}/{v}: {ratio:.2f} times the NAB-only error")
            L.append(t)
    L.append("  " + ("MODELS THAT ARE WORSE THAN THE NAB-ONLY MODEL (more than 2% higher RMSE): " + "; ".join(flags) if flags else "No model is more than 2% worse than the NAB-only model at any horizon."))
    return L

def _line(w, sc):
    t = (f"  {w}: n {sc['n']}, RMSE {sc['rmse']:.2f}; vs long-run mean {sc['rmse_bench']:.2f} (ratio {sc['rel_rmse']:.2f}, DM p {sc['dm_p']:.3f})")
    if "rmse_roll" in sc:
        t += f"; vs 12-quarter rolling mean {sc['rmse_roll']:.2f} (ratio {sc['rel_rmse_roll']:.2f}, DM p {sc['dm_p_roll']:.3f})"
    return t + f"; corr {sc['corr']:.2f}, bias {sc['bias']:+.2f}"

def adjustment_text(res):
    A = res.get("adjust")
    if not A: return []
    f = lambda x, n=3: "n/a" if x is None or x != x else f"{x:.{n}f}"
    L = ["", "===== TREND-ADJUSTMENT FACTOR (pipeline/adjustment.py; pandemic quarters excluded from scoring and estimation)",
         "  forecast = trend + clip(beta x D, +/-cap). D = equal-weight diffusion index (signed real-time z-scores, averaged within then across groups);",
         "  beta = one shrunk, non-negative slope of past trend errors on past D. Components variant: the adjustment fades as hard data arrive.",
         "  ratio < 1 = better than trend on the same quarters; p = Diebold-Mariano; hit rate = share of adjusted quarters where the adjustment had",
         "  the same sign as GDP's actual deviation from trend."]
    for h, d in A.items():
        sm = d["summary"]; lt = d.get("latest") or {}
        L.append(f"  {h.upper()}: n {sm['n']}  RMSE trend {f(sm['rmse_trend'])}  trend+adjustment {f(sm['rmse_adjusted'])}  ratio {f(sm['ratio'])}  p {f(sm['dm_p'], 2)}  "
                 f"direction hit rate {f(sm['direction_hit_rate'], 2)} ({sm['n_adjusted']} adjusted quarters)  corr(D, trend error) {f(sm['corr_D_with_trend_error'], 2)}  mean |adj| {f(sm['mean_abs_adj'])}")
        L.append("     cap sensitivity: " + "; ".join(f"cap {c}: ratio {f(v['ratio'])} (p {f(v['dm_p'], 2)})" for c, v in d["sensitivity"].items()))
        L.append(f"     latest scored quarter {lt.get('q')}: D {f(lt.get('D'), 2)}, beta {f(lt.get('beta'))}, adjustment {f(lt.get('adj'))}; indicators: {', '.join(d['indicators'])}")
    return L

def component_text(res):
    C = res.get("components")
    if not C: return []
    L = ["", "===== COMPONENT MODEL DETAIL (pandemic quarters excluded): accuracy of each component's own estimate against its ABS contribution",
         "  bridge = the component's own hard-data bridge (or its own trend when the bridge shows no skill); implied = its usual share of the aggregate",
         "  estimate; used = implied plus the hard-data news when the data were out. GDP moves by pass-through x news, with pass-through learned from",
         "  how past news translated into GDP (components offset each other, so a component can be right on its own yet matter little for GDP)."]
    for h, d in C.items():
        L.append(f"  {h.upper()}  (implied components minus aggregate, largest gap: {d['implied_minus_aggregate_max'] if d['implied_minus_aggregate_max'] is None else round(d['implied_minus_aggregate_max'], 3)})")
        for r in d["diagnostics"]:
            L.append(f"    {r['component']:26s} n {r['n']:3d}  sd {r['sd']:.2f}  RMSE bridge {r['rmse_bridge']:.2f}  implied {r['rmse_implied']:.2f}  used {r['rmse_used']:.2f}  hard-data share {r['share_hard']:.0%}  pass-through to GDP now: {d['coef'].get(r['component'], 0.0):.2f}")
    return L

def text(res, gdp_ident):
    L = ["GDP NOWCAST: BACKTEST AND LIVE ESTIMATES, ITERATION 4 (for review; not shown on the public dashboard)", f"run date {res['today']}",
         f"target: {gdp_ident}", f"inputs used ({len(res['inputs'])}): {', '.join(res['inputs'])}",
         "Methods: COMBO = one-variable bridge regressions combined by inverse error; FACTOR = first principal component of each indicator group (activity, labour, investment, financial, surveys) regressed on growth; "
         "COMPONENTS = a separate skill-weighted bridge for each expenditure component (household consumption, dwellings, other private investment, inventories, exports, imports; government, public investment and the statistical discrepancy on their own trends), summed to GDP; "
         "PLS = ONE supervised diffusion index whose weights are each indicator's covariance with growth (built to track GDP); RIDGE_CV = all indicators in one regression with the penalty chosen by leave-one-out cross-validation inside the training window. "
         "Baselines: ANCHORED = growth relative to the mean of the last 12 published quarters; TREND = growth relative to an OLS linear trend fitted to the latest 60 usable quarters (the general downward drift in GDP growth). "
         "EX = pandemic quarters (2020Q1-2021Q4) left out of EVERY estimation step (coefficients, weights, factors, baseline); they are still scored. LEGACY = the earlier specification, pandemic in the training data. "
         "Indicators are clipped to +/- 3.5 training standard deviations in the trend models. Training uses only quarters ABS had published at the as-of date (a quarter-t-1 print is not used for a 'next' forecast). "
         "Expanding window, pseudo-real-time with publication lags (lags unverified), final-vintage data. DM p tests the model against each benchmark (ratio below 1 = smaller error). "
         "Year-on-year figures compound the three earlier published quarters with the nowcast.", ""]
    L += ladder(res) + [""]
    for vname in res["horizons"]:
        for h in HORIZONS:
            info, _ = res["horizons"][vname][h]
            L += [f"===== {h.upper()} / {vname.upper()}: {LABEL[h]}  ({info['n']} scored quarters)"]
            for w, sc in info["scores"].items():
                if sc: L.append(_line(w, sc))
            for w, y in info.get("yoy", {}).items():
                L.append(f"  YEAR-ON-YEAR, {w}: n {y['n']}, RMSE {y['rmse']:.2f} vs carrying the last published YoY forward {y['rmse_persist']:.2f}; R2 {y['r2']:.2f}; bias {y['bias']:+.2f}")
            for name, ws in info["without"].items():
                for w, sc in ws.items():
                    if sc and (w.startswith("exclu") or w.startswith("2012Q3")):
                        L.append(f"  WITHOUT {name}, {'excluding pandemic' if w.startswith('exclu') else '2012Q3 onward'}: RMSE {sc['rmse']:.2f} (ratio vs long-run mean {sc['rel_rmse']:.2f})" + (f", vs rolling mean {sc['rel_rmse_roll']:.2f}" if "rel_rmse_roll" in sc else ""))
            if info["mean_weights"]:
                L.append("  average weight: " + ", ".join(f"{k} {v}" for k, v in info["mean_weights"].items()))
            L.append("")
    L += adjustment_text(res)
    L += component_text(res)
    L.append("")
    L.append("===== ACCURACY BY DATE: error against days relative to the end of the target quarter (pandemic quarters excluded)")
    for vname, d in res["profile"].items():
        L.append(f"  {vname}  (negative = before the quarter ends; GDP is published about 63 days after)")
        L.append("    days  quarters  RMSE  rolling-mean RMSE  ratio  corr")
        L += [f"    {off:5d}  {int(r["n"]):7d}  {r["rmse"]:.2f}  {r["rmse_roll_mean"]:.2f}              {r["ratio_vs_roll_mean"]:.2f}   {r["corr"]:.2f}" for off, r in d.iterrows()]
    L.append("")
    L.append("===== LIVE ESTIMATES (q/q %, 80% range from recent out-of-sample errors with pandemic quarters excluded; YoY compounds the published quarters)")
    for vname, d in res["live"].items():
        for h, r in d.items():
            L.append(f"  {vname} {h}: {r['target']}  {r['point']:.2f}% q/q  YoY {r['yoy'] if r.get('yoy') is not None else float('nan'):.2f}%  (q/q range {r['lo80']:.2f} to {r['hi80']:.2f}, from {r['n_errors']} errors; as-of {r['off_days']} days vs quarter end" + (f"; anchor {r['anchor']:.2f}" if r["anchor"] is not None else "") + ")")
    return "\n".join(L)

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-store", help="path to the private survey store; adds the inputs in config/private_inputs.yaml (internal outputs only)")
    ap.add_argument("--out", help="output folder (required with --private-store; defaults to docs/data)")
    a = ap.parse_args(argv)
    if a.private_store and not a.out: ap.error("--out is required with --private-store, so private-input results never land in the public folder")
    today = pd.Timestamp.today().normalize()
    g, ident = load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n: raw for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    notes = []
    if a.private_store:
        from . import private_inputs
        p2, s2, r2 = private_inputs.load("config/private_inputs.yaml", a.private_store, today)
        for n, i, raw, s, sp, err in r2:
            ok, why, _age = (False, [err], 0) if err else inputs.assess(raw, s, sp, today)
            if ok: panel[n], specs[n] = p2[n], s2[n]; notes.append(f"private input used: {n} = {i}; {len(s)} monthly values {raw.index[0]} to {raw.index[-1]}" + (" (PROVISIONAL)" if sp.get("provisional") else ""))
            else: notes.append(f"private input NOT used: {n}: {'; '.join(why)}")
    loo = ("household_spending", "surveys") + tuple(n for n, sp in specs.items() if sp.get("provisional") and not sp.get("diffusion_only"))
    try:
        from . import component_model
        targets = component_model.load_targets()
    except Exception as e:
        targets = None; notes.append(f"component model NOT run: {e}")
    res = run_models(g, panel, specs, today, loo=loo, targets=targets)
    out = pathlib.Path(a.out or "docs/data"); out.mkdir(parents=True, exist_ok=True)
    t = text(res, ident)
    if a.private_store: t = "INTERNAL: THIS REPORT USES PRIVATE SURVEY VALUES AND MUST NOT BE PUBLISHED OR COPIED INTO A PUBLIC REPOSITORY\n" + "\n".join(notes) + "\n\n" + t
    (out / "nowcast_backtest_report.txt").write_text(t); print(t)
    blob = json.dumps({"today": res["today"], "inputs": res["inputs"], "live": res["live"],
        "scores": {v: {h: res["horizons"][v][h][0]["scores"] for h in HORIZONS} for v in res["horizons"]}}, default=float, indent=1)
    (out / "nowcast_live.json").write_text(blob)
    (out / "nowcast_backtest.json").write_text(json.dumps(backtest_blob(res, g), default=float, separators=(",", ":")))
    # Every run also keeps its own dated copy that is never overwritten: this is the record of what was forecast BEFORE each GDP print,
    # which is the only honest out-of-sample test of the live model.
    vint = pathlib.Path("archive/nowcast_vintages") if not a.private_store else out / "vintages"; vint.mkdir(parents=True, exist_ok=True)
    (vint / f"{pd.Timestamp(res['today']).date()}.json").write_text(blob)

if __name__ == "__main__":
    main()
