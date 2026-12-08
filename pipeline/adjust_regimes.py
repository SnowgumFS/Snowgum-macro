"""Should the survey adjustment lean harder when the survey signal is large? (Owner request, 8 Dec 2026.)

Production rule (pipeline/adjustment.py): forecast = trend + clip(beta * D, +/-0.3), one shrunk, non-negative slope of past trend errors
on the diffusion index D. That slope is the same for a mild reading and an extreme one. This module tests rules whose impact grows when
the signal is large, scored exactly as production is scored: pseudo-real time, coefficients fitted only on GDP quarters published at each
as-of date, pandemic quarters left out of fitting and scoring, shrinkage n/(n+10).

EVERYTHING BELOW IS DECLARED BEFORE THE FIRST RUN (8 Dec 2026, 13:40 AEDT): the rules, knots (1.0 and 1.5 index units, about one and one
and a half standard deviations of D), caps, sign limits and the pass mark. Nothing is chosen after seeing results.

Rules (a = adjustment in percentage points of quarterly growth):
  linear_cap03    a = b*D, cap 0.3 (PRODUCTION; the harness must reproduce it exactly, see integrity checks)
  linear_cap06    a = b*D, cap 0.6 (does the cap bind?)
  kink_10         a = b1*D + b2*tail(D, 1.0), cap 0.6      tail(x, k) = sign(x) * max(|x| - k, 0): extra slope beyond the knot
  kink_15         a = b1*D + b2*tail(D, 1.5), cap 0.6
  cubic           a = b1*D + b3*D^3/9, cap 0.6             (D^3/9 equals D at |D| = 3)
  momentum        a = b1*D + b2*dD, cap 0.6                dD = change in D from the previous quarter ("a substantial move")
  move_kink_10    a = b1*D + b2*tail(dD, 1.0), cap 0.6     extra weight only for large quarter-on-quarter moves
  imposed_x15/x2/x3   a = b*D + (m-1)*b*tail(D, 1.0), cap 0.6: slope b inside the knot, m*b beyond it. NOT fitted: m is imposed, to show
                      what simply giving large readings more weight would have done.
Sign limits (theory, not fit): b1 >= 0; the total slope beyond a knot b1 + b2 >= 0 (the data MAY say tails deserve LESS weight); cubic
slope non-negative up to |D| = 3; momentum coefficients >= 0. A tail regressor needs at least 4 non-zero past values, else it is dropped.

Two forms, both scored:
  headline  trend + a (the form of the dashboard's headline model, trend_adj: no fade)
  faded     the component model with a, the adjustment fading as each component's hard data arrive (components_adj), so the estimate
            converges on the sum of the GDP partials as formal data come in.

PASS MARK (declared in advance): a rule is recommended over production only if, in BOTH forms, it has lower RMSE than production
(pandemic excluded) at all three horizons AND lower RMSE on the large-signal quarters (|D| >= 1 at the time) at the now and next horizons.
Diebold-Mariano p-values are reported; with roughly 100 quarters and few large-signal quarters, significance is not expected.

Uses private survey values: run in the PRIVATE repository only.
    python -m pipeline.adjust_regimes --private-store ../data/surveys/survey_values.csv --out ../nowcast
"""
import argparse, json, pathlib
import numpy as np, pandas as pd, yaml
from . import nowcast, inputs, adjustment as AJ, nowcast_run as R

BIG = 1.0                    # large-signal threshold for the conditional scores (index units)
RULES = {
    "linear_cap03": dict(cols=("D",), cap=0.3, label="linear, cap 0.3 (production)"),
    "linear_cap06": dict(cols=("D",), cap=0.6, label="linear, cap 0.6"),
    "kink_10": dict(cols=("D", "tail10"), cap=0.6, label="extra slope beyond |D| 1.0 (fitted)"),
    "kink_15": dict(cols=("D", "tail15"), cap=0.6, label="extra slope beyond |D| 1.5 (fitted)"),
    "cubic": dict(cols=("D", "D3"), cap=0.6, label="cubic in D (fitted)"),
    "momentum": dict(cols=("D", "dD"), cap=0.6, label="level + quarterly change in D (fitted)"),
    "move_kink_10": dict(cols=("D", "dtail10"), cap=0.6, label="level + large changes in D beyond 1.0 (fitted)"),
    "imposed_x15": dict(cols=("D",), imposed=1.5, cap=0.6, label="slope x1.5 beyond |D| 1.0 (imposed)"),
    "imposed_x2": dict(cols=("D",), imposed=2.0, cap=0.6, label="slope x2 beyond |D| 1.0 (imposed)"),
    "imposed_x3": dict(cols=("D",), imposed=3.0, cap=0.6, label="slope x3 beyond |D| 1.0 (imposed)"),
}
BASE = "linear_cap03"
MIN_TAIL = 4

def tail(x, k):
    return np.sign(x) * (x.abs() - k).clip(lower=0)

def features(D):
    """Regressors for every rule, by quarter. dD uses the previous quarter's D from the same horizon's table (known at the as-of date)."""
    D = D.sort_index()
    F = pd.DataFrame({"D": D})
    F["tail10"], F["tail15"] = tail(D, 1.0), tail(D, 1.5)
    F["D3"] = D ** 3 / 9.0
    dd = pd.Series(D.values - D.reindex([q - 1 for q in D.index]).values, index=D.index)
    F["dD"], F["dtail10"] = dd, tail(dd, 1.0)
    return F

def fit(F, err, past, cols, shrink_k=10, min_fit=16, min_tail=MIN_TAIL):
    """No-intercept OLS of past trend errors on the rule's regressors, shrunk n/(n+k), sign limits applied. None until min_fit quarters."""
    d = pd.concat([F.reindex(past)[list(cols)], err.reindex(past).rename("_y")], axis=1).dropna(subset=["D", "_y"])
    d = d.fillna(0.0)
    if len(d) < min_fit:
        return None
    use = [c for c in cols if c == "D" or (d[c] != 0).sum() >= min_tail]
    X, y = d[use].values, d["_y"].values
    if (X ** 2).sum() == 0:
        return {c: 0.0 for c in cols}
    b = dict(zip(use, np.linalg.lstsq(X, y, rcond=None)[0]))
    s = len(d) / (len(d) + shrink_k)
    b = {k: float(v) * s for k, v in b.items()}
    b["D"] = max(0.0, b["D"])
    for c in ("tail10", "tail15"):
        if c in b: b[c] = max(b[c], -b["D"])
    if "D3" in b: b["D3"] = max(b["D3"], -b["D"] / 3.0)
    for c in ("dD", "dtail10"):
        if c in b: b[c] = max(0.0, b[c])
    return {c: b.get(c, 0.0) for c in cols}

def adjust(row, coef, rule):
    if coef is None or row is None or row["D"] != row["D"]:
        return 0.0
    v = lambda c: 0.0 if row[c] != row[c] else float(row[c])
    a = sum(coef[c] * v(c) for c in rule["cols"])
    if rule.get("imposed"):
        a += (rule["imposed"] - 1.0) * coef["D"] * v("tail10")
    cap = rule.get("cap")
    return float(np.clip(a, -cap, cap)) if cap is not None else float(a)

def rule_backtest(trend_bt, X, h, cfg, exclude=R.COVID, rules=RULES):
    """Adjustment series by rule for one horizon. Same past-quarter rule as adjustment.backtest."""
    D, _ = AJ.diffusion(X, cfg, exclude)
    F = features(D)
    err = trend_bt["actual"] - trend_bt["model"]
    off, back = nowcast.horizon_def(h)
    k = nowcast.gdp_age(off, pd.Period("2010Q1", "Q"))
    out = {}
    for name, rule in rules.items():
        adj, coefs = {}, {}
        for t in trend_bt.index:
            past = [q for q in err.index if q <= t - k and not nowcast._in(q, exclude)]
            c = fit(F, err, past, rule["cols"], cfg.get("shrink_k", 10), cfg.get("min_fit", 16))
            adj[t] = adjust(F.loc[t] if t in F.index else None, c, rule); coefs[t] = c
        out[name] = (pd.Series(adj).sort_index(), coefs)
    return F, out

def _rmse(e):
    e = np.asarray(e, dtype=float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else None

def score(actual, trend, model, base, F, exclude=R.COVID):
    d = pd.DataFrame({"actual": actual, "trend": trend, "model": model, "base": base}).dropna()
    d = d[[not nowcast._in(q, exclude) for q in d.index]]
    Fd = F.reindex(d.index)
    et, em, eb = d["actual"] - d["trend"], d["actual"] - d["model"], d["actual"] - d["base"]
    p_t, p_b = nowcast.dm_test(et.values, em.values)[1], nowcast.dm_test(eb.values, em.values)[1]
    out = {"n": len(d), "rmse": _rmse(em), "rmse_trend": _rmse(et), "rmse_base": _rmse(eb),
           "ratio_trend": _rmse(em) / _rmse(et), "ratio_base": _rmse(em) / _rmse(eb),
           "dm_p_vs_trend": None if p_t != p_t else float(p_t), "dm_p_vs_base": None if p_b != p_b else float(p_b),
           "mean_abs_adj": float((d["model"] - d["trend"]).abs().mean())}
    for key, mask in (("big", Fd["D"].abs() >= BIG), ("bigmove", Fd["dD"].abs() >= BIG), ("since2012q3", d.index >= pd.Period("2012Q3", "Q")),
                      ("since2000q1", d.index >= pd.Period("2000Q1", "Q"))):
        s = d[np.asarray(mask, dtype=bool)]
        out[key] = {"n": len(s), "rmse": _rmse(s["actual"] - s["model"]), "rmse_trend": _rmse(s["actual"] - s["trend"]),
                    "rmse_base": _rmse(s["actual"] - s["base"])}
    return out

def live_estimates(g, panel, specs, today, trend_errs, cfg, exclude=R.COVID, rules=RULES):
    """Today's estimate under each rule (headline form), on the live ragged edge, coefficients fitted as adjustment.live fits beta."""
    panel_m = R._model_panel(panel, specs)
    dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}
    out = {}
    for h, (t, back) in R.live_targets(g.index[-1], today).items():
        tr = nowcast.live_nowcast(g, panel_m, specs, t, today, back=back, **R.VARIANTS["trend_only"])
        if tr is None or h not in trend_errs: continue
        Xl = nowcast.quarter_features_live(dp, {k: specs[k] for k in dp}, t, back)
        Dl, _ = AJ.diffusion(Xl, cfg, exclude)
        Fl = features(Dl)
        err = trend_errs[h]
        past = [q for q in err.index if q < t and not nowcast._in(q, exclude)]
        row = Fl.loc[t] if t in Fl.index else None
        est = {}
        for name, rule in rules.items():
            c = fit(Fl, err, past, rule["cols"], cfg.get("shrink_k", 10), cfg.get("min_fit", 16))
            a = adjust(row, c, rule)
            est[name] = {"adj": round(a, 3), "point": round(tr["point"] + a, 2), "coef": None if c is None else {k: round(v, 3) for k, v in c.items()}}
        prod = AJ.live(g, tr["point"], Xl, err, t, cfg, exclude)
        out[h] = {"target": str(t), "trend": round(tr["point"], 2), "D": None if row is None else round(float(row["D"]), 2),
                  "dD": None if row is None or row["dD"] != row["dD"] else round(float(row["dD"]), 2), "rules": est,
                  "production_adj": prod["adj"]}
    return out

def run(g, panel, specs, today, targets, cfg, fade_rules=None, rules=RULES, start=R.START):
    panel_m = R._model_panel(panel, specs)
    res = {"today": str(pd.Timestamp(today).date()), "start": str(start), "headline": {}, "faded": {}, "checks": [], "big_quarters": {}}
    trend_errs = {}
    for h in R.HORIZONS:
        tb = nowcast.backtest(g, panel_m, specs, h, start=start, **R.VARIANTS["trend_only"])
        trend_errs[h] = tb["actual"] - tb["model"]
        X = nowcast.quarter_features({k: v for k, v in panel.items() if k in cfg["indicators"]}, specs, h)
        F, rb = rule_backtest(tb, X, h, cfg, rules=rules)
        prod, _ = AJ.backtest(tb, X, h, cfg, R.COVID)
        gap = float((prod["adj"] - rb[BASE][0].reindex(prod.index)).abs().max())
        res["checks"].append({"check": f"{h}: harness linear_cap03 reproduces production adjustment", "max_abs_diff": gap, "ok": gap < 1e-9})
        base_model = tb["model"] + rb[BASE][0].reindex(tb.index)
        res.setdefault("series", {})[h] = {str(q): {"actual": tb.at[q, "actual"], "trend": tb.at[q, "model"],
                                                    "D": None if F["D"].get(q) != F["D"].get(q) or q not in F.index else float(F.at[q, "D"]),
                                                    **{n: float(a.get(q, 0.0)) for n, (a, _) in rb.items()}} for q in tb.index}
        res["headline"][h] = {n: score(tb["actual"], tb["model"], tb["model"] + a.reindex(tb.index), base_model, F) for n, (a, _) in rb.items()}
        d = F.reindex(tb.index).assign(actual=tb["actual"], trend=tb["model"])
        big = d[(d["D"].abs() >= BIG).values & np.array([not nowcast._in(q, R.COVID) for q in d.index], dtype=bool)]
        res["big_quarters"][h] = [{"q": str(q), "D": round(r.D, 2), "dD": None if r.dD != r.dD else round(r.dD, 2), "actual": round(r.actual, 2),
                                   "trend": round(r.trend, 2), **{n: round(float(rb[n][0].get(q, 0.0)), 2) for n in ("linear_cap03", "kink_10", "momentum", "imposed_x2")}}
                                  for q, r in big.iterrows()]
        if targets is not None:
            from . import component_model
            fbt = {}
            for n in (fade_rules or rules):
                bt, _ = component_model.backtest(g, targets, panel_m, specs, h, start=start, agg=tb["model"], adj=rb[n][0])
                fbt[n] = bt["model"]
            fb = fbt[BASE]
            res["faded"][h] = {n: score(tb["actual"], tb["model"], m, fb, F) for n, m in fbt.items()}
    res["live"] = live_estimates(g, panel, specs, today, trend_errs, cfg, rules=rules)
    for h, L in res["live"].items():
        d = abs(L["rules"][BASE]["adj"] - L["production_adj"])
        res["checks"].append({"check": f"live {h}: harness linear_cap03 reproduces production adjustment", "max_abs_diff": d, "ok": d < 1e-3})
    res["verdict"] = verdict(res)
    return res

def verdict(res):
    out = {}
    for n in RULES:
        if n == BASE: continue
        ok = True
        for form in ("headline", "faded"):
            S = res.get(form) or {}
            if not S: ok = False; continue
            for h in R.HORIZONS:
                s = S.get(h, {}).get(n)
                if s is None or not s["rmse"] < s["rmse_base"]: ok = False
                if h in ("now", "next") and s is not None and not (s["big"]["n"] and s["big"]["rmse"] < s["big"]["rmse_base"]): ok = False
        out[n] = ok
    return out

def text(res):
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    L = ["INTERNAL: USES PRIVATE SURVEY VALUES. NOT FOR PUBLICATION.",
         f"LARGE-SIGNAL WEIGHTING TEST (pipeline/adjust_regimes.py), run {res['today']}, first scored quarter {res.get('start')}. Rules and pass mark declared in the module docstring before the run.",
         "RMSE of quarterly GDP growth (pp), pandemic quarters excluded. 'vs prod' = ratio to the production rule on the same quarters (<1 better).",
         f"'big' = quarters where |D| >= {BIG} at the time; 'bigmove' = quarters where D changed by >= {BIG} from the previous quarter.", "", "INTEGRITY CHECKS"]
    L += [f"  {'OK  ' if c['ok'] else 'FAIL'} {c['check']} (max diff {c['max_abs_diff']:.2e})" for c in res["checks"]]
    for form, title in (("headline", "HEADLINE FORM: trend + adjustment (dashboard headline model, no fade)"),
                        ("faded", "FADED FORM: component model, adjustment fades as hard data arrive")):
        if not res.get(form): continue
        L += ["", title]
        for h in R.HORIZONS:
            S = res[form].get(h)
            if not S: continue
            b = S[BASE]
            L.append(f"  {h.upper()}  n {b['n']}  trend RMSE {f(b['rmse_trend'])}   big quarters n {b['big']['n']}, bigmove n {b['bigmove']['n']}")
            L.append(f"    {'rule':<15}{'RMSE':>7}{'vs trend':>9}{'vs prod':>8}{'p(prod)':>8}{'big RMSE':>9}{'big trend':>10}{'big prod':>9}{'bigmove':>8}{'2012Q3+':>8}{'mean|a|':>8}")
            for n, s in S.items():
                L.append(f"    {n:<15}{f(s['rmse']):>7}{f(s['ratio_trend']):>9}{f(s['ratio_base']):>8}{f(s['dm_p_vs_base'], 2):>8}{f(s['big']['rmse']):>9}"
                         f"{f(s['big']['rmse_trend']):>10}{f(s['big']['rmse_base']):>9}{f(s['bigmove']['rmse']):>8}{f(s['since2012q3']['rmse']):>8}{f(s['mean_abs_adj']):>8}")
    for h in ("prev", "next"):
        L += ["", f"LARGE-SIGNAL QUARTERS ({h} horizon, headline form)"] + [f"    {r['q']:<9}{f(r['D'], 2):>6}{f(r['dD'], 2):>6}{f(r['actual'], 2):>8}{f(r['trend'], 2):>7}"
             f"{f(r['actual'] - r['trend'], 2):>7}{f(r['linear_cap03'], 2):>7}{f(r['kink_10'], 2):>8}{f(r['momentum'], 2):>9}{f(r['imposed_x2'], 2):>6}" for r in res["big_quarters"].get(h, [])]
    L += ["", "LARGE-SIGNAL QUARTERS (now horizon, headline form): actual minus trend vs the adjustment each rule made"]
    L.append(f"    {'quarter':<9}{'D':>6}{'dD':>6}{'actual':>8}{'trend':>7}{'miss':>7}{'prod':>7}{'kink_10':>8}{'momentum':>9}{'x2':>6}")
    for r in res["big_quarters"].get("now", []):
        L.append(f"    {r['q']:<9}{f(r['D'], 2):>6}{f(r['dD'], 2):>6}{f(r['actual'], 2):>8}{f(r['trend'], 2):>7}{f(r['actual'] - r['trend'], 2):>7}"
                 f"{f(r['linear_cap03'], 2):>7}{f(r['kink_10'], 2):>8}{f(r['momentum'], 2):>9}{f(r['imposed_x2'], 2):>6}")
    L += ["", "TODAY'S ESTIMATES BY RULE (headline form)"]
    for h, x in res["live"].items():
        L.append(f"  {h.upper()} {x['target']}: trend {x['trend']}, D {x['D']}, change in D {x['dD']}")
        for n, e in x["rules"].items():
            L.append(f"    {n:<15} adjustment {e['adj']:+.3f}  estimate {e['point']:.2f}   coef {e['coef']}")
    L += ["", "VERDICT AGAINST THE PRE-DECLARED PASS MARK"] + [f"  {n:<15} {'PASSES' if ok else 'does not pass'}" for n, ok in res["verdict"].items()]
    return "\n".join(L)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fade", action="store_true", help="skip the component-model (faded) form")
    ap.add_argument("--start", default=str(R.START), help="first scored quarter. ROBUSTNESS ONLY (added 8 Dec 2026 after the first results, to bring the "
                    "1990-91 recession into the large-signal sample): the pass mark is judged on the default 2000Q1 start")
    a = ap.parse_args(argv)
    today = pd.Timestamp.today().normalize()
    g, _ = R.load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    from . import private_inputs
    p2, s2, r2 = private_inputs.load("config/private_inputs.yaml", a.private_store, today)
    for n, i, raw, s, sp, err in r2:
        if not err and inputs.assess(raw, s, sp, today)[0]: panel[n], specs[n] = p2[n], s2[n]
    targets = None
    if not a.no_fade:
        from . import component_model
        targets = component_model.load_targets()
    res = run(g, panel, specs, today, targets, AJ.load_cfg(), start=pd.Period(a.start, "Q"))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t = text(res); (out / "adjust_regimes_report.txt").write_text(t); print(t)
    (out / "adjust_regimes.json").write_text(json.dumps(res, default=float, indent=1))
    if not all(c["ok"] for c in res["checks"]):
        raise SystemExit("integrity check failed: the harness does not reproduce the production adjustment")

if __name__ == "__main__":
    main()
