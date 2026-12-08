"""Which inputs drive the survey/labour adjustment? (Owner question, 8 Dec 2026.)

1. TODAY: each input's share of the live adjustment, exactly as production computes it:
       adj = beta * D,  D = mean over reporting groups of (mean over the group's reporting inputs of signed z-score)
   so input i contributes beta * z_i / (groups reporting * inputs reporting in i's group). Contributions sum to the adjustment (before the
   cap; the report says if the cap binds).
2. HISTORY: each input's own real-time link to GDP surprises: correlation of its signed z-score with the trend error, quarters scored by the
   weekly backtest (2000Q1+), pandemic out, with the number of quarters (private surveys have short histories). Descriptive, not a model.

Uses private survey values: run in the PRIVATE repository only.
    python -m pipeline.adjust_contrib --private-store ../data/surveys/survey_values.csv --out ../nowcast/adjust_contrib
"""
import argparse, json, pathlib
import numpy as np, pandas as pd, yaml
from . import nowcast, inputs, adjustment as AJ, nowcast_run as R

def source(k):
    if k.startswith("nab_"): return "NAB"
    if k.startswith(("flash_pmi", "pmi_")): return "S&P Global PMI"
    if k.startswith(("wmi_", "westpac_")): return "Westpac-MI"
    return "ABS/RBA hard data"

def contributions(X_live, target, err_hist, cfg, exclude=R.COVID):
    ind = {k: v for k, v in cfg["indicators"].items() if k in X_live.columns}
    Z = AJ.zscores(X_live[list(ind)], exclude, cfg.get("min_past", 12))
    for k, v in ind.items():
        Z[k] = Z[k] * v["sign"]
    D, G = AJ.diffusion(X_live, cfg, exclude)
    past = [q for q in err_hist.index if q < target and not nowcast._in(q, exclude)]
    b = AJ.beta_at(D, err_hist, past, cfg.get("shrink_k", 10), cfg.get("min_fit", 16)) or 0.0
    z = Z.loc[target] if target in Z.index else pd.Series(dtype=float)
    groups = {g: [k for k, v in ind.items() if v["group"] == g and z.get(k) == z.get(k) and k in z.index] for g in sorted({v["group"] for v in ind.values()})}
    groups = {g: ks for g, ks in groups.items() if ks}
    ng = len(groups)
    rows = []
    for g, ks in groups.items():
        for k in ks:
            rows.append({"input": k, "group": g, "z": float(z[k]), "share_of_D": float(z[k]) / (ng * len(ks)), "contribution": b * float(z[k]) / (ng * len(ks))})
    missing = [k for k in ind if k not in [r["input"] for r in rows]]
    d = D.get(target, np.nan)
    raw = b * d if d == d else 0.0
    cap = cfg.get("cap")
    return {"target": str(target), "beta": b, "D": None if d != d else float(d), "adj_uncapped": raw,
            "adj": float(np.clip(raw, -cap, cap)) if cap is not None else raw, "groups_reporting": ng,
            "group_means": {g: float(G.at[target, g]) for g in groups} if target in G.index else {},
            "inputs": sorted(rows, key=lambda r: r["contribution"]), "not_reporting": missing}

def history(g, panel, specs, cfg, exclude=R.COVID):
    panel_m = R._model_panel(panel, specs)
    out = {}
    for h in R.HORIZONS:
        tb = nowcast.backtest(g, panel_m, specs, h, start=R.START, **R.VARIANTS["trend_only"])
        err = (tb["actual"] - tb["model"]).dropna()
        err = err[[not nowcast._in(q, exclude) for q in err.index]]
        X = nowcast.quarter_features({k: v for k, v in panel.items() if k in cfg["indicators"]}, specs, h)
        ind = {k: v for k, v in cfg["indicators"].items() if k in X.columns}
        Z = AJ.zscores(X[list(ind)], exclude, cfg.get("min_past", 12))
        D, G = AJ.diffusion(X, cfg, exclude)
        res = {}
        for k, v in ind.items():
            s = (Z[k] * v["sign"]).reindex(err.index)
            m = s.notna()
            n = int(m.sum())
            res[k] = {"group": v["group"], "n": n, "first": str(err.index[m][0]) if n else None,
                      "corr": float(np.corrcoef(s[m], err[m])[0, 1]) if n >= 12 and s[m].std() > 0 else None}
        for gname in G.columns:
            s = G[gname].reindex(err.index); m = s.notna(); n = int(m.sum())
            res["GROUP " + gname] = {"group": gname, "n": n, "first": str(err.index[m][0]) if n else None,
                                     "corr": float(np.corrcoef(s[m], err[m])[0, 1]) if n >= 12 and s[m].std() > 0 else None}
        s = D.reindex(err.index); m = s.notna()
        res["INDEX D"] = {"group": "all", "n": int(m.sum()), "first": str(err.index[m][0]) if m.any() else None,
                          "corr": float(np.corrcoef(s[m], err[m])[0, 1]) if m.sum() >= 12 else None}
        out[h] = {"res": res, "err": err}
    return out

def text(today, live, hist, private_names):
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}"
    L = ["INTERNAL: USES PRIVATE SURVEY VALUES. NOT FOR PUBLICATION.",
         f"WHAT DRIVES THE SURVEY/LABOUR ADJUSTMENT (pipeline/adjust_contrib.py), run {today}. Blended inputs (public + private surveys).",
         "z = the input's latest quarter-to-date reading in standard deviations from its own past (signed so that negative = weaker growth).",
         "contribution = percentage points of quarterly GDP growth added to the trend estimate by this input today.", ""]
    for h, x in live.items():
        L.append(f"{h.upper()} {x['target']}: weight (beta) {x['beta']:.3f}, index D {f(x['D'])}, adjustment {f(x['adj'], 3)} "
                 f"(uncapped {f(x['adj_uncapped'], 3)}), {x['groups_reporting']} groups reporting")
        L.append("   group means: " + ", ".join(f"{g} {f(v)}" for g, v in x["group_means"].items()))
        L.append(f"   {'input':<32}{'group':<16}{'src':<8}{'z':>7}{'contrib':>9}")
        for r in x["inputs"]:
            L.append(f"   {r['input']:<32}{r['group']:<16}{('private' if r['input'] in private_names else 'public'):<8}{f(r['z']):>7}{f(r['contribution'], 3):>9}")
        if x["not_reporting"]: L.append("   not reporting this quarter: " + ", ".join(x["not_reporting"]))
        bysrc = {}
        for r in x["inputs"]:
            src = source(r["input"])
            bysrc[src] = bysrc.get(src, 0.0) + r["contribution"]
        L.append("   by source: " + ", ".join(f"{k} {v:+.3f}" for k, v in sorted(bysrc.items(), key=lambda kv: kv[1])))
        L.append("")
    L.append("HISTORY: correlation of each input's signed z-score with the trend error (actual minus trend), 2000Q1+, pandemic out")
    hs = list(hist)
    L.append(f"   {'input':<32}{'group':<16}" + "".join(f"{h:>14}" for h in hs) + "   first quarter")
    keys = list(hist[hs[0]]["res"])
    for k in keys:
        cells = "".join(f"{(f(hist[h]['res'][k]['corr']) + ' n' + str(hist[h]['res'][k]['n'])):>14}" for h in hs)
        L.append(f"   {k:<32}{hist[hs[0]]['res'][k]['group']:<16}{cells}   {hist[hs[0]]['res'][k]['first']}")
    L.append("   (|corr| of about 0.2 on 40 quarters, or 0.3 on 30, is roughly the 5% significance level; inputs with short histories cannot show more than a weak link)")
    return "\n".join(L)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-store", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    today = pd.Timestamp.today().normalize()
    cfg = AJ.load_cfg()
    g, _ = R.load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    from . import private_inputs
    p2, s2, r2 = private_inputs.load("config/private_inputs.yaml", a.private_store, today)
    private_names = set()
    for n, i, raw, s, sp, err in r2:
        if not err and inputs.assess(raw, s, sp, today)[0]:
            panel[n], specs[n] = p2[n], s2[n]; private_names.add(n)
    hist = history(g, panel, specs, cfg)
    panel_m = R._model_panel(panel, specs)
    dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}
    live = {}
    for h, (t, back) in R.live_targets(g.index[-1], today).items():
        if h not in hist: continue
        Xl = nowcast.quarter_features_live(dp, {k: specs[k] for k in dp}, t, back)
        live[h] = contributions(Xl, t, hist[h]["err"], cfg)
        tr = nowcast.live_nowcast(g, panel_m, specs, t, today, back=back, **R.VARIANTS["trend_only"])
        prod = AJ.live(g, tr["point"], Xl, hist[h]["err"], t, cfg, R.COVID)
        s = sum(r["contribution"] for r in live[h]["inputs"])
        live[h]["check"] = {"production_adj": prod["adj"], "sum_of_contributions": s, "trend": tr["point"],
                            "ok": abs(np.clip(s, -cfg["cap"], cfg["cap"]) - prod["adj"]) < 1e-3}
    t = text(str(today.date()), live, hist, private_names)
    t += "\n\nCHECKS\n" + "\n".join(f"   {'OK  ' if x['check']['ok'] else 'FAIL'} {h}: contributions sum to {x['check']['sum_of_contributions']:+.3f}; "
                                     f"production adjustment {x['check']['production_adj']:+.3f}; trend {x['check']['trend']:.2f}" for h, x in live.items())
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "adjust_contrib_report.txt").write_text(t); print(t)
    (out / "adjust_contrib.json").write_text(json.dumps({"today": str(today.date()), "live": live,
        "history": {h: x["res"] for h, x in hist.items()}}, default=float, indent=1))
    if not all(x["check"]["ok"] for x in live.values()):
        raise SystemExit("contributions do not reproduce the production adjustment")

if __name__ == "__main__":
    main()
