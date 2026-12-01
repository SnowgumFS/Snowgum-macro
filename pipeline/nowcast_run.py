"""First real backtest and live estimates for the GDP nowcast. Writes a report and a JSON for review.
Nothing here is shown on the public dashboard until the results have been reviewed."""
import json, pathlib
import numpy as np, pandas as pd, yaml
from . import abs_api, inputs, nowcast

START = pd.Period("2000Q1", "Q")                   # first scored quarter
COVID = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))
HORIZONS = ("prev", "now", "next")
LABEL = {"prev": "previous quarter (as-of 60 days after quarter end)", "now": "current quarter (about 75 days in)", "next": "next quarter (about 75 days into the quarter before)"}

def load_gdp(cfg_series):
    spec = cfg_series["abs"]["gdp_qoq"]
    _, raw = abs_api.fetch_csv(spec["dataflow_id"], "all", start="1959")
    s, ident = abs_api.select_series(raw, spec["match"], spec.get("exclude", []), "Q")
    return s, ident

def score_windows(bt):
    out = {"all scored quarters": bt}
    out["excluding 2020Q1-2021Q4 (pandemic)"] = bt[(bt.index < COVID[0]) | (bt.index > COVID[1])]
    out["2012Q3 onward (household-spending era)"] = bt[bt.index >= pd.Period("2012Q3", "Q")]
    return {k: nowcast.score(v) for k, v in out.items()}

def interval(bt, horizon_point, n=40, lo=0.1, hi=0.9):
    e = (bt["actual"] - bt["model"]).tail(n)
    e = e[(e.index < COVID[0]) | (e.index > COVID[1])] if len(e) > 20 else e
    return float(horizon_point + e.quantile(lo)), float(horizon_point + e.quantile(hi)), int(len(e))

VARIANTS = {"combo_plain": (None, "combo"), "combo_anchored": (12, "combo"),
            "factor_anchored": (12, "factor"), "ridge_anchored": (12, "ridge")}
AGE = {"prev": 1, "now": 1, "next": 2}      # quarters back from the target of the latest published GDP at each horizon
PROFILE_OFFSETS = (-105, -75, -45, -15, 0, 15, 30, 45, 60)
PROFILE_VARIANTS = ("combo_anchored", "factor_anchored")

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

def run_models(g, panel, specs, today, start=START, loo=("household_spending", "surveys"), profile_offsets=PROFILE_OFFSETS):
    res = {"today": str(pd.Timestamp(today).date()), "inputs": sorted(panel), "horizons": {}, "live": {}, "profile": {}}
    for vname, (anc, meth) in VARIANTS.items():
        res["horizons"][vname] = {}
        for h in HORIZONS:
            bt = nowcast.backtest(g, panel, specs, h, start=start, anchor=anc, method=meth)
            info = {"scores": score_windows(bt), "n": len(bt),
                    "mean_weights": pd.DataFrame(list(bt["weights"])).fillna(0).mean().sort_values(ascending=False).round(3).to_dict() if len(bt) else {},
                    "recent": [(str(q), round(r.actual, 2), round(r.model, 2), round(r.bench_roll, 2) if r.bench_roll == r.bench_roll else float("nan")) for q, r in bt.tail(8).iterrows()],
                    "without": {}}
            if vname in ("combo_anchored", "factor_anchored"):
                for name in loo:             # a name is one input or a whole group (every input whose spec has that group)
                    drop = {k for k in panel if k == name or specs[k].get("group") == name}
                    if drop and len(panel) > len(drop):
                        p2 = {k: v for k, v in panel.items() if k not in drop}
                        info["without"][name] = score_windows(nowcast.backtest(g, p2, specs, h, start=start, anchor=anc, method=meth))
            res["horizons"][vname][h] = (info, bt)
        for h in HORIZONS:
            info, bt = res["horizons"][vname][h]
            info["yoy"] = yoy_scores(g, bt, res["horizons"][vname]["now"][1], h)
    last = g.index[-1]
    targets = {"prev": (last + 1, 0), "now": (last + 2, 0), "next": (last + 3, 1)}
    for vname, (anc, meth) in VARIANTS.items():
        res["live"][vname] = {}
        for h, (t, back) in targets.items():
            r = nowcast.live_nowcast(g, panel, specs, t, today, back=back, anchor=anc, method=meth)
            if r:
                lo, hi, n = interval(res["horizons"][vname][h][1], r["point"])
                res["live"][vname][h] = {"target": str(t), "point": round(r["point"], 3), "lo80": round(lo, 3), "hi80": round(hi, 3), "n_errors": n,
                                         "off_days": r["off"], "anchor": None if r["anchor"] is None else round(r["anchor"], 3),
                                         "weights": {k: round(float(v), 3) for k, v in sorted(r["weights"].items(), key=lambda kv: -kv[1])}}
        L = res["live"][vname]
        pub = lambda q: float(g[q])
        if "prev" in L:
            L["prev"]["yoy"] = round(nowcast.compound([pub(last - 2), pub(last - 1), pub(last), L["prev"]["point"]]), 2)
            if "now" in L:
                L["now"]["yoy"] = round(nowcast.compound([pub(last - 1), pub(last), L["prev"]["point"], L["now"]["point"]]), 2)
                if "next" in L:
                    L["next"]["yoy"] = round(nowcast.compound([pub(last), L["prev"]["point"], L["now"]["point"], L["next"]["point"]]), 2)
    for vname in PROFILE_VARIANTS:
        if profile_offsets:
            anc, meth = VARIANTS[vname]
            res["profile"][vname] = nowcast.profile(g, panel, specs, profile_offsets, start=start, anchor=anc, method=meth, exclude=COVID)
    return res

def _line(w, sc):
    t = (f"  {w}: n {sc['n']}, RMSE {sc['rmse']:.2f}; vs long-run mean {sc['rmse_bench']:.2f} (ratio {sc['rel_rmse']:.2f}, DM p {sc['dm_p']:.3f})")
    if "rmse_roll" in sc:
        t += f"; vs 12-quarter rolling mean {sc['rmse_roll']:.2f} (ratio {sc['rel_rmse_roll']:.2f}, DM p {sc['dm_p_roll']:.3f})"
    return t + f"; corr {sc['corr']:.2f}, bias {sc['bias']:+.2f}"

def text(res, gdp_ident):
    L = ["GDP NOWCAST: BACKTEST AND LIVE ESTIMATES, ITERATION 3 (for review; not shown on the public dashboard)", f"run date {res['today']}",
         f"target: {gdp_ident}", f"inputs used ({len(res['inputs'])}): {', '.join(res['inputs'])}",
         "Methods: COMBO = one-variable bridge regressions combined by inverse error; FACTOR = a diffusion index (first principal component of each indicator group: activity, labour, investment, financial) regressed on growth; "
         "RIDGE = all indicators in one shrunk regression. ANCHORED = growth relative to the mean of the last 12 published quarters. Expanding window, pseudo-real-time with publication lags (lags unverified), final-vintage data. "
         "DM p tests the model against each benchmark (ratio below 1 = smaller error). Year-on-year figures compound the three earlier published quarters with the nowcast.", ""]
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
    L.append("===== ACCURACY BY DATE: error against days relative to the end of the target quarter (pandemic quarters excluded)")
    for vname, d in res["profile"].items():
        L.append(f"  {vname}  (negative = before the quarter ends; GDP is published about 63 days after)")
        L.append("    days  quarters  RMSE  rolling-mean RMSE  ratio  corr")
        L += [f"    {off:5d}  {int(r["n"]):7d}  {r["rmse"]:.2f}  {r["rmse_roll_mean"]:.2f}              {r["ratio_vs_roll_mean"]:.2f}   {r["corr"]:.2f}" for off, r in d.iterrows()]
    L.append("")
    L.append("===== LIVE ESTIMATES (q/q %, 80% range from recent out-of-sample errors with pandemic quarters excluded; YoY compounds the published quarters)")
    for vname, d in res["live"].items():
        for h, r in d.items():
            L.append(f"  {vname} {h}: {r['target']}  {r['point']:.2f}% q/q  YoY {r.get('yoy', float('nan')):.2f}%  (q/q range {r['lo80']:.2f} to {r['hi80']:.2f}, from {r['n_errors']} errors; as-of {r['off_days']} days vs quarter end" + (f"; anchor {r['anchor']:.2f}" if r["anchor"] is not None else "") + ")")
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
    loo = ("household_spending", "surveys") + tuple(n for n, sp in specs.items() if sp.get("provisional"))
    res = run_models(g, panel, specs, today, loo=loo)
    out = pathlib.Path(a.out or "docs/data"); out.mkdir(parents=True, exist_ok=True)
    t = text(res, ident)
    if a.private_store: t = "INTERNAL: THIS REPORT USES PRIVATE SURVEY VALUES AND MUST NOT BE PUBLISHED OR COPIED INTO A PUBLIC REPOSITORY\n" + "\n".join(notes) + "\n\n" + t
    (out / "nowcast_backtest_report.txt").write_text(t); print(t)
    blob = json.dumps({"today": res["today"], "inputs": res["inputs"], "live": res["live"],
        "scores": {v: {h: res["horizons"][v][h][0]["scores"] for h in HORIZONS} for v in VARIANTS}}, default=float, indent=1)
    (out / "nowcast_live.json").write_text(blob)
    # Every run also keeps its own dated copy that is never overwritten: this is the record of what was forecast BEFORE each GDP print,
    # which is the only honest out-of-sample test of the live model.
    vint = pathlib.Path("archive/nowcast_vintages") if not a.private_store else out / "vintages"; vint.mkdir(parents=True, exist_ok=True)
    (vint / f"{pd.Timestamp(res['today']).date()}.json").write_text(blob)

if __name__ == "__main__":
    main()
