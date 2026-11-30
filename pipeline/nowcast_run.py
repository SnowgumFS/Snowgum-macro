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

def run_models(g, panel, specs, today, start=START, loo=("household_spending",)):
    res = {"today": str(pd.Timestamp(today).date()), "inputs": sorted(panel), "horizons": {}}
    for h in HORIZONS:
        bt = nowcast.backtest(g, panel, specs, h, start=start)
        info = {"scores": score_windows(bt), "n": len(bt),
                "mean_weights": pd.DataFrame(list(bt["weights"])).fillna(0).mean().sort_values(ascending=False).round(3).to_dict() if len(bt) else {},
                "recent": [(str(q), round(r.actual, 2), round(r.model, 2), round(r.bench, 2)) for q, r in bt.tail(12).iterrows()],
                "without": {}}
        for name in loo:
            if name in panel and len(panel) > 1:
                p2 = {k: v for k, v in panel.items() if k != name}
                info["without"][name] = score_windows(nowcast.backtest(g, p2, specs, h, start=start))
        res["horizons"][h] = (info, bt)
    last = g.index[-1]
    targets = {"prev": (last + 1, 0), "now": (last + 2, 0), "next": (last + 3, 1)}
    res["live"] = {}
    for h, (t, back) in targets.items():
        r = nowcast.live_nowcast(g, panel, specs, t, today, back=back)
        if r:
            lo, hi, n = interval(res["horizons"][h][1], r["point"])
            res["live"][h] = {"target": str(t), "point": round(r["point"], 3), "lo80": round(lo, 3), "hi80": round(hi, 3), "n_errors": n,
                              "off_days": r["off"], "weights": {k: round(float(v), 3) for k, v in sorted(r["weights"].items(), key=lambda kv: -kv[1])}}
    return res

def text(res, gdp_ident):
    L = ["GDP NOWCAST: FIRST BACKTEST AND LIVE ESTIMATES (for review; not shown on the public dashboard)", f"run date {res['today']}",
         f"target: {gdp_ident}", f"inputs used ({len(res['inputs'])}): {', '.join(res['inputs'])}",
         "Method: one-variable bridge regressions on quarterly averages of each input's PUBLISHED months, combined with inverse-error weights chosen inside each training window. "
         "Expanding window, pseudo-real-time with publication lags (lags unverified), final-vintage data. Benchmark is the historical mean of GDP growth.", ""]
    for h in HORIZONS:
        info, _ = res["horizons"][h]
        L += [f"===== {h.upper()}: {LABEL[h]}  ({info['n']} scored quarters)"]
        for w, sc in info["scores"].items():
            if sc: L.append(f"  {w}: n {sc['n']}, RMSE {sc['rmse']:.2f} vs benchmark {sc['rmse_bench']:.2f} (ratio {sc['rel_rmse']:.2f}), MAE {sc['mae']:.2f}, out-of-sample R2 {sc['oos_r2']:.2f}, corr {sc['corr']:.2f}, DM p {sc['dm_p']:.3f}")
        for name, ws in info["without"].items():
            for w, sc in ws.items():
                if sc and w.startswith("all"):
                    L.append(f"  WITHOUT {name}: RMSE {sc['rmse']:.2f} (ratio {sc['rel_rmse']:.2f}), R2 {sc['oos_r2']:.2f}")
                elif sc and w.startswith("exclu"):
                    L.append(f"  WITHOUT {name}, excluding pandemic: RMSE {sc['rmse']:.2f} (ratio {sc['rel_rmse']:.2f}), R2 {sc['oos_r2']:.2f}")
        L.append("  average weight by input: " + ", ".join(f"{k} {v}" for k, v in info["mean_weights"].items()))
        L.append("  latest scored quarters (quarter, actual, model, benchmark):")
        L += [f"    {q}  actual {a:5.2f}  model {m:5.2f}  benchmark {b:5.2f}" for q, a, m, b in info["recent"]]
        L.append("")
    L.append("===== LIVE ESTIMATES (q/q %, with 80% range from recent out-of-sample errors, pandemic quarters excluded)")
    for h, r in res["live"].items():
        L.append(f"  {h}: {r['target']}  {r['point']:.2f}%  (range {r['lo80']:.2f} to {r['hi80']:.2f}, from {r['n_errors']} errors; as-of {r['off_days']} days vs quarter end)")
        L.append("     weights: " + ", ".join(f"{k} {v}" for k, v in r["weights"].items()))
    return "\n".join(L)

def main():
    today = pd.Timestamp.today().normalize()
    g, ident = load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n: raw for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    res = run_models(g, panel, specs, today)
    out = pathlib.Path("docs/data"); out.mkdir(parents=True, exist_ok=True)
    t = text(res, ident); (out / "nowcast_backtest_report.txt").write_text(t); print(t)
    (out / "nowcast_live.json").write_text(json.dumps({"today": res["today"], "inputs": res["inputs"], "live": res["live"],
        "scores": {h: res["horizons"][h][0]["scores"] for h in HORIZONS}}, default=float, indent=1))

if __name__ == "__main__":
    main()
