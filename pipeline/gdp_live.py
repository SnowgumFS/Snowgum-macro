"""Daily GDP nowcast for the dashboard. Fast path: no backtest here.

The weekly `nowcast-backtest` workflow writes docs/data/nowcast_backtest.json (per-quarter out-of-sample results for every model).
Each day this module:
  1. picks the HEADLINE model per horizon by a fixed rule: the lowest out-of-sample RMSE, pandemic quarters excluded, among the
     candidate models (benchmarks excluded) in the latest backtest. The choice and its score against the trend benchmark are published,
     including whether the difference is statistically meaningful (Diebold-Mariano p < 0.10);
  2. runs that model live for the calendar's previous (if unpublished), current and next quarters, on the data's actual ragged edge:
     every release published by today is used the day it lands, with no release-date assumption (nowcast.quarter_features_live);
  3. runs the trend benchmark alongside, so the reader can always see how far the model leans away from trend;
  4. attaches an 80% range from the model's own recent backtest errors;
  5. once the ABS has published a quarter, shows the print next to the last estimate made before it (from the vintage archive).
Public inputs only: survey values stay in the private repository and never reach this file."""
import json, pathlib
import numpy as np, pandas as pd
from . import nowcast, nowcast_run as R

BACKTEST = pathlib.Path("docs/data/nowcast_backtest.json")
VINTAGES = (pathlib.Path("archive/nowcast_vintages"), pathlib.Path("archive/gdp_daily"))   # weekly backtest-run vintages and the daily record
CANDIDATES = [v for v in R.VARIANTS if v not in R.BENCHMARKS]
SIG = 0.10
MAX_BACKTEST_AGE = 45            # days; an older backtest still drives the choice but is flagged

def xq(p): return p.year + (p.quarter - 1) / 4

def headline(blob, h, candidates=CANDIDATES, min_n=40):
    best = None
    for v in candidates:
        sc = blob.get("scores", {}).get(v, {}).get(h)
        if sc and sc["n"] >= min_n and (best is None or sc["rmse"] < best[1]["rmse"]):
            best = (v, sc)
    return best

def errors(blob, v, h, n=40):
    rows = [(pd.Period(q, "Q"), a - m) for q, a, m in blob["variants"].get(v, {}).get(h, [])]
    e = pd.Series({q: x for q, x in rows}).sort_index()
    ex = e[(e.index < R.COVID[0]) | (e.index > R.COVID[1])]
    return (ex if len(ex) >= 20 else e).tail(n)

def last_preprint(g, model, vint=VINTAGES, release_lag=nowcast.GDP_LAG):
    """The estimate for the latest published quarter made BEFORE it was published (the vintage closest to, and before, the release)."""
    q = g.index[-1]
    cutoff = (q.end_time.normalize() + pd.Timedelta(days=release_lag)).date()
    best = None
    dirs = [vint] if isinstance(vint, (str, pathlib.Path)) else list(vint)
    files = sorted((f for d in dirs for f in pathlib.Path(d).glob("*.json")), key=lambda f: f.stem)
    for f in files:
        try:
            d = pd.Timestamp(f.stem).date()
            if d >= cutoff: continue
            j = json.loads(f.read_text())
            lv = j.get("live", {})
            for m in [model] + [k for k in lv if k != model]:      # the headline model may have changed since the vintage was made
                x = lv.get(m, {}).get("prev")
                if x and x.get("target") == str(q): best = (str(d), x["point"], m); break
        except Exception:
            continue
    if best is None: return None
    return {"quarter": str(q), "published": round(float(g[q]), 2), "estimate": round(best[1], 2), "error": round(best[1] - float(g[q]), 2),
            "vintage": best[0], "model": best[2]}

def info_scale(blob, off, h):
    """How much wider (or narrower) the error is at today's distance from the quarter end than at the horizon's backtest date,
    read off the accuracy-by-date profile (error against days relative to quarter end). 1.0 when no profile is available."""
    prof = next((p for p in blob.get("profile", {}).values() if p), None)
    if not prof: return 1.0
    at = lambda d: min(prof, key=lambda r: abs(r[0] - d))[1]
    base = at(nowcast.ASOF[h])
    return float(at(off) / base) if base else 1.0

def trend_errors(blob, h):
    rows = blob.get("variants", {}).get("trend_only", {}).get(h, [])
    return pd.Series({pd.Period(q, "Q"): a - m for q, a, m in rows}, dtype=float) if rows else None

def run_live(g, panel, specs, today, model, h, t, back, targets=None, blob=None):
    opt = R.VARIANTS[model]; blob = blob or {}
    coef = blob.get("components_adj" if opt.get("adjust") else "components", {}).get(h, {}).get("coef")
    return R._live(g, panel, specs, t, today, back, opt, targets, coef, trend_errors(blob, h))

def component_view(g, panel, specs, today, blob, tq, targets):
    """What each quarter's hard data say about each part of spending, beside the value implied by the aggregate estimate, with each
    component's own track record (its bridge's error against the implied value's error, previous-quarter backtest, pandemic excluded)
    and how much of its news has historically passed through to total GDP. Shown whatever the headline model is."""
    comp = blob.get("components") or {}
    if not targets or not comp:
        return None
    diag = {r["component"]: r for r in comp.get("prev", {}).get("diagnostics", [])}
    view = {"track_record": {c: {"rmse_hard": round(r["rmse_bridge"], 2), "rmse_implied": round(r["rmse_implied"], 2), "n": r["n"],
                                   "better": r["rmse_bridge"] < r["rmse_implied"]} for c, r in diag.items()}, "quarters": {}}
    for h, (t, back) in tq.items():
        if h == "next": continue                                       # nothing is out for the next quarter yet
        r = R._live(g, panel, specs, t, today, back, R.VARIANTS["components"], targets, comp.get(h, {}).get("coef"))
        if not r: continue
        coef = comp.get(h, {}).get("coef", {})
        view["quarters"][h] = {"target": str(t), "rows": [{"component": c, "implied": round(d["implied"], 2),
                               "hard": None if d["hard"] is None else round(d["hard"], 2), "pass_through": round(coef.get(c, 0.0), 2),
                               "effect": round(r["weights"].get(c, 0.0), 2)} for c, d in r["detail"].items() if not c.startswith("_")]}
    return view

def build(g, panel, specs, today, blob=None, vint=VINTAGES, targets=None):
    blob = blob if blob is not None else json.loads(BACKTEST.read_text())
    tq = R.live_targets(g.index[-1], today)
    age = (pd.Timestamp(today) - pd.Timestamp(blob["today"])).days
    out = {"status": "ok", "as_of": str(pd.Timestamp(today).date()), "backtest_date": blob["today"], "backtest_age_days": age,
           "backtest_stale": age > MAX_BACKTEST_AGE, "rule": "Headline model per horizon = lowest out-of-sample RMSE (pandemic quarters "
           "excluded) in the latest backtest; the trend benchmark is shown alongside.", "horizons": {}, "inputs": sorted(panel)}
    live_pts, trend_pts = {}, {}
    for h, (t, back) in tq.items():
        hb = headline(blob, h, [c for c in CANDIDATES if targets or not R.VARIANTS[c].get("components")])
        if hb is None: continue
        v, sc = hb
        r = run_live(g, panel, specs, today, v, h, t, back, targets, blob)
        tr = run_live(g, panel, specs, today, "trend_only", h, t, back)
        if r is None: continue
        e = errors(blob, v, h) * info_scale(blob, r["off"], h)     # errors from the backtest, rescaled to today's point in the quarter
        lo, hi = (float(r["point"] + e.quantile(0.1)), float(r["point"] + e.quantile(0.9))) if len(e) >= 12 else (None, None)
        beats = sc["ratio"] is not None and sc["ratio"] < 1 and sc["dm_p"] is not None and sc["dm_p"] < SIG
        out["horizons"][h] = {"target": str(t), "model": v, "point": round(r["point"], 2), "lo80": None if lo is None else round(lo, 2),
                              "hi80": None if hi is None else round(hi, 2), "trend": None if tr is None else round(tr["point"], 2),
                              "components": {k: round(float(x), 2) for k, x in r["weights"].items()} if R.VARIANTS[v].get("components") else None,
                              "component_sources": r.get("sources"), "adjustment": r.get("adjustment"),
                              "as_of_days": r["off"], "weights": {k: round(float(w), 3) for k, w in sorted(r["weights"].items(), key=lambda kv: -kv[1])[:8]},
                              "score": sc, "beats_trend": bool(beats)}
        live_pts[t] = r["point"]
    # the day's record, in the vintage-file shape, so the estimate made before each GDP release can be scored later
    out["vintage"] = {"today": out["as_of"], "live": {}}
    for h, x in out["horizons"].items():
        out["vintage"]["live"].setdefault(x["model"], {})[h] = {"target": x["target"], "point": x["point"]}
    L = {h: {"target": x["target"], "point": x["point"]} for h, x in out["horizons"].items()}
    R.add_yoy(g, L)
    for h, x in L.items(): out["horizons"][h]["yoy"] = x["yoy"]
    if "prev" not in tq:
        hp = headline(blob, "prev")
        out["last_print"] = last_preprint(g, hp[0], vint) if hp else None
    out["component_view"] = component_view(g, panel, specs, today, blob, tq, targets)
    # chart data, in the shape the dashboard template already draws
    act = [[round(xq(q), 4), round(float(v), 2)] for q, v in g.items() if q >= pd.Period("1995Q1", "Q")]
    models, proj = {}, {}
    for h in R.HORIZONS:
        mv = out["horizons"][h]["model"] if h in out["horizons"] else (headline(blob, h) or [None])[0]
        if mv: models[h] = [[round(xq(pd.Period(q, "Q")), 4), round(m, 2)] for q, a, m in blob["variants"][mv][h]]
        if h in out["horizons"]:
            x = out["horizons"][h]
            if x["lo80"] is not None:
                proj[h] = {"x": round(xq(pd.Period(x["target"], "Q")), 4), "y": x["point"], "lo": x["lo80"], "hi": x["hi80"]}
    out["backtest"] = {"actual": act, "models": models, "proj": proj,
                       "basis": "ABS GDP, chain volume, seasonally adjusted, q/q %. Model lines are out-of-sample estimates made with data available at each "
                                "horizon's as-of date (current GDP vintage); headline model per horizon as stated"}
    return out

def daily(g, today):
    """Entry point for the daily build. Never raises: a failure here must not stop the Taylor and Sahm indicators publishing."""
    import yaml
    from . import inputs
    try:
        if not BACKTEST.exists():
            return {"status": "awaiting_backtest", "reason": "Run the nowcast-backtest workflow once to produce docs/data/nowcast_backtest.json."}
        panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
        use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
        dropped = sorted(n for n, i, raw, s, sp, err in rows if n not in use)
        try:
            from . import component_model
            targets = component_model.load_targets()
        except Exception:
            targets = None                                   # the component model is then simply not a candidate today
        out = build(g, {k: v for k, v in panel.items() if k in use}, specs, today, targets=targets)
        out["inputs_not_used_today"] = dropped
        d = VINTAGES[1]; d.mkdir(parents=True, exist_ok=True)
        (d / f"{pd.Timestamp(today).date()}.json").write_text(json.dumps(out["vintage"], default=float))   # never overwritten by a later day
        return out
    except Exception as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
