"""Daily GDP nowcast for the dashboard. Fast path: no backtest here.

The weekly `nowcast-backtest` workflow writes docs/data/nowcast_backtest.json (per-quarter out-of-sample results for every model).
Each day this module:
  1. picks the HEADLINE model per horizon by a fixed rule: the lowest out-of-sample RMSE, pandemic quarters excluded, among the
     candidate models (benchmarks excluded) in the latest backtest. The choice and its score against the trend benchmark are published,
     including whether the difference is statistically meaningful (Diebold-Mariano p < 0.10). One exception, for a quarter that has
     ended: the model that tracked it stays unless the newcomer beats it by more than luck would give (steady() below);
  2. runs that model live for the calendar's previous (if unpublished), current and next quarters, on the data's actual ragged edge:
     every release published by today is used the day it lands, with no release-date assumption (nowcast.quarter_features_live);
  3. runs the trend benchmark alongside, so the reader can always see how far the model leans away from trend;
  4. attaches a 68% range (the central 68% of the model's own recent backtest errors: the empirical counterpart of +/- one
     standard deviation, owner's choice 3 Dec 2026; RANGE below);
  5. once the ABS has published a quarter, shows the print next to the last estimate made before it (from the vintage archive).
Public inputs only: survey values stay in the private repository and never reach this file."""
import json, pathlib
import numpy as np, pandas as pd
from . import nowcast, nowcast_run as R, official

BACKTEST = pathlib.Path("docs/data/nowcast_backtest.json")
VINTAGES = (pathlib.Path("archive/nowcast_vintages"), pathlib.Path("archive/gdp_daily"))   # weekly backtest-run vintages and the daily record
CANDIDATES = [v for v in R.VARIANTS if v not in R.BENCHMARKS]
SIG = 0.10
MAX_BACKTEST_AGE = 45            # days; an older backtest still drives the choice but is flagged
RANGE = 0.68                     # coverage of the published range: 16th to 84th percentile of errors (about +/- 1 sd)
Q_LO, Q_HI = (1 - RANGE) / 2, 1 - (1 - RANGE) / 2

def now_sydney(): return pd.Timestamp.now(tz="Australia/Sydney").isoformat(timespec="minutes")

SURVEY_GROUPS = {"business", "pmi", "consumer"}
WEAK = -1.0                      # the survey index at or below this counts as unusually weak (set 8 December 2026)

def weak_surveys(r, g, panel, specs, t, back, h, blob):
    """True or False, or None if it cannot be told. The index itself is never published; only this flag is. Models that do not use the index
    are covered too, because the risk belongs to the quarter, not to the model."""
    from . import adjustment as AJ
    ind = AJ.load_cfg()["indicators"]
    if not any(ind[k]["group"] in SURVEY_GROUPS for k in panel if k in ind): return None      # public fallback: no surveys in it, so say nothing about them
    D = (r.get("adjustment") or {}).get("D")
    if D is None:
        try: D = (R._live_adjustment(g, panel, specs, t, back, trend_errors(blob, h)) or {}).get("D")
        except Exception as e: print("survey weakness not assessed:", h, type(e).__name__)
    return None if D is None or D != D else bool(D <= WEAK)

def index_history(panel, specs, t=None, back=0, h=None):
    """The diffusion index by quarter: on today's ragged edge for target t, or on the fixed calendar of horizon h."""
    from . import adjustment as AJ
    cfg = AJ.load_cfg(); dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}; sp = {k: specs[k] for k in dp}
    X = nowcast.quarter_features(dp, sp, h) if h else nowcast.quarter_features_live(dp, sp, t, back)
    return AJ.diffusion(X, cfg, R.COVID)[0]

def fall_odds(g, panel, specs, tq):
    """({horizon: odds}, track record). Only with the private surveys in the panel, because that is what was tested; the record is re-scored every time and
    the odds are withheld for a horizon that no longer passes. Extras: a fault leaves them out."""
    from . import adjustment as AJ, risk
    ind = AJ.load_cfg()["indicators"]
    if not any(ind[k]["group"] in SURVEY_GROUPS for k in panel if k in ind): return {}, None
    odds, rec = {}, {}
    for h, (t, back) in tq.items():
        if h not in risk.LIVE: continue
        try:
            rec[h] = risk.record(index_history(panel, specs, h=h), g, h); x = risk.live_odds(index_history(panel, specs, t, back), g, t)
            print(f"odds of a fall, {h} {t}: record ok {rec[h]['ok']}, skill {rec[h].get('brier_skill')}, area {rec[h].get('auc')}, held out {rec[h].get('held_out')}")
            if x and rec[h]["ok"]: odds[h] = {**x, "since": risk.last_as_high(rec[h]["rows"], x["pct"], t) if x["pct"] >= risk.HIGH else None}
        except Exception as e: print("::warning::odds of a fall not worked out:", h, type(e).__name__, e)
    return odds, rec.get("now")

SURVEY_SPLIT = (("labour", "housing_credit"), ("business", "pmi", "consumer"))
def drivers(trend, a):
    """The estimate as a sum: usual growth, what official jobs, housing and credit data add, and what surveys add. Surveys are always pooled across at least two
    publishers, or nothing is split. The official part can be worked out from public data, so the split says no more about the surveys than the total does."""
    if trend is None or not a or a.get("D") is None or not a.get("groups"): return None
    G = {k: v for k, v in a["groups"].items() if v is not None}; adj = float(a.get("applied", a["adj"]))
    if sum(k in G for k in SURVEY_SPLIT[1]) < 2 or not G: return None
    D = sum(G.values()) / len(G); per = adj / D if abs(D) > 0.05 else (a.get("beta") or 0.0)
    off = round(sum(G[k] for k in SURVEY_SPLIT[0] if k in G) / len(G) * per, 2); tot = round(round(trend + adj, 2) - round(trend, 2), 2)
    return {"trend": round(trend, 2), "official": off + 0.0, "surveys": round(tot - off, 2) + 0.0}

def xq(p): return p.year + (p.quarter - 1) / 4

def headline(blob, h, candidates=CANDIDATES, min_n=40):
    best = None
    for v in candidates:
        sc = blob.get("scores", {}).get(v, {}).get(h)
        if sc and sc["n"] >= min_n and (best is None or sc["rmse"] < best[1]["rmse"]):
            best = (v, sc)
    return best

CONTINUITY = True                # owner's decision, 27 December 2026 (replaces keeping the blend, 16 December). False: lowest past error only, as before
def steady(blob, best, h, candidates=CANDIDATES):
    """Continuity rule (built and tested on 22 December 2026, switched on 27 December 2026). When a quarter ends, 'prev' takes over from 'now' and may use another model, so the
    estimate can step with no news. With the rule on, the model already tracking the quarter stays unless the newcomer beats it by more than luck would give
    (Diebold-Mariano p below 0.10 on the same quarters). best: (model, score) as headline() returns it; candidates: the models that
    can run on today's data."""
    inc = headline(blob, "now", candidates)
    if not CONTINUITY or h != "prev" or best is None or inc is None or inc[0] == best[0]: return best
    sc = blob.get("scores", {}).get(inc[0], {}).get("prev"); a, b = (errors(blob, m, "prev", 10 ** 6) for m in (best[0], inc[0])); q = a.index.intersection(b.index)
    if sc is None or len(q) < 40: return best
    p = nowcast.dm_test(b[q].values, a[q].values, h=nowcast.DM_H["prev"])[1]; better = float((a[q] ** 2).mean()) < float((b[q] ** 2).mean())
    return best if better and p == p and p < SIG else (inc[0], sc)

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

def official_print(g, root=None):
    """The latest published quarter beside its official pre-release estimate (pipeline/official.py), when one is on file."""
    f = pathlib.Path(root or official.DIR) / f"{g.index[-1]}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); p = float(g.iloc[-1])
    x = official.exact({**r, "published": p}); ref = p if x is None else x
    return {"quarter": r["quarter"], "published": round(p, 2), "published_exact": x, "estimate": r["estimate"], "error": round(r["estimate"] - ref, 2), "vintage": r["run_at"][:10], "model": r["model"]}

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

def build(g, panel, specs, today, blob=None, vint=VINTAGES, targets=None, level=None, round_estimate=False):
    blob = blob if blob is not None else json.loads(BACKTEST.read_text())
    tq = R.live_targets(g.index[-1], today)
    age = (pd.Timestamp(today) - pd.Timestamp(blob["today"])).days
    out = {"status": "ok", "as_of": str(pd.Timestamp(today).date()), "backtest_date": blob["today"], "backtest_age_days": age,
           "backtest_stale": age > MAX_BACKTEST_AGE, "rule": "Headline model per horizon = lowest out-of-sample RMSE (pandemic quarters "
           "excluded) in the latest backtest" + ("; for a quarter that has ended, the model that tracked it stays unless another is better by more than luck "
           "(Diebold-Mariano p below 0.10)" if CONTINUITY else "") + "; the trend benchmark is shown alongside.", "horizons": {}, "inputs": sorted(panel)}
    rec = {}; odds, turning = fall_odds(g, panel, specs, tq)
    for h, (t, back) in tq.items():
        can = [c for c in CANDIDATES if targets or not R.VARIANTS[c].get("components")]
        hb = steady(blob, headline(blob, h, can), h, can)
        if hb is None: continue
        v, sc = hb
        r = run_live(g, panel, specs, today, v, h, t, back, targets, blob)
        tr = run_live(g, panel, specs, today, "trend_only", h, t, back)
        if r is None: continue
        rec[h] = {"model": v, "target": str(t), "point": round(r["point"], 2)}      # the record keeps the model's own estimate
        pa = public_adjustment(r.get("adjustment")) if round_estimate else None
        if pa: r = {**r, "point": r["point"] + pa["adj"] - r["adjustment"].get("applied", r["adjustment"]["adj"])}
        e = errors(blob, v, h) * info_scale(blob, r["off"], h)     # errors from the backtest, rescaled to today's point in the quarter
        lo, hi = (float(r["point"] + e.quantile(Q_LO)), float(r["point"] + e.quantile(Q_HI))) if len(e) >= 12 else (None, None)
        beats = sc["ratio"] is not None and sc["ratio"] < 1 and sc["dm_p"] is not None and sc["dm_p"] < SIG
        out["horizons"][h] = {"target": str(t), "model": v, "point": round(r["point"], 2), "lo": None if lo is None else round(lo, 2),
                              "hi": None if hi is None else round(hi, 2), "range": round(RANGE * 100), "sd": round(float(e.std()), 2) if len(e) >= 12 else None,
                              "trend": None if tr is None else round(tr["point"], 2),
                              "components": {k: round(float(x), 2) for k, x in r["weights"].items()} if R.VARIANTS[v].get("components") else None,
                              "component_sources": r.get("sources"), "adjustment": r.get("adjustment"), "weak_surveys": weak_surveys(r, g, panel, specs, t, back, h, blob),
                              "as_of_days": r["off"], "weights": {k: round(float(w), 3) for k, w in sorted(r["weights"].items(), key=lambda kv: -kv[1])[:8]},
                              "score": sc, "beats_trend": bool(beats)}
        x = out["horizons"][h]
        if h in odds: x["fall_odds"] = {k: odds[h][k] for k in ("pct", "usual", "since")}; rec[h]["fall_odds"] = round(odds[h]["exact"], 3)
        if v == "trend_adj" and tr is not None: x["drivers"] = drivers(tr["point"], r.get("adjustment"))
        if h == "prev":                                     # if a different model takes over once a quarter ends: show what the old one says on the same data, so the step is never read as news
            hn = headline(blob, "now", [c for c in CANDIDATES if targets or not R.VARIANTS[c].get("components")])
            try: o = run_live(g, panel, specs, today, hn[0], h, t, back, targets, blob) if hn and hn[0] != v else None
            except Exception as e: o = None; print("::warning::the earlier method was not run for comparison:", type(e).__name__, e)      # a comparison only: never stops the estimate
            if o is not None: x["handover"] = {"model": hn[0], "point": round(o["point"], 2)}
    # the day's record, in the vintage-file shape, so the estimate made before each GDP release can be scored later
    out["run_at"] = now_sydney()
    out["vintage"] = {"today": out["as_of"], "run_at": out["run_at"], "live": {}}
    for h, x in rec.items():
        out["vintage"]["live"].setdefault(x["model"], {})[h] = {"target": x["target"], "point": x["point"]}
    for h, x in rec.items():
        if "fall_odds" in x: out["vintage"].setdefault("fall_odds", {})[h] = {"target": x["target"], "p": x["fall_odds"]}
    if turning and turning.get("ok"): out["turning"] = turning
    L = {h: {"target": x["target"], "point": x["point"]} for h, x in out["horizons"].items()}
    R.add_yoy(g, L, level)
    for h, x in L.items():
        out["horizons"][h]["yoy"] = x["yoy"]
        if x.get("yoy_basis"): out["horizons"][h]["yoy_basis"] = x["yoy_basis"]
    if "prev" not in tq:
        hp = steady(blob, headline(blob, "prev"), "prev")
        out["last_print"] = official_print(g) or (last_preprint(g, hp[0], vint) if hp else None)
        if out["last_print"] and level is not None:
            q = pd.Period(out["last_print"]["quarter"], "Q")
            if q in level.index and (q - 4) in level.index:
                out["last_print"]["published_yoy"] = round((float(level[q]) / float(level[q - 4]) - 1) * 100, 2)
    out["component_view"] = component_view(g, panel, specs, today, blob, tq, targets)
    # chart data, in the shape the dashboard template already draws
    act = [[round(xq(q), 4), round(float(v), 2)] for q, v in g.items() if q >= pd.Period("1995Q1", "Q")]
    models, proj = {}, {}
    for h in R.HORIZONS:
        mv = out["horizons"][h]["model"] if h in out["horizons"] else (steady(blob, headline(blob, h), h) or [None])[0]
        if mv: models[h] = [[round(xq(pd.Period(q, "Q")), 4), round(m, 2)] for q, a, m in blob["variants"][mv][h]]
        if h in out["horizons"]:
            x = out["horizons"][h]
            if x["lo"] is not None:
                proj[h] = {"x": round(xq(pd.Period(x["target"], "Q")), 4), "y": x["point"], "lo": x["lo"], "hi": x["hi"], "range": x["range"]}
    out["backtest"] = {"actual": act, "models": models, "proj": proj,
                       "basis": "ABS GDP, chain volume, seasonally adjusted, q/q %. Model lines are out-of-sample estimates made with data available at each "
                                "horizon's as-of date (current GDP vintage); headline model per horizon as stated"}
    return out

BLENDED = pathlib.Path("docs/data/gdp_blended.json")
BLENDED_MAX_AGE = 2          # days; an older blended file is ignored and the public-input estimate is used instead
BLENDED_BASIS = ("Public ABS and RBA data blended with private survey indicators (NAB, Westpac-Melbourne Institute, S&P Global flash PMI). "
                 "Survey values are held privately; only the blended estimates are published here.")

# Allow-list for what may leave the private repository: blended estimates and model metadata only, never an input value.
SAFE_TOP = {"status", "as_of", "run_at", "backtest_date", "backtest_age_days", "backtest_stale", "rule", "horizons", "last_print", "component_view", "backtest", "turning"}
SAFE_H = {"target", "model", "point", "lo", "hi", "range", "sd", "trend", "as_of_days", "score", "beats_trend", "yoy", "yoy_basis", "components", "component_sources", "adjustment", "weak_surveys", "fall_odds", "drivers", "handover"}
ADJ_DP = 1                   # the survey adjustment is published to this many decimals (0.1 points of quarterly growth)
ROUND_ESTIMATE = False       # True: the blended estimate itself is built from the ROUNDED adjustment, so trend + adjustment = estimate on the page

def public_adjustment(a):
    """All that is published about the survey and labour adjustment: which way it leans and its total size to 0.1 points. The direction
    is read from the rounded size, so it says nothing more than the size does. Safe to apply twice."""
    if not isinstance(a, dict) or ("D" in a and a["D"] is None): return None
    v = a.get("applied", a.get("adj"))
    if v is None: return None
    v = round(float(v), ADJ_DP) + 0.0                      # + 0.0 turns -0.0 into 0.0
    return {"direction": "leaning weaker" if v < 0 else "leaning stronger" if v > 0 else "neutral", "adj": v}

def public_view(out):
    """Every result goes through this before it reaches a public file, whichever inputs it was built from."""
    for x in (out.get("horizons") or {}).values():
        if "adjustment" in x: x["adjustment"] = public_adjustment(x["adjustment"])
    return out

def sanitize(out):
    """Keep only blended estimates and metadata (allow-list). Input values, input names and weights do not pass, nor the diffusion index,
    its coefficient or any group average: of the adjustment, only what public_adjustment allows."""
    o = {k: v for k, v in out.items() if k in SAFE_TOP}
    o["horizons"] = {h: {k: v for k, v in x.items() if k in SAFE_H} for h, x in (out.get("horizons") or {}).items()}
    o["basis"] = BLENDED_BASIS
    return public_view(o)

def blended(today, path=None, max_age=BLENDED_MAX_AGE):
    """The blended (private-survey) estimate written by the private repository's gdp-blended workflow, if it is fresh."""
    path = BLENDED if path is None else pathlib.Path(path)
    try:
        if not path.exists(): return None
        b = json.loads(path.read_text())
        age = (pd.Timestamp(today) - pd.Timestamp(b.get("as_of"))).days
        if b.get("status") != "ok" or age > max_age or age < 0: return None
        b["source"] = "blended"; b["blended_age_days"] = age
        return public_view(b)
    except Exception:
        return None

def _ana():
    """Component targets and the GDP chain-volume level from one ANA_EXP download; either may be None (never raises)."""
    from . import component_model as CM
    try: df = CM.load_ana()
    except Exception as e:
        print("ANA_EXP not available:", e); return None, None
    try: targets = CM.targets_from(df)
    except Exception as e: print("component targets not available:", e); targets = None
    try: level = CM.gdp_level(df)
    except Exception as e: print("GDP level not available:", e); level = None
    return targets, level

def blended_main(argv=None):
    """Private repository only: build today's estimate with the private survey store blended in, and write the SANITISED result."""
    import argparse, yaml
    from . import inputs, private_inputs, component_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-store", required=True); ap.add_argument("--blob", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--vintages", required=True)
    ap.add_argument("--as-of", default="", help="rehearsal only: pretend today is this date (write the result somewhere private)")
    a = ap.parse_args(argv)
    today = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.today().normalize()
    g, _ = R.load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    p2, s2, r2 = private_inputs.load("config/private_inputs.yaml", a.private_store, today)
    for n, i, raw, s, sp, err in r2:
        if not err and inputs.assess(raw, s, sp, today)[0]:
            panel[n], specs[n] = p2[n], s2[n]
    targets, level = _ana()
    blob = json.loads(pathlib.Path(a.blob).read_text())
    vd = pathlib.Path(a.vintages); vd.mkdir(parents=True, exist_ok=True)
    out = build(g, panel, specs, today, blob=blob, vint=(VINTAGES[0], vd), targets=targets, level=level, round_estimate=ROUND_ESTIMATE)
    (vd / f"{today.date()}.json").write_text(json.dumps(out["vintage"], default=float))      # private record
    clean = sanitize(out)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(clean, default=float, separators=(",", ":")))
    print("blended estimate written:", {h: x.get("point") for h, x in clean["horizons"].items()})

def range_record(G, window=40, start=40, pandemic=(2020.0, 2021.75)):
    """How often ranges made the way the page makes them (central 68% of the previous 40 errors) have held the published figure, replayed
    over the backtest with only the errors known at the time, pandemic quarters left out. {horizon: {share, n}}."""
    B = G.get("backtest") or {}; act = {round(x, 2): y for x, y in B.get("actual", [])}; out = {}
    for h, rows in (B.get("models") or {}).items():
        e = [act[round(x, 2)] - m for x, m in rows if round(x, 2) in act and not pandemic[0] <= x <= pandemic[1]]; hit = []
        for i in range(start, len(e)):
            past = np.array(e[max(0, i - window):i - 1]); hit.append(bool(np.quantile(past, Q_LO) <= e[i] <= np.quantile(past, Q_HI)))      # the latest past error is not yet known
        if len(hit) >= 20: out[h] = {"share": round(float(np.mean(hit)), 2), "n": len(hit)}
    return out

def drop_published(b, g):
    """Between an 11:30 am GDP release and the next blended run, the blended file still carries an estimate for a quarter the ABS has now
    published. It is dropped here, so the page never shows a forecast of a figure that is already out."""
    x = (b.get("horizons") or {}).get("prev")
    if x and pd.Period(x["target"], "Q") == g.index[-1]:
        b["horizons"].pop("prev"); p = float(g.iloc[-1])
        b["last_print"] = official_print(g) or {"quarter": x["target"], "published": round(p, 2), "estimate": x["point"], "error": round(x["point"] - p, 2), "vintage": b["as_of"], "model": x["model"]}
    return b

def daily(g, today):
    """The day's estimate with what is said about it: how its ranges have performed and what each model really uses."""
    G = estimate(g, today)
    if G.get("status") == "ok":
        try:
            from . import describe
            G["range_record"] = range_record(G); G["describe"] = describe.build(G)
        except Exception as e: print("::warning::descriptions of the GDP estimates not generated:", type(e).__name__, e)      # words only: the numbers still publish
    return G

def estimate(g, today):
    """Entry point for the daily build. Never raises: a failure here must not stop the Taylor and Sahm indicators publishing.
    Prefers the blended (private-survey) estimate when the private workflow has delivered a fresh one; otherwise public inputs only."""
    import yaml
    from . import inputs
    b = blended(today)
    if b is not None:
        b = drop_published(b, g)
        d = VINTAGES[1]; d.mkdir(parents=True, exist_ok=True)
        rec = {"today": b["as_of"], "run_at": b.get("run_at"), "source": "blended", "live": {}}
        for h, x in b["horizons"].items():
            rec["live"].setdefault(x["model"], {})[h] = {"target": x["target"], "point": x["point"]}
        (d / f"{pd.Timestamp(today).date()}.json").write_text(json.dumps(rec, default=float))
        return b
    try:
        if not BACKTEST.exists():
            return {"status": "awaiting_backtest", "reason": "Run the nowcast-backtest workflow once to produce docs/data/nowcast_backtest.json."}
        panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
        use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
        dropped = sorted(n for n, i, raw, s, sp, err in rows if n not in use)
        targets, level = _ana()                               # without targets the component model is simply not a candidate today
        out = build(g, {k: v for k, v in panel.items() if k in use}, specs, today, targets=targets, level=level)
        out = public_view(out)
        out["inputs_not_used_today"] = dropped
        out["source"] = "public"
        d = VINTAGES[1]; d.mkdir(parents=True, exist_ok=True)
        (d / f"{pd.Timestamp(today).date()}.json").write_text(json.dumps(out["vintage"], default=float))   # never overwritten by a later day
        return out
    except Exception as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:300]}"}

if __name__ == "__main__":
    blended_main()
