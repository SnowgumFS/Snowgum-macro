"""The official pre-release GDP estimate and the running scoreboard.

RULE. The official estimate for a quarter is the last one made on the day before the ABS publishes that quarter's GDP, after that day's
11:30 am releases. If no run succeeded then, the last estimate made on the release morning before 11:30 am is used and marked as such.
One file per quarter in archive/gdp_official/. Once the ABS figure is out the file is settled with the FIRST published figure and never
changed again, so later ABS revisions and later models cannot flatter the record.

Release dates come from config/release_calendar.yaml. A quarter with no date there gets no official estimate (pipeline/watchdog.py warns)."""
import json, pathlib
import pandas as pd, yaml

DIR = pathlib.Path("archive/gdp_official")
TZ, AT = "Australia/Sydney", pd.Timedelta(hours=11, minutes=30)          # the ABS releases at 11:30 am Canberra time
FEW = 8                                                                    # fewer settled quarters than this is called too few to judge

def stamp(x):
    t = pd.Timestamp(x)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)

def release(cal, q):
    d = (cal.get("gdp") or {}).get(str(q))
    return None if d is None else (pd.Timestamp(d) + AT).tz_localize(TZ)

def window(made, rel):
    """'final': the day before the release, after 11:30 am. 'morning': release day before 11:30 am. None: any other time."""
    made = stamp(made); eve = rel.normalize() - pd.Timedelta(days=1)
    if made >= rel: return None
    if made.date() == rel.date(): return "morning"
    return "final" if made.date() == eve.date() and made.tz_localize(None) >= made.tz_localize(None).normalize() + AT else None

def save(G, cal, root=None):
    """Called after every refresh. Writes the estimate only inside the window above. Returns the record written, or None."""
    root = pathlib.Path(root or DIR); x = (G.get("horizons") or {}).get("prev"); made = G.get("run_at")
    if not x or not made: return None
    rel = release(cal, x["target"])
    if rel is None: return None
    kind = window(made, rel); f = root / f"{x['target']}.json"; old = json.loads(f.read_text()) if f.exists() else None
    if kind is None or (old and (old.get("published") is not None or (old["made"] == "final" and kind == "morning") or (old["made"] == kind and stamp(old["run_at"]) >= stamp(made)))): return None
    rec = {"quarter": x["target"], "estimate": x["point"], "trend": x.get("trend"), "model": x["model"], "made": kind, "run_at": stamp(made).isoformat(timespec="minutes"),
           "release": rel.isoformat(timespec="minutes"), "inputs": "blended" if G.get("source") == "blended" else "public only", "published": None}
    root.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(rec, indent=1) + "\n"); return rec

def settle(g, root=None, level=None, today=None):
    """Fill in the first published figure for any quarter now out. A settled record is never touched again."""
    root = pathlib.Path(root or DIR); done = []
    for f in sorted(root.glob("*.json")):
        r = json.loads(f.read_text()); q = pd.Period(r["quarter"], "Q")
        if r.get("published") is not None or q not in g.index: continue
        r["published"] = round(float(g[q]), 2); r["settled"] = str(pd.Timestamp(today or pd.Timestamp.now(tz=TZ)).date())
        if level is not None and q in level.index and q - 1 in level.index: r["published_unrounded"] = round((float(level[q]) / float(level[q - 1]) - 1) * 100, 2)
        f.write_text(json.dumps(r, indent=1) + "\n"); done.append(r["quarter"])
    return done

def exact(r):
    """First-published growth worked out from the ABS dollar figures, to 0.01 points. Used only if it agrees with the published figure, which the ABS
    rounds to 0.1; otherwise None, and the published figure is used."""
    p, x = r.get("published"), r.get("published_unrounded")
    return x if p is not None and x is not None and abs(x - p) <= 0.0501 else None

def scoreboard(root=None, current=None):
    """Every official estimate beside the ABS figure and trend, newest first, with average misses once any quarter is settled."""
    rows = [json.loads(f.read_text()) for f in sorted(pathlib.Path(root or DIR).glob("*.json"), reverse=True)]
    if not rows: return None
    out = []
    for r in rows:
        p, n, x = r.get("published"), r.get("note"), exact(r); ref = p if x is None else x      # misses are measured against the figure before rounding
        miss = lambda v: None if ref is None or v is None else round(abs(v - ref), 2)
        a, b = miss(r["estimate"]), miss(r.get("trend"))
        if n is None and current and r["model"] != current: n = "Made by a different method from today’s headline."
        out.append({"quarter": r["quarter"], "estimate": r["estimate"], "trend": r.get("trend"), "published": p, "published_exact": x, "miss": a, "trend_miss": b,
                    "counts": r.get("counts", True), "closer": None if a is None or b is None else "estimate" if a < b else "trend" if b < a else "equal", "made": r["run_at"][:10], "timing": r["made"], "note": n})
    s = [r for r in out if r["closer"] and r["counts"]]                       # a record marked counts: false is shown but not averaged
    return {"rows": out, "settled": len(s), "enough": len(s) >= FEW, "mean_miss": round(sum(r["miss"] for r in s) / len(s), 2) if s else None,
            "mean_trend_miss": round(sum(r["trend_miss"] for r in s) / len(s), 2) if s else None}

def waiting(g, root=None):
    R = [json.loads(f.read_text()) for f in pathlib.Path(root or DIR).glob("*.json")]
    return any(r.get("published") is None and pd.Period(r["quarter"], "Q") in g.index for r in R)

def update(G, g, today, cal=None, root=None, level=None):
    """The daily build's one call: save, settle, and attach the scoreboard to the published GDP block."""
    from . import plain
    if level is None and waiting(g, root):                                      # the growth rate before rounding, kept beside the published one
        try:
            from . import component_model; level = component_model.gdp_level().dropna()
        except Exception as e: print("unrounded growth not available:", e)
    cal = cal or yaml.safe_load(open(plain.CALENDAR)); rec = save(G, cal, root); done = settle(g, root, level, today)
    if rec: print("official pre-release estimate saved:", rec["quarter"], rec["estimate"], rec["made"])
    if done: print("scoreboard settled:", ", ".join(done))
    H = G.get("horizons") or {}; G["scoreboard"] = scoreboard(root, (H.get("now") or {}).get("model")); return G
