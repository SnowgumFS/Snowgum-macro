"""How the published GDP estimate has moved. docs/data/estimate_history.json holds one row per day and quarter: the last estimate the page showed
that day. It was recovered from this repository's own history of published files (python -m pipeline.history --recover) and each refresh adds to it.

Rules. The line starts where the method now in use started: an estimate made by another model is never joined to it, and the last figure from the
earlier method is stated in words instead. Only official releases (config/release_calendar.yaml) are marked, and no move is given a cause."""
import argparse, json, pathlib, subprocess
import pandas as pd

FILE = pathlib.Path("docs/data/estimate_history.json")
NAMES = {"labour_force": "Jobs", "cpi": "Inflation", "gdp": "GDP"}

def rows_of(G, day):
    return [{"date": str(pd.Timestamp(day).date()), "quarter": x["target"], "point": round(x["point"], 2), "lo": x.get("lo"), "hi": x.get("hi"), "model": x["model"], "inputs": "blended" if G.get("source") == "blended" else "public"}
            for x in (G.get("horizons") or {}).values()]

def add(hist, new):
    """One row per day and quarter: a later refresh on the same day replaces the earlier one. Other days are never touched."""
    keys = {(r["date"], r["quarter"]) for r in new}
    return sorted([r for r in hist if (r["date"], r["quarter"]) not in keys] + new, key=lambda r: (r["quarter"], r["date"]))

def view(hist, quarter, cal, today, seen=None):
    """What the chart needs for one quarter. seen: the latest period of each release that has reached our data (plain.markers), so that a release
    due later today is not marked before it is out."""
    R = [r for r in hist if r["quarter"] == quarter]
    if not R: return None
    i = len(R) - 1
    while i > 0 and R[i - 1]["model"] == R[-1]["model"]: i -= 1
    line, t0, t1 = R[i:], pd.Timestamp(R[i]["date"]), pd.Timestamp(today)
    ev = {}
    for k, n in NAMES.items():
        for p, d in (cal.get(k) or {}).items():
            if pd.Timestamp(d) < t1 or str(p) <= str((seen or {}).get(k) or ""): ev.setdefault(pd.Timestamp(d), []).append(n)
    for d in cal.get("rba_decisions") or []:
        if pd.Timestamp(d) < t1 or str(pd.Timestamp(d).date()) <= str((seen or {}).get("rba") or ""): ev.setdefault(pd.Timestamp(d), []).append("RBA")
    return {"quarter": quarter, "rows": [[r["date"], r["point"], r["lo"], r["hi"]] for r in line], "public_days": [r["date"] for r in line if r["inputs"] != "blended"],
            "releases": [{"date": str(d.date()), "label": " and ".join(v)} for d, v in sorted(ev.items()) if t0 <= d <= t1],
            "before": {"date": R[i - 1]["date"], "point": R[i - 1]["point"]} if i else None}

def update(G, cal, today, path=None, seen=None):
    """The daily build's one call: record today's estimates and attach the chart data for the current quarter."""
    f = pathlib.Path(path or FILE); hist = json.loads(f.read_text()) if f.exists() else []
    if G.get("status") != "ok": return G
    hist = add(hist, rows_of(G, today)); f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("[\n" + ",\n".join(json.dumps(r) for r in hist) + "\n]\n")
    now = (G.get("horizons") or {}).get("now")
    if now: G["history"] = view(hist, now["target"], cal, today, seen)
    return G

def recover(path=FILE, src="docs/data/dashboard.json"):
    """Rebuild the file from every version of the published data file in this repository's history."""
    sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout; hist = []
    for line in reversed(sh("git", "log", "--format=%h %cI", "--", src).splitlines()):
        c, t = line.split(); G = json.loads(sh("git", "show", f"{c}:{src}")).get("gdp") or {}
        if G.get("status") == "ok": hist = add(hist, rows_of(G, pd.Timestamp(t).tz_convert("Australia/Sydney").tz_localize(None)))
    pathlib.Path(path).write_text("[\n" + ",\n".join(json.dumps(r) for r in hist) + "\n]\n"); return hist

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recover", action="store_true"); a = ap.parse_args()
    if a.recover: print(len(recover()), "rows")
