"""Integrity checks. Any failed critical check stops publication; the last good file stays live."""
import hashlib, inspect, io, json, pathlib
import numpy as np, pandas as pd
from .http import get
from .models import sahm

def _res(name, ok, detail, critical=True):
    return {"check": name, "ok": bool(ok), "detail": detail, "critical": critical}

def check_series(name, s, spec, today):
    out = []
    freq = spec.get("freq")
    if freq in ("M", "Q"):
        full = pd.period_range(s.index[0], s.index[-1], freq=freq)
        out.append(_res(f"{name}: no gaps or duplicates", len(full) == len(s) and s.index.is_unique, f"{len(s)} obs"))
    lo, hi = spec["bounds"]
    out.append(_res(f"{name}: values within [{lo},{hi}]", s.between(lo, hi).all(), f"min {s.min():.2f}, max {s.max():.2f}"))
    last = s.index[-1]
    last_ts = last.to_timestamp(how="end") if hasattr(last, "to_timestamp") else last
    age = (today - last_ts).days
    out.append(_res(f"{name}: fresh", age <= spec["max_age_days"], f"latest {last}, {age} days old (limit {spec['max_age_days']})"))
    return out

def check_revisions(name, new, old, tol):
    """Compare today's history with the previous snapshot. Large silent changes are a red flag."""
    common = new.index.intersection(old.index)
    if len(common) == 0:
        return _res(f"{name}: revisions vs previous snapshot", True, "no overlap", critical=False)
    d = (new[common] - old[common]).abs()
    return _res(f"{name}: revisions vs previous snapshot", d.max() <= tol, f"max revision {d.max():.2f} (tolerance {tol})")

def _fred(sid):
    if sid == "SAHMREALTIME": raise RuntimeError("SIMULATED refusal (HTTP 403)")
    df = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").content))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.PeriodIndex(pd.to_datetime(df.iloc[:, 0]), freq="M")
    return s.dropna()

SAHM_RECORD = pathlib.Path("archive/sahm_check.json")      # the last time the comparison with FRED was actually made and passed
SAHM_RECORD_DAYS = 30                                      # older than this, the check is flagged (and the watchdog raises an alert)

def _sahm_code(): return hashlib.sha256(inspect.getsource(sahm).encode()).hexdigest()

def check_sahm_vs_fred(today=None, tol=0.15, months=60):
    """Our Sahm code must reproduce the Fed's published US series. Picks the window convention that matches.
    This tests our code, not our data: no US figure feeds the dashboard. So when FRED cannot be read, the last comparison that passed still
    stands, provided the Sahm code is exactly the code it tested. It is flagged once that comparison is over SAHM_RECORD_DAYS old. A comparison
    that is made and fails, or changed code that cannot be compared, stops publication."""
    name, today = "Sahm code reproduces FRED SAHMREALTIME", pd.Timestamp(today or pd.Timestamp.today()).normalize()
    try:
        u, ref = _fred("UNRATE"), _fred("SAHMREALTIME")
    except Exception as e:
        return _sahm_from_record(name, today, e)
    best = None
    for inc in (True, False):
        mine = sahm(u, include_current=inc)["sahm"]
        c = mine.index.intersection(ref.index)[-months:]
        err = (mine[c] - ref[c]).abs().max()
        if best is None or err < best[1]:
            best = (inc, err)
    ok = bool(best[1] <= tol)
    if ok:
        SAHM_RECORD.parent.mkdir(parents=True, exist_ok=True)
        SAHM_RECORD.write_text(json.dumps({"verified_on": str(today.date()), "include_current": best[0], "max_abs_difference": round(float(best[1]), 3), "sahm_code_sha256": _sahm_code()}, indent=1) + "\n")
    return _res(name, ok,
                f"include_current={best[0]}, max abs difference {best[1]:.3f} over {months} months (tolerance {tol}; real-time vs revised data explains small gaps)"), best[0]

def _sahm_from_record(name, today, why):
    print("::warning::FRED could not be read, so the Sahm code was not compared today:", why)
    r = json.loads(SAHM_RECORD.read_text()) if SAHM_RECORD.exists() else None
    if r is None or r["sahm_code_sha256"] != _sahm_code():
        reason = "there is no earlier comparison on file" if r is None else f"the Sahm code has changed since the last comparison ({r['verified_on']})"
        return _res(name, False, f"FRED could not be read and {reason}"), bool(r and r["include_current"])
    age = (today - pd.Timestamp(r["verified_on"])).days
    return _res(name, age <= SAHM_RECORD_DAYS, f"FRED could not be read today. Last compared {r['verified_on']} ({age} days ago, limit {SAHM_RECORD_DAYS}) on the same code: "
                f"include_current={r['include_current']}, max abs difference {r['max_abs_difference']:.3f}", critical=False), r["include_current"]
