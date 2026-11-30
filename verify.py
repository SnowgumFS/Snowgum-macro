"""Integrity checks. Any failed critical check stops publication; the last good file stays live."""
import io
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
    df = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").content))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.PeriodIndex(pd.to_datetime(df.iloc[:, 0]), freq="M")
    return s.dropna()

def check_sahm_vs_fred(tol=0.15, months=60):
    """Our Sahm code must reproduce the Fed's published US series. Picks the window convention that matches."""
    u, ref = _fred("UNRATE"), _fred("SAHMREALTIME")
    best = None
    for inc in (True, False):
        mine = sahm(u, include_current=inc)["sahm"]
        c = mine.index.intersection(ref.index)[-months:]
        err = (mine[c] - ref[c]).abs().max()
        if best is None or err < best[1]:
            best = (inc, err)
    return _res("Sahm code reproduces FRED SAHMREALTIME", best[1] <= tol,
                f"include_current={best[0]}, max abs difference {best[1]:.3f} over {months} months (tolerance {tol}; real-time vs revised data explains small gaps)"), best[0]
