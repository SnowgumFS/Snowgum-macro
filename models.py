"""Taylor Rule, Sahm rule, trigger levels and Australian Sahm calibration. Pure functions, fully unit-tested."""
import itertools
import numpy as np
import pandas as pd

# ---------- Taylor Rule ----------
def taylor(rstar, nairu, pi, u, pit=2.5, okun=2.0, rule="balanced", rho=0.85, cash=None):
    gap = okun * (nairu - u)                      # labour-market proxy for the output gap
    base = rstar + pi + 0.5 * (pi - pit)
    if rule == "taylor":
        return base + 0.5 * gap
    bal = base + gap
    if rule == "balanced":
        return bal
    if rule == "inertial":
        if cash is None:
            raise ValueError("inertial rule needs the current cash rate")
        return rho * cash + (1 - rho) * bal
    raise ValueError(f"unknown rule {rule}")

def taylor_grid(rstars, nairus, **kw):
    return pd.DataFrame({r: {n: taylor(r, n, **kw) for n in nairus} for r in rstars})

# ---------- Sahm rule ----------
def sahm(u, k=3, lb=12, include_current=True):
    """u: complete monthly Series (PeriodIndex 'M'). Reading = k-month average minus its lb-month low."""
    avg = u.rolling(k).mean()
    base = avg if include_current else avg.shift(1)
    low = base.rolling(lb, min_periods=lb).min()
    return pd.DataFrame({"avg": avg, "low": low, "sahm": avg - low}).dropna()

def trigger_level(u, thr, h=1, hi=50.0, **kw):
    """Smallest constant unemployment rate, held for h months, that lifts the Sahm reading to thr by month h."""
    idx = pd.period_range(u.index[-1] + 1, periods=h, freq="M")
    def reading(x):
        return sahm(pd.concat([u, pd.Series(x, index=idx)]), **kw)["sahm"].iloc[-1]
    if reading(0.0) >= thr:
        return 0.0
    if reading(hi) < thr:
        return None
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if reading(mid) < thr else (lo, mid)
    return hi

# ---------- Calibration ----------
def onsets_from_gdp(g):
    """Technical-recession starts (two consecutive negative quarters), derived from data, not typed in."""
    neg = (g < 0).values
    out = []
    for i in range(1, len(g)):
        if neg[i] and neg[i - 1] and not (i >= 2 and neg[i - 2]):
            out.append(g.index[i - 1].asfreq("M", "start"))
    return out

def onsets_from_unemployment(u, surge=1.5, refractory=24):
    """Broader downturn: 3-month average up by `surge` points within a year. Onset is the month of the preceding low."""
    avg = u.rolling(3).mean()
    out, last = [], None
    for i in range(12, len(avg)):
        if avg.iloc[i] - avg.iloc[i - 12:i + 1].min() >= surge:
            t = avg.iloc[i - 12:i + 1].idxmin()
            if last is None or (t - last).n >= refractory:
                out.append(t); last = t
    return out

def alarms(s, thr, refractory=12):
    out, last = [], None
    on = s["sahm"] >= thr
    for t in s.index[1:]:
        if on[t] and not on[t - 1] and (last is None or (t - last).n >= refractory):
            out.append(t); last = t
    return out

def merge_episodes(onsets, window=24):
    """One downturn can show up as both an unemployment surge and a GDP recession a year apart.
    Keep the earliest onset and drop any later one within `window` months of the last one kept."""
    kept = []
    for o in sorted(onsets):
        if not kept or (o - kept[-1]).n > window:
            kept.append(o)
    return kept

def score(al, ons, lead=3, lag=9, end=None):
    """An alarm 'explains' an episode if it fires from `lead` months before to `lag` months after the onset.
    The SAME window decides both a catch and whether an alarm is false.
    `end` is the last data month. An alarm fewer than `lag` months old, or an episode that began fewer than
    `lag` months ago, cannot be judged yet, so it is left out of the false-alarm and missed counts."""
    explained = lambda a, o: -lead <= (a - o).n <= lag
    pending = lambda p: end is not None and (end - p).n < lag
    det = [any(explained(a, o) for a in al) for o in ons]
    missed = sum((not d) and not pending(o) for d, o in zip(det, ons))
    false = sum((not any(explained(a, o) for o in ons)) and not pending(a) for a in al)
    return sum(det), missed, false

def calibrate(u, onsets, ks=(1, 2, 3), lbs=(6, 9, 12, 15, 18), thrs=np.arange(0.3, 1.25, 0.05),
              w_miss=3.0, w_false=1.0, end=None, **kw):
    """Grid-search smoothing, lookback and threshold. Reports the best rule, the near-best threshold range,
    and a leave-one-episode-out test of whether the fitted rule would have caught each held-out episode."""
    grid = []
    for k, lb in itertools.product(ks, lbs):
        s = sahm(u, k, lb, **kw)
        for t in thrs:
            grid.append((k, lb, round(float(t), 2), alarms(s, t)))
    def loss(al, ons):
        _, m, f = score(al, ons, end=end)
        return w_miss * m + w_false * f
    rows = []
    for k, lb, t, al in grid:
        h, m, f = score(al, onsets, end=end)
        rows.append(dict(k=k, lb=lb, thr=t, hits=h, misses=m, false=f, loss=w_miss * m + w_false * f))
    res = pd.DataFrame(rows)
    ties = res[res["loss"] == res["loss"].min()].sort_values(["k", "lb", "thr"])
    best = ties.iloc[len(ties) // 2]        # median of tied thresholds, not the lowest by accident of ordering
    same = res[(res["k"] == best["k"]) & (res["lb"] == best["lb"])]   # range only within the SAME definition
    near = same[same["loss"] <= best["loss"] + 1]
    caught = 0
    for i, o in enumerate(onsets):
        rest = [x for j, x in enumerate(onsets) if j != i]
        if rest:
            b = min(grid, key=lambda g: loss(g[3], rest))
            caught += score(b[3], [o])[0]
    return dict(best=best.to_dict(), thr_range=[float(near["thr"].min()), float(near["thr"].max())],
                n_episodes=len(onsets), loeo_detected=caught, table=res)

def threshold_table(u, onsets, thrs=(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2), k=3, lb=12, **kw):
    """For the standard definition only: what each threshold would have done historically.
    Alarms too recent to judge are listed as pending, not counted as false."""
    s = sahm(u, k, lb, **kw)
    end, out = u.index[-1], []
    for t in thrs:
        al = alarms(s, t)
        h, m, f = score(al, onsets, end=end)
        out.append(dict(thr=t, caught=h, missed=m, false_alarms=f, alarms=[str(a) for a in al],
                        pending=[str(a) for a in al if (end - a).n < 9]))
    return out
