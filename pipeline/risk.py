"""Turning-point risk: how likely is a fall in GDP, and how wide should the range be, when surveys and early data are extreme?

WHY. The central estimate (trend plus a small adjustment) is deliberately calm. Tests on 3 and 8 December 2026 showed that leaning harder on the
index does not reliably make the POINT estimate better. But the same tests showed that misses are much larger when the index is very weak. That is
information about RISK, and it belongs in the range and in the odds of a fall. This is the idea behind growth-at-risk (Adrian, Boyarchenko and
Giannone 2019): conditions say more about the bad tail of growth than about its middle.

EVERYTHING BELOW WAS DECLARED AND COMMITTED BEFORE THE FIRST RUN (22 December 2026). Disclosure: the designer had already seen which past quarters
had falls and what the index was in them (reports of 8 December, and a listing made just before this file was written). So the rules are not blind.
That is why they are few, why each has at most two fitted numbers, and why each must also pass with whole episodes held out.

DATA. Quarterly growth, the trend estimate, the index D and the production adjustment for 1985Q1 on, each as it stood at the horizon's as-of date
(pipeline/adjust_regimes.py, start 1985Q1). Pandemic quarters 2020Q1 to 2021Q4 are left out of fitting and scoring. A FALL is growth that the ABS
prints as below zero (below -0.05 before rounding).

RULES. e = past errors of the production estimate, the latest 40 known at the time.
  clim    share of past quarters with a fall, with half a fall and half a non-fall added. Uses no signal. The benchmark for the odds.
  const   point + e. What the page did before this module. The benchmark for the range.
  weak    point + w x e when D <= -1 (the page's existing 'unusually weak' line), else point + e. w = root mean square error in past weak quarters
          over that in other quarters, shrunk towards 1 with the weight of 4 quarters, never below 1 or above 2.5.
  split   as weak, but errors below zero are stretched by wl and errors above zero by wu, each estimated on its own side (same shrinkage, limits).
  smooth  point + e x exp(c x max(0, -D)). c by least squares of log squared errors on max(0, -D), shrunk n/(n+10), never below 0 or above 0.6.
  logit   chance of a fall from a logistic curve in D, ridge penalty 1 on the slope; odds only, no range.
For the range rules, the odds of a fall are the share of the simulated outcomes below -0.05, each spread by a normal curve of 0.1 points so that the
odds move smoothly.

TWO TESTS, both must be passed.
  real time   each quarter uses only quarters published by its as-of date, first scored quarter 1991Q1.
  held out    each block of five years is scored with rules fitted on every other block (this brings in 1985 to 1990).

PASS MARK for the RANGE: against const, a lower or equal average CRPS (whole-distribution error) over all quarters at prev and now in both tests, AND a
lower CRPS in weak quarters at prev and now in both tests, AND a 68% range that holds the result in at least 60% of all quarters.
PASS MARK for the ODDS: against clim, a lower Brier score at prev and now in both tests, AND an area under the ROC curve of at least 0.70 at prev and now
in the held-out test. If several rules pass, the one with the lowest average CRPS at now in real time is used for the range, and the odds come from the
same rule if it passes the odds mark, so that the range and the odds can never disagree. 'next' is reported and gets its own yes or no; it is not
part of the pass mark. If nothing passes, nothing changes on the page.

PRIVACY. D never leaves the private repository. What may be published: the range, the odds rounded to 5 percentage points, and the yes/no weak flag."""
import argparse, json, pathlib
import numpy as np, pandas as pd

FALL, BLUR, WEAK, WINDOW = -0.05, 0.1, -1.0, 40
SHRINK, W_MAX, C_MAX = 4, 2.5, 0.6
COVID = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))
RANGE_RULES = ("const", "weak", "split", "smooth")
ODDS_RULES = ("clim",) + RANGE_RULES + ("logit",)
AGE = {"prev": 1, "now": 1, "next": 2}          # quarters back from the target of the latest published GDP
MIN_FIT = 20

def _cdf(z):
    from math import erf
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(z, dtype=float) / np.sqrt(2)))

def _ratio(a, b, floor=1.0):
    """Root mean square of a over that of b, shrunk towards 1 with the weight of SHRINK quarters, within limits."""
    if not len(a) or not len(b): return 1.0
    s2 = float(np.mean(np.square(b)))
    if s2 <= 0: return 1.0
    return float(np.clip(np.sqrt((np.sum(np.square(a)) / s2 + SHRINK) / (len(a) + SHRINK)), floor, W_MAX))

def fit(e, D, actual):
    """Every fitted number, from past errors e, past index values D and past growth (aligned arrays, pandemic already out)."""
    e, D, actual = (np.asarray(x, dtype=float) for x in (e, D, actual)); wk = D <= WEAK; low = np.maximum(0.0, -D)
    out = {"n": len(e), "n_weak": int(wk.sum()), "clim": float(((actual < FALL).sum() + 0.5) / (len(e) + 1)), "w": _ratio(e[wk], e[~wk])}
    out["wl"], out["wu"] = _ratio(e[wk & (e < 0)], e[~wk & (e < 0)]), _ratio(e[wk & (e >= 0)], e[~wk & (e >= 0)])
    y = 0.5 * np.log(np.square(e) + 1e-3); x = low - low.mean()
    c = float((x * (y - y.mean())).sum() / (x ** 2).sum()) if (x ** 2).sum() > 0 else 0.0
    out["c"] = float(np.clip(c * len(e) / (len(e) + 10), 0.0, C_MAX))
    a, b, f = np.log(out["clim"] / (1 - out["clim"])), 0.0, (actual < FALL).astype(float)
    for _ in range(50):                                     # Newton steps for the penalised logistic curve
        p = 1 / (1 + np.exp(-(a + b * D))); W = np.maximum(p * (1 - p), 1e-6)
        g = np.array([(f - p).sum(), ((f - p) * D).sum() - b]); H = np.array([[W.sum(), (W * D).sum()], [(W * D).sum(), (W * D * D).sum() + 1.0]])
        s = np.linalg.solve(H, g); a, b = a + s[0], b + s[1]
        if np.abs(s).max() < 1e-8: break
    out["a"], out["b"] = float(a), float(min(b, 0.0))
    return out

def stretch(rule, e, d, k):
    """The error sample after the rule's stretching, for an index value d and fitted numbers k."""
    e = np.asarray(e, dtype=float)
    if rule == "weak" and d <= WEAK: return e * k["w"]
    if rule == "split" and d <= WEAK: return np.where(e < 0, e * k["wl"], e * k["wu"])
    if rule == "smooth": return e * np.exp(k["c"] * max(0.0, -d))
    return e

def odds(sample): return float(np.mean(_cdf((FALL - np.asarray(sample)) / BLUR)))

def crps(sample, y):
    s = np.sort(np.asarray(sample, dtype=float)); n = len(s)
    return float(np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2)

def table(series, h):
    d = pd.DataFrame(series[h]).T.astype(float); d.index = pd.PeriodIndex(d.index, freq="Q"); d = d.sort_index()
    d["point"] = d["trend"] + d["linear_cap03"]; d["e"] = d["actual"] - d["point"]
    return d[(d.index < COVID[0]) | (d.index > COVID[1])].dropna(subset=["D", "e"])

def _rows(d, t, past):
    k = fit(past["e"], past["D"], past["actual"]); e = past["e"].tail(WINDOW).values; r = d.loc[t]; out = {"actual": r["actual"], "D": r["D"], "point": r["point"], "k": k}
    for rule in RANGE_RULES:
        s = r["point"] + stretch(rule, e, r["D"], k); lo, hi = np.quantile(s, 0.16), np.quantile(s, 0.84)
        out[rule] = {"crps": crps(s, r["actual"]), "in": bool(lo <= r["actual"] <= hi), "p": odds(s), "lo": float(lo), "hi": float(hi)}
    out["clim"], out["logit"] = {"p": k["clim"]}, {"p": float(1 / (1 + np.exp(-(k["a"] + k["b"] * r["D"]))))}
    return out

def real_time(d, h, start="1991Q1"):
    out = {}
    for t in d.index[d.index >= pd.Period(start, "Q")]:
        past = d[d.index <= t - AGE[h]]
        past = past[past.index < t]
        if len(past) >= MIN_FIT: out[t] = _rows(d, t, past)
    return out

def held_out(d, h):
    out = {}; block = lambda q: (q.year - 1985) // 5
    for t in d.index: out[t] = _rows(d, t, d[[block(q) != block(t) for q in d.index]])
    return out

def auc(p, f):
    p, f = np.asarray(p), np.asarray(f, dtype=bool)
    if f.all() or not f.any(): return None
    a, b = p[f][:, None], p[~f][None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))

def score(rows):
    q = list(rows); f = np.array([rows[t]["actual"] < FALL for t in q]); wk = np.array([rows[t]["D"] <= WEAK for t in q]); out = {"n": len(q), "falls": int(f.sum()), "weak": int(wk.sum())}
    for r in RANGE_RULES:
        c, i = np.array([rows[t][r]["crps"] for t in q]), np.array([rows[t][r]["in"] for t in q])
        out[r] = {"crps": float(c.mean()), "crps_weak": float(c[wk].mean()) if wk.any() else None, "held": float(i.mean()), "held_weak": float(i[wk].mean()) if wk.any() else None}
    for r in ODDS_RULES:
        p = np.array([rows[t][r]["p"] for t in q]); out.setdefault(r, {}).update(brier=float(np.mean((p - f) ** 2)), auc=auc(p, f), p_fall=float(p[f].mean()) if f.any() else None, p_other=float(p[~f].mean()))
    return out

def judge(S):
    """S[test][horizon] -> scores. Returns which rules pass, by the marks in the docstring."""
    T, H = ("real_time", "held_out"), ("prev", "now")
    rng = {r: all(S[t][h][r]["crps"] <= S[t][h]["const"]["crps"] + 1e-12 and S[t][h][r]["crps_weak"] < S[t][h]["const"]["crps_weak"] and S[t][h][r]["held"] >= 0.60 for t in T for h in H) for r in RANGE_RULES if r != "const"}
    odd = {r: all(S[t][h][r]["brier"] < S[t][h]["clim"]["brier"] for t in T for h in H) and all((S["held_out"][h][r]["auc"] or 0) >= 0.70 for h in H) for r in ODDS_RULES if r != "clim"}
    ok = [r for r in rng if rng[r]]; best = min(ok, key=lambda r: S["real_time"]["now"][r]["crps"]) if ok else None
    return {"range": rng, "odds": odd, "range_rule": best, "odds_rule": best if best and odd[best] else None}

def run(series):
    rows = {t: {h: f(table(series, h), h) for h in ("prev", "now", "next")} for t, f in (("real_time", real_time), ("held_out", held_out))}
    S = {t: {h: score(r) for h, r in x.items()} for t, x in rows.items()}
    return rows, S, judge(S)

def text(S, J):
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    L = ["INTERNAL: built from the private survey index. Rules and pass marks were committed before the first run (see pipeline/risk.py).", ""]
    for t in S:
        for h in S[t]:
            s = S[t][h]; L += [f"{t}, {h}: {s['n']} quarters, {s['falls']} falls, {s['weak']} weak", f"  {'rule':<8}{'CRPS':>8}{'weak':>8}{'held':>7}{'h.weak':>8}{'Brier':>8}{'AUC':>7}{'p|fall':>8}{'p|other':>9}"]
            for r in ODDS_RULES:
                x = s[r]; L.append(f"  {r:<8}{f(x.get('crps'), 4):>8}{f(x.get('crps_weak')):>8}{f(x.get('held'), 2):>7}{f(x.get('held_weak'), 2):>8}{f(x['brier'], 4):>8}{f(x['auc'], 2):>7}{f(x['p_fall'], 2):>8}{f(x['p_other'], 2):>9}")
            L.append("")
    return "\n".join(L + ["PASSES: " + json.dumps(J)])

# ---------- live use ----------
# RESULT OF THE ONE RUN (22 December 2026). No range rule passed, so the page's range is unchanged. The logistic odds passed the odds mark at prev and now:
# Brier score 16% and 15% better than the benchmark in real time, 10% and 9% held out; area under the curve 0.92 and 0.89, 0.76 and 0.72 held out. At next
# it did not reach 0.70 held out, so no odds are given for the next quarter. The live odds are the logit rule, refitted at every run on the same definitions.
STEP, LOW, HIGH = 5, 10, 20                     # odds are published to the nearest STEP points; the record is grouped below LOW, LOW to HIGH, and HIGH or more
LIVE = ("prev", "now")
FIRST = pd.Period("1985Q1", "Q")

def joined(D, g):
    """Index and published growth side by side, pandemic out, from 1985."""
    d = pd.DataFrame({"D": D, "actual": g}).dropna(); d = d[d.index >= FIRST]
    return d[(d.index < COVID[0]) | (d.index > COVID[1])]

def logit_p(past, d):
    k = fit(np.zeros(len(past)), past["D"], past["actual"]); return float(1 / (1 + np.exp(-(k["a"] + k["b"] * d)))), k["clim"]

def replay(d, h, start="1991Q1", held=False):
    """(quarter, odds, benchmark, fell) for every scored quarter: in real time, or with each five-year block held out."""
    out = []; block = lambda q: (q.year - 1985) // 5
    for t in d.index:
        past = d[[block(q) != block(t) for q in d.index]] if held else d[d.index <= t - AGE[h]]
        if (not held and t < pd.Period(start, "Q")) or len(past) < MIN_FIT: continue
        p, c = logit_p(past, d.at[t, "D"]); out.append((t, p, c, bool(d.at[t, "actual"] < FALL)))
    return out

def skill(rows):
    p, c, f = (np.array([r[i] for r in rows], dtype=float) for i in (1, 2, 3)); b = float(np.mean((c - f) ** 2))
    return {"brier_skill": 1 - float(np.mean((p - f) ** 2)) / b if b else None, "auc": auc(p, f > 0)}

def rounded(p): return int(min(95, max(STEP, STEP * round(p * 100 / STEP))))

def record(D, g, h="now"):
    """The track record of the odds, re-scored at every run. 'ok' is the same pass mark as in the test: if the odds stop beating the benchmark as history grows
    or is revised, they come off the page by themselves. Index values are not included, only odds rounded to STEP points."""
    d = joined(D, g)
    if len(d) < 80: return {"ok": False, "reason": "too little history"}
    a, b = replay(d, h), replay(d, h, held=True); A, B = skill(a), skill(b)
    ok = bool(A["brier_skill"] is not None and B["brier_skill"] is not None and A["brier_skill"] > 0 and B["brier_skill"] > 0 and (B["auc"] or 0) >= 0.70)
    bins = []
    for lo, hi in ((0, LOW), (LOW, HIGH), (HIGH, 100)):
        x = [r for r in a if lo <= r[1] * 100 < hi or (hi == 100 and r[1] >= 1)]; bins.append({"lo": lo, "hi": hi, "n": len(x), "falls": int(sum(r[3] for r in x))})
    return {"ok": ok, "horizon": h, "from": str(a[0][0]), "to": str(a[-1][0]), "n": len(a), "falls": int(sum(r[3] for r in a)), "brier_skill": round(A["brier_skill"], 2), "auc": round(A["auc"], 2) if A["auc"] is not None else None,
            "held_out": {"brier_skill": round(B["brier_skill"], 2), "auc": round(B["auc"], 2) if B["auc"] is not None else None, "n": len(b), "falls": int(sum(r[3] for r in b))},
            "bins": bins, "rows": [[str(r[0]), rounded(r[1]), int(r[3])] for r in a], "step": STEP}

def live_odds(D, g, target):
    """Today's odds for a quarter, from the live index and its own history on the same information pattern. None when the index cannot be read."""
    if target not in D.index or D[target] != D[target]: return None
    d = joined(D, g); d = d[d.index < target]
    if len(d) < 80: return None
    p, _ = logit_p(d, float(D[target])); return {"pct": rounded(p), "usual": int(round(float((d["actual"] < FALL).mean()) * 100)), "exact": p}

def last_as_high(rows, pct, target, gap=8):
    """The latest past quarter whose odds were at least today's, if it is at least two years back; otherwise None, because 'highest since' would say little."""
    past = [q for q, p, _ in rows if p >= pct]
    return past[-1] if past and (pd.Period(target, "Q") - pd.Period(past[-1], "Q")).n >= gap else None

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--series", required=True, help="adjust_regimes.json, start 1985Q1 (private)"); ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    rows, S, J = run(json.loads(pathlib.Path(a.series).read_text())["series"])
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); t = text(S, J); print(t)
    (out / "risk_report.txt").write_text(t + "\n"); (out / "risk.json").write_text(json.dumps({"scores": S, "verdict": J}, indent=1))

if __name__ == "__main__": main()
