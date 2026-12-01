"""Cross-checks the survey store against an independent public source, the RBA's own Table H3 (Monthly Activity Indicators).
INTERNAL: reads the private store, so it runs in the private repo's workflow and its report stays there.

 * Westpac-Melbourne Institute consumer sentiment (parsed from bulletins) must equal H3 'Consumer sentiment' to rounding: a hard check.
 * NAB business conditions: the RBA describes H3 as a seasonally adjusted 'deviation from average'. The test is whether NAB's whole-number
   headline equals H3 plus one constant, within rounding. With under 24 overlapping months it is information only; with 24 or more, a
   failure is a hard failure (a data error in the store, or a wrong hypothesis) that must be explained before the data is used.
"""
import sys
import numpy as np, pandas as pd
from pipeline import rba, surveys as S

H3 = "https://www.rba.gov.au/statistics/tables/csv/h3-data.csv"

def compare(a, b, tol):
    """a, b: pandas Series indexed by monthly Period. Returns overlap statistics and the months that differ by more than tol."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if j.empty: return {"n": 0, "bad": [], "max_abs": float("nan"), "mean_diff": float("nan"), "corr": float("nan")}
    d = (j["a"] - j["b"])
    return {"n": len(j), "max_abs": float(d.abs().max()), "mean_diff": float(d.mean()),
            "corr": float(j["a"].corr(j["b"])) if len(j) > 2 else float("nan"), "bad": [(str(p), float(j.loc[p, "a"]), float(j.loc[p, "b"])) for p in d.index[d.abs() > tol]]}

def offset_fit(a, b, half=0.55):
    """Tests the hypothesis a = b + c for ONE constant c, where a is rounded to whole numbers (so each month's difference may be up to 0.5
    away from c, plus 0.05 for the printed decimals of b). Feasible values of c are [max(diff) - half, min(diff) + half]; an empty interval
    means no constant explains the data, and the months furthest from the median difference are listed as suspects."""
    d = (a - b).dropna()
    if d.empty: return {"n": 0, "feasible": None, "lo": float("nan"), "hi": float("nan"), "median": float("nan"), "suspects": []}
    lo, hi, med = float(d.max() - half), float(d.min() + half), float(d.median())
    return {"n": len(d), "feasible": lo <= hi, "lo": lo, "hi": hi, "median": med,
            "suspects": [(str(p), float(a[p]), float(b[p]), float(d[p] - med)) for p in d.index[(d - med).abs() > half]]}

MIN_MONTHS_FOR_HARD_CHECK = 24

def rba_series(sid, title):
    _, s, _ = rba.fetch_series(H3, sid, title)
    return pd.Series(s.values, index=pd.PeriodIndex(pd.to_datetime(s.index), freq="M"))

def run(store=S.STORE, fetch=rba_series, meta=rba.series_meta):
    df, out, fail = S.load(store), ["SURVEY CROSS-CHECK against RBA Table H3 (internal use only)", ""], False
    w = S.series(df, "westpac_mi", "csi")
    r = compare(w, fetch("GICWMICS", "Consumer sentiment"), tol=0.051)
    out += ["Westpac-Melbourne Institute consumer sentiment: parsed bulletins vs RBA H3 GICWMICS (must match to rounding, tolerance 0.05)",
            f"   RBA says: {meta(H3, 'GICWMICS')}",
            f"   {r['n']} overlapping months, largest absolute difference {r['max_abs']:.2f}, {len(r['bad'])} months outside tolerance"]
    out += [f"   MISMATCH {p}: parsed {a} vs RBA {b}" for p, a, b in r["bad"][:20]]
    fail |= bool(r["bad"]) or r["n"] == 0
    n = S.series(df, "nab", "conditions")
    h3 = fetch("GICNBC", "Business conditions")
    o = offset_fit(n, h3)
    out += ["", "NAB business conditions: parsed reports vs RBA H3 GICNBC. H3 is described by the RBA as a deviation from an average, so the test is",
            "whether NAB's whole-number headline equals H3 plus ONE constant, to within rounding (a constant offset is a hypothesis, not a known fact)",
            f"   RBA says: {meta(H3, 'GICNBC')}", f"   {o['n']} overlapping months"]
    if o["n"]:
        out += [f"   a single constant {'IS' if o['feasible'] else 'is NOT'} consistent with every month: feasible offset {o['lo']:.2f} to {o['hi']:.2f} (median difference {o['median']:.2f})"]
        out += [f"   SUSPECT {p}: NAB {a_} vs H3 {b_} (differs from the median offset by {r:+.2f})" for p, a_, b_, r in o["suspects"][:25]]
        if o["feasible"] and o["n"] >= MIN_MONTHS_FOR_HARD_CHECK:
            out.append(f"   Over {o['n']} months the offset is pinned to within {o['hi'] - o['lo']:.2f}; H3 + {o['median']:.2f} reproduces the NAB headline to rounding")
        elif o["n"] < MIN_MONTHS_FOR_HARD_CHECK:
            out.append(f"   Fewer than {MIN_MONTHS_FOR_HARD_CHECK} months overlap, so this is information only (a longer NAB history is needed to pin the offset)")
        else:
            fail = True
    out += ["", "RESULT: " + ("FAILED (a hard check did not pass, see above)" if fail else "Westpac matches the RBA series exactly; NAB check shown above")]
    return "\n".join(out), fail

if __name__ == "__main__":
    text, failed = run(); print(text); sys.exit(1 if failed else 0)
