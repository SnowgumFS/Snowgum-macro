"""Cross-checks the survey store against an independent public source, the RBA's own Table H3 (Monthly Activity Indicators).
INTERNAL: reads the private store, so it runs in the private repo's workflow and its report stays there.

 * Westpac-Melbourne Institute consumer sentiment (parsed from bulletins) must equal H3 'Consumer sentiment' to rounding: a hard check.
 * NAB business conditions (parsed from reports) is compared with H3 'Business conditions'. Their definitions may differ (the H3 values
   are not whole numbers, which suggests a smoothed or differently adjusted series), so this prints what the RBA says the series is and the
   size of the gap, and does NOT fail. Only if the RBA describes it as the same seasonally adjusted series would it become a hard check.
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
    r2 = compare(n, fetch("GICNBC", "Business conditions"), tol=3.0)
    out += ["", "NAB business conditions: parsed reports vs RBA H3 GICNBC (information only; definitions may differ)",
            f"   RBA says: {meta(H3, 'GICNBC')}",
            f"   {r2['n']} overlapping months, mean difference (NAB headline minus H3) {r2['mean_diff']:.2f}, largest absolute difference {r2['max_abs']:.2f}, correlation {r2['corr']:.2f}"]
    out += [f"   differs by more than 3 points: {p}: NAB report {a} vs H3 {b}" for p, a, b in r2["bad"][:12]]
    out += ["", "RESULT: " + ("FAILED (Westpac values do not match the RBA)" if fail else "Westpac matches the RBA series; NAB comparison shown above for information")]
    return "\n".join(out), fail

if __name__ == "__main__":
    text, failed = run(); print(text); sys.exit(1 if failed else 0)
