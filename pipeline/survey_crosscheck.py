"""Cross-checks the survey store against an independent public source, the RBA's own Table H3 (Monthly Activity Indicators).
INTERNAL: reads the private store, so it runs in the private repo's workflow and its report stays there.

 * Westpac-Melbourne Institute consumer sentiment (parsed from bulletins) must equal H3 'Consumer sentiment' to rounding: a hard check.
 * NAB business conditions: the RBA describes H3 as a seasonally adjusted 'deviation from average'. A constant gap to NAB's printed whole-number
   headline did NOT hold over 106 months (first prints vs a revised series, and the RBA's average may drift), so each month is compared with the
   median gap around it instead and isolated departures are flagged for review. These flags never stop the build.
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
LOCAL_WINDOW = 25            # months either side-inclusive used for the local typical gap (centred, so +-12 months)
LOCAL_TOL = 2.6              # 0.55 for whole-number rounding of the NAB print and the decimals of H3, plus 2.05 for seasonal revisions between first print and today

def local_offset_test(a, b, window=LOCAL_WINDOW, tol=LOCAL_TOL):
    """The first-print NAB headline (a) against the revised, unrounded RBA series (b). A fixed gap between them is NOT assumed: each month is
    compared with the median gap over the months around it, so a slowly drifting average or a revision pattern does not trigger it, but a one-month
    transcription error does. Returns a DataFrame (period, nab, h3, gap, local_gap, resid, flagged)."""
    d = pd.concat([a.rename("nab"), b.rename("h3")], axis=1).dropna().sort_index()
    d["gap"] = d["nab"] - d["h3"]
    d["local_gap"] = d["gap"].rolling(window, center=True, min_periods=max(5, window // 3)).median()
    d["resid"] = d["gap"] - d["local_gap"]
    d["flagged"] = d["resid"].abs() > tol
    return d

def check_anchors(df, anchors_csv="review/anchors.csv"):
    """External reference points (each with the source it was read from) that the store must agree with. They never feed a model; they are the
    sense-check for months where a value has only been transcribed. A mismatch means one of the two is wrong and a person must look."""
    import csv, os
    if not os.path.exists(anchors_csv): return ["   (no review/anchors.csv found)"], 0
    out, bad = [], 0
    for a in csv.DictReader(open(anchors_csv, encoding="utf-8-sig")):
        if not a.get("survey") or a["survey"].startswith("#"): continue
        tol = float(a.get("tolerance") or 0.0)
        s = S.series(df, a["survey"], a["field"])
        p = pd.Period(a["period"], freq="M")
        if p not in s.index: out.append(f"   NOT IN STORE {a['survey']} {a['field']} {a['period']}: anchor {a['value']} ({a['source'][:60]})"); continue
        ok = abs(float(s[p]) - float(a["value"])) <= tol + 1e-9
        bad += not ok
        out.append(f"   {'OK' if ok else 'MISMATCH'} {a['survey']} {a['field']} {a['period']}: store {s[p]:g} vs anchor {a['value']} ({a['source'][:60]})")
    return out, bad

def load_reference(path):
    """A standalone 'Date,Value' file (day-first dates, one value per quarter-end month plus any later months) -> Series indexed by monthly Period."""
    d = pd.read_csv(path)
    return pd.Series(d["Value"].astype(float).values, index=pd.PeriodIndex(pd.to_datetime(d["Date"], dayfirst=True), freq="M")).sort_index()

def check_reference(df, field, ref, label, since="2014-01"):
    """Compares the stored values for one NAB field with a standalone reference series. A reference is a sense-check: its provenance is not
    primary, so it can contradict the store but never overrides it. Agreement within 1 point is what NAB's own revisions allow; beyond 2 is flagged.
    Also reports the reference's own anomalies: a confidence value that equals the conditions value for the same month to the decimal."""
    s = S.series(df, "nab", field)
    j = pd.concat([s.rename("store"), ref.rename("ref")], axis=1).dropna()
    j = j[j.index >= pd.Period(since, freq="M")]
    if j.empty: return [f"   {label}: no overlapping months"], 0
    d = j["store"] - j["ref"]
    out = [f"   {label}: {len(j)} overlapping months since {since}; exact {int((d == 0).sum())}, within 1: {int((d.abs() <= 1).sum())}, within 2: {int((d.abs() <= 2).sum())}, "
           f"beyond 2: {int((d.abs() > 2).sum())}; mean difference {d.mean():+.2f}"]
    out += [f"   FLAG {label} {p}: store {j.loc[p, 'store']:g} vs reference {j.loc[p, 'ref']:g}" for p in d.index[d.abs() > 2]]
    return out, int((d.abs() > 2).sum())

def reference_anomalies(cond, conf):
    j = pd.concat([cond.rename("cond"), conf.rename("conf")], axis=1).dropna()
    return [f"   reference anomaly {p}: confidence equals conditions ({r['conf']:g}), probably copied across" for p, r in j.iterrows() if r["cond"] == r["conf"] and r["cond"] != round(r["cond"])]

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
    d = local_offset_test(n, h3)
    out += ["", "NAB business conditions: stored values vs RBA H3 GICNBC (a revised, unrounded 'deviation from average'; see the RBA description below).",
            "A fixed gap is NOT assumed. Each month is compared with the median gap over the surrounding 25 months; isolated departures beyond "
            f"{LOCAL_TOL} points (rounding 0.55 + seasonal revision 2.05) are flagged as suspected errors.",
            f"   RBA says: {meta(H3, 'GICNBC')}", f"   {len(d)} overlapping months"]
    if len(d):
        yr = d.groupby(d.index.year)["gap"].agg(["count", "median", "min", "max"])
        out += ["   gap (NAB print minus H3) by year: " + "; ".join(f"{y}: median {r['median']:.1f} (n={int(r['count'])}, range {r['min']:.1f} to {r['max']:.1f})" for y, r in yr.iterrows()),
                f"   share of months within the tolerance: {1 - d['flagged'].mean():.0%}; flagged: {int(d['flagged'].sum())}"]
        out += [f"   FLAGGED {p}: NAB {r['nab']:.0f} vs H3 {r['h3']:.1f}; gap {r['gap']:.1f} against local typical {r['local_gap']:.1f}" for p, r in d[d["flagged"]].iterrows()]
        d.reset_index().rename(columns={"index": "period"}).to_csv("crosscheck_nab_conditions.csv", index=False)
    ref_lines = []
    try:
        rcond, rconf = load_reference("review/reference/nab_conditions_1997_2026.csv"), load_reference("review/reference/nab_confidence_1997_2026.csv")
        for f, r, lab in (("conditions", rcond, "conditions"), ("confidence", rconf, "confidence")):
            ref_lines += check_reference(df, f, r, lab)[0]
        ref_lines += reference_anomalies(rcond, rconf)
    except OSError:
        ref_lines = ["   (no reference files in review/reference/)"]
    out += ["", "Standalone reference series (review/reference/, provenance not primary; sense-check only)"] + ref_lines
    lines, nbad = check_anchors(df)
    out += ["", "External reference points (review/anchors.csv): each value read from a published source, never used as model input"] + lines
    out += ["", "RESULT: " + ("FAILED (Westpac values do not match the RBA)" if fail else "Westpac matches the RBA series exactly; NAB flags listed above are for review, they do not stop the build")]
    return "\n".join(out), fail

if __name__ == "__main__":
    text, failed = run(); print(text); sys.exit(1 if failed else 0)
