"""Full partials model for the day before GDP, tested only on figures as FIRST RELEASED. The fair test of 'build GDP from its parts'.

DECLARED BEFORE THE FIRST RUN (16 Dec 2026, night). What was already known when this was written: pipeline/gdp_realtime.py on the same GDP
releases showed that trade and government figures alone do not beat trend, and that knowing every spending part would (a limit, not a
forecast). Inventories, investment and household spending were therefore added here. No result of THIS model had been seen.

DATA, each from the ABS release that came out before that quarter's GDP:
  net exports, government consumption, public investment    the GDP release itself, standing in for the statements of the day before (read
                                                           separately by official_contrib: within 0.07 points on 109 figures)
  inventories    Business Indicators 5676.0, chain volume; contribution = change in the quarterly change
  equipment      private capital expenditure 5625.0, equipment, chain volume
  construction   construction work done 8755.0, private sector, chain volume
  consumption    retail turnover volumes 8501.0 to 2025Q2; then the quarterly Household Spending Indicator (today's vintage: the only series
                 here that is not a first release, for the last five quarters)
All are contributions in points: change in level / previous quarter's GDP as known before the release. News = contribution less its mean over
the latest 40 non-pandemic quarters of the SAME release (at least 20). A release that cannot be found is replaced by that quarter's figure in
the next release held, and counted.

MODELS
  trend         60-quarter trend from the GDP release before
  accounting    trend + all news, one for one. No estimation.
  tracker       PRIMARY. accounting + ridge of what is left on the seven news series, trained on earlier quarters' first releases only
                (non-pandemic, at least 24, penalty by leave-one-out on the grid of gdp_method2). A heavy penalty returns to 'accounting'.
  learned       trend + official news + the same ridge on all seven. Reported, not a candidate for choice after the fact.
  rule, blend   trend + survey rule, and the current previous-quarter headline, as references (latest-vintage backtests)
SCORED on every non-pandemic quarter once 24 training quarters exist, against growth as first printed (from unrounded levels).
DECISION. 'tracker' is recommended as the day-before model only if its RMSE is lower than trend, rule AND blend on identical quarters.
Diebold-Mariano p (h = 1) is reported, and p >= 0.10 is called inconclusive. The 0.25 point aim is reported as met or not. One run; any later
variant must be labelled as made after seeing this result.
    python -m pipeline.gdp_firstprint --gdp vintages/ --partials partials/ [--series S --blob B] --out report.txt
"""
import argparse, json, pathlib
import numpy as np, pandas as pd
from . import gdp_method2 as M, gdp_realtime as T, nowcast

FIND = {"inventories": ("inv", ["Inventories", "Total (Industry)", "TOTAL (SCP_SCOPE)", "Chain Volume Measures"], [], 1.0),
        "equipment": ("cap", ["Equipment, Plant and Machinery"], ["Total All Industries", "Total (Industry)", "Total, including Education and Health"], 1.0),
        "construction": ("cwd", ["Total (Type of Construction)", "Chain Volume Measures"], ["Private Sector", "By the private sector for the private sector"], 0.001),
        "consumption": ("ret", ["Turnover - Chain Volume Measure", "Total (State)"], ["Total all Industries", "Total (Industry)"], 1.0)}
ALL7 = T.OFF + list(FIND)
WINDOW, MEAN_MIN, TRAIN = 40, 20, 24

def table(path, want, anyof):
    """Seasonally adjusted level of the one series whose label parts include all of `want` and one of `anyof`."""
    x = pd.ExcelFile(path); hit = {}
    for s in [n for n in x.sheet_names if n.startswith("Data")]:
        d = x.parse(s, header=None)
        for c in range(1, d.shape[1]):
            p = [" ".join(z.split()) for z in str(d.iloc[0, c]).split(";")]
            if str(d.iloc[1, c]) == "Percent" or not str(d.iloc[2, c]).lower().startswith("season"): continue
            if all(w in p for w in want) and (not anyof or any(w in p for w in anyof)):
                hit[str(d.iloc[0, c])] = pd.Series(pd.to_numeric(d.iloc[10:, c], errors="coerce").values, index=pd.PeriodIndex(pd.to_datetime(d.iloc[10:, 0]), freq="Q")).dropna()
    if len(hit) != 1: raise LookupError(f"{path}: {len(hit)} series match {want} / {anyof}: {list(hit)[:4]}")
    return next(iter(hit.values()))

def load_partials(folder, hsi=None):
    """{item: {quarter: level series as released for that quarter}}, plus how many quarters needed a later release."""
    out, filled = {}, {}
    for item, (pre, want, anyof, k) in FIND.items():
        V = {}
        for p in sorted(pathlib.Path(folder).glob(f"{pre}_*.xls*")): V[pd.Period(p.stem.split("_")[1], "Q")] = table(p, want, anyof) * k
        n = 0
        for q in pd.period_range(min(V), max(V), freq="Q"):
            if q not in V:
                later = [z for z in V if z > q and z - 2 <= q]
                if later: V[q] = V[min(later)][:q]; n += 1
        if item == "consumption" and hsi is not None:
            for q in hsi.index:
                if q > max(v for v in V if v <= pd.Period("2025Q2", "Q")) and q not in V: V[q] = hsi[:q]
        out[item], filled[item] = V, n
    return out, filled

def contribution(item, level, gdp):
    d = level.diff() if item != "inventories" else level.diff().diff()
    y = gdp.copy(); y = y.reindex(y.index.union(d.index)); return (d / y.shift(1) * 100).dropna()

def news_at(c, t):
    h = c[c.index < t]; h = h[[M.calm(q) for q in h.index]].tail(WINDOW)
    return float(c[t] - h.mean()) if t in c.index and len(h) >= MEAN_MIN else np.nan

def record(V, P):
    """One row per quarter: first-printed growth, trend and the seven news series, each as known the day before (official ones from V_t)."""
    rows = {}
    for t in sorted(V):
        if t - 1 not in V: continue
        c, g0 = T.contributions(V[t]), V[t - 1]["gdp"].dropna(); h = T.contributions(V[t - 1])["growth"]
        r = {"actual": c.at[t, "growth"], "trend": T.trend_at(h, t)}
        for k in T.OFF: r[k] = news_at(c[k].dropna(), t)
        for k in FIND: r[k] = news_at(contribution(k, P[k][t], g0), t) if t in P[k] else np.nan
        rows[t] = r
    return pd.DataFrame(rows).T.astype(float)

def estimate(R):
    """Adds the models. Training uses only rows before t, which were all printed by then."""
    R = R.copy(); R["accounting"] = R["trend"] + R[ALL7].sum(axis=1, skipna=False); off = R["trend"] + R[T.OFF].sum(axis=1, skipna=False)
    R["tracker"], R["learned"] = np.nan, np.nan; coef = {}
    ok = R[ALL7 + ["actual"]].notna().all(axis=1)
    for t in R.index:
        past = [q for q in R.index if q < t and M.calm(q) and ok[q]]
        if len(past) < TRAIN or not ok[t]: continue
        X, z = R.loc[past, ALL7].values, R.loc[t, ALL7].values.astype(float)
        a, b, lam = M.ridge(X, (R["actual"] - R["accounting"])[past].values, z); R.at[t, "tracker"] = R.at[t, "accounting"] + a; coef[t] = (dict(zip(ALL7, np.round(1 + b, 2))), lam)
        R.at[t, "learned"] = off[t] + M.ridge(X, (R["actual"] - off)[past].values, z)[0]
    return R, coef

def text(R, coef, filled, refs=None):
    ms = ["trend", "accounting", "tracker", "learned"] + list(refs or {})
    for k, v in (refs or {}).items(): R[k] = v.reindex(R.index)
    d = R.dropna(subset=ms); c = d[[M.calm(q) for q in d.index]]; e = {m: c["actual"] - c[m] for m in ms}
    L = [f"FIRST-RELEASE TEST OF THE FULL PARTIALS MODEL (pipeline/gdp_firstprint.py, declared before the run). {len(c)} non-pandemic quarters, {c.index[0]} to {c.index[-1]}.",
         f"Releases replaced by the next one held: {filled}. Standard deviation of first-printed growth {c['actual'].std():.2f}.", "", f"  {'RMSE, points':<12}{'all':>8}{'to 2019':>9}{'2022 on':>9}{'p vs trend':>12}{'correlation':>13}"]
    for m in ms:
        p = nowcast.dm_test(e["trend"].values, e[m].values)[1] if m != "trend" else float("nan")
        L.append(f"  {m:<12}{M.rmse(e[m]):>8.3f}{M.rmse(e[m][:'2019Q4']):>9.3f}{M.rmse(e[m]['2022Q1':]):>9.3f}{p:>12.2f}{np.corrcoef(c[m], c['actual'])[0, 1]:>13.2f}")
    win = all(M.rmse(e["tracker"]) < M.rmse(e[m]) for m in ["trend"] + list(refs or {}))
    L += ["", f"DECISION: tracker {'IS' if win else 'is NOT'} better than trend" + (" and the references" if refs else "") + f". 0.25 point aim: {'met' if M.rmse(e['tracker']) <= 0.25 else 'NOT met'} ({M.rmse(e['tracker']):.3f}).",
          f"Pass-through now used by the tracker: {coef[max(coef)]}", "", "Pandemic (information only): " + ", ".join(f"{m} {M.rmse((d['actual'] - d[m])[[not M.calm(q) for q in d.index]]):.2f}" for m in ms), "", d[["actual"] + ms].round(2).to_string()]
    return "\n".join(L)

def main(argv=None):
    ap = argparse.ArgumentParser(); [ap.add_argument(x, required=x in ("--gdp", "--partials")) for x in ("--gdp", "--partials", "--series", "--blob", "--out")]
    a = ap.parse_args(argv); V = {pd.Period(p.stem, "Q"): T.read(p) for p in sorted(pathlib.Path(a.gdp).glob("*.xls*"))}
    P, filled = load_partials(a.partials, M.series("HSI_Q", MEASURE="7", CATEGORY="TOT", PRICE_ADJUSTMENT="CVM", TSEST="20", STATE="AUS"))
    R, coef = estimate(record(V, P)); refs = {}
    if a.series:
        p = M.saved(a.series)["prev"]; refs["rule"] = p["trend"] + M.survey_adj(p["D"], p["actual"] - p["trend"])[0]
    if a.blob: refs["blend"] = pd.Series({pd.Period(q, "Q"): m for q, _, m in json.load(open(a.blob))["variants"]["combo_anchored_ex"]["prev"]})
    t = text(R, coef, filled, refs); print(t)
    if a.out: pathlib.Path(a.out).write_text(t)

if __name__ == "__main__":
    main()
