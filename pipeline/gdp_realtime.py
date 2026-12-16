"""Can a partials model predict the FIRST published GDP figure? A real-time test on the ABS's original releases.

DECLARED BEFORE THE FIRST RUN (16 Dec 2026, evening). pipeline/gdp_method2.py failed its day-before pass mark on LATEST-vintage data, where
GDP and its parts have since been revised and re-balanced. The aim, though, is the figure the ABS first prints. This module repeats the
day-before comparison with what was actually published at the time.

DATA. Table 2 of the national accounts (5206.0, expenditure, chain volume, seasonally adjusted) as originally released for each quarter.
For quarter t: V_t is t's own release, V_p the release before it. Only releases whose predecessor is also held are scored.
  target     growth in V_t, from unrounded levels
  history    everything before t comes from V_p: trend, usual size of each contribution, training sample
  official   net exports, government consumption and public investment for t, from V_t. They stand in for the Balance of Payments and
             Government Finance Statistics of the day before (the Balance of Payments equals the national accounts figure exactly on
             current data).
METHODS
  trend      straight-line trend over the latest 60 non-pandemic quarters of V_p
  straight   trend + official contributions less their 60-quarter means (one for one; the rest at trend)
  joint      straight + ridge of what is left on the same official news, trained inside V_p (1985Q1 on): learns the usual offsets
  joint_all  joint + the proxies of gdp_method2. CAUTION: these proxies are latest-vintage, so this one is flattered
  all_exp    LIMIT, not a forecast: every expenditure component of V_t known, statistical discrepancy at its mean
PRIMARY MEASURE, independent of any model: the standard deviation of the statistical discrepancy's contribution to growth as FIRST
published, against the same quarters today. If it is as large as GDP growth itself varies, no sum of spending partials can work.
DECISION RULE. Partials are supported only if straight or joint has a lower RMSE than trend against the first print. With about 20
non-pandemic quarters a pass is an indication, not proof, and is said to be so. The pandemic is shown separately and never fitted.
    python -m pipeline.gdp_realtime --dir vintages/ --out report.txt
"""
import argparse, pathlib
import numpy as np, pandas as pd
from . import gdp_method2 as M, nowcast

ROWS = {"gdp": "GROSS DOMESTIC PRODUCT", "household": "Households ; Final consumption expenditure", "gov_consumption": "General government ; Final consumption expenditure",
        "private_investment": "Private ; Gross fixed capital formation", "public_investment": "Public ; Gross fixed capital formation",
        "inventories": "Changes in inventories", "exports": "Exports of goods and services", "imports": "Imports of goods and services", "discrepancy": "Statistical discrepancy (E)"}
OFF = ["net_exports", "gov_consumption", "public_investment"]

def read(path):
    """Levels ($m, chain volume, seasonally adjusted) by quarter from one original spreadsheet; each row must match exactly one series."""
    x = pd.ExcelFile(path); cols = {}
    for s in [n for n in x.sheet_names if n.startswith("Data")]:
        d = x.parse(s, header=None); q = pd.PeriodIndex(pd.to_datetime(d.iloc[10:, 0]), freq="Q")
        for c in range(1, d.shape[1]):
            if str(d.iloc[1, c]) != "$ Millions" or str(d.iloc[2, c]) != "Seasonally Adjusted": continue
            n = " ".join(str(d.iloc[0, c]).split()).strip(" ;")
            for k, want in ROWS.items():
                if n == want:
                    if k in cols: raise LookupError(f"{path}: two series for {want}")
                    cols[k] = pd.Series(pd.to_numeric(d.iloc[10:, c], errors="coerce").values, index=q)
    miss = set(ROWS) - set(cols)
    if miss: raise LookupError(f"{path}: no series for {sorted(miss)}")
    return pd.DataFrame(cols)

def contributions(L):
    """Contributions to quarterly growth in points, and growth. Inventories and the discrepancy are already changes, so their change counts."""
    y = L["gdp"].shift(1); f = lambda s: s.diff() / y * 100
    C = pd.DataFrame({k: f(L[k]) for k in ("household", "private_investment", "gov_consumption", "public_investment", "inventories", "discrepancy")})
    C["net_exports"] = f(L["exports"]) - f(L["imports"].abs()); C["growth"] = f(L["gdp"])
    return C

def trend_at(g, t, win=60):
    """Trend for quarter t from growth up to t-1, pandemic left out (same rule as the production trend)."""
    h = g[g.index < t].dropna(); h = h[[M.calm(q) for q in h.index]].tail(win)
    b = np.polyfit([q.ordinal for q in h.index], h.values, 1); return float(np.polyval(b, t.ordinal))

def one(Vt, Vp, t, proxies=None):
    a, h = contributions(Vt).loc[t], contributions(Vp); h = h[h.index < t]
    v = h[[M.calm(q) for q in h.index]].tail(M.WIN).mean()
    tr = trend_at(h["growth"], t); n = a[OFF] - v[OFF]; N = M.news(h[OFF]).dropna()
    if t - 1 != h.index[-1]: raise ValueError(f"{t}: the previous release ends in {h.index[-1]}")
    def joint(X, z):
        past = [q for q in X.index if q >= pd.Period("1985Q1", "Q") and M.calm(q) and q < t]
        y = pd.Series({q: h.at[q, "growth"] - trend_at(h["growth"], q) - N.loc[q, OFF].sum() for q in past if q in N.index})
        return M.ridge(X.loc[y.index].values.astype(float), y.values, z.values.astype(float))[0]
    s = tr + float(n.sum()); ex = ["household", "private_investment", "inventories"] + OFF
    out = {"actual": a["growth"], "trend": tr, "straight": s, "joint": s + joint(N, n), "all_exp": tr + float((a[ex] - v[ex]).sum()), "discrepancy": a["discrepancy"]}
    if proxies is not None and t in proxies.index:
        P = proxies.loc[:t]; use = [c for c in P if P.at[t, c] == P.at[t, c] and P[c].notna().sum() >= 60]
        X = N.join(P[use], how="inner").dropna(); out["joint_all"] = s + joint(X, pd.concat([n, P.loc[t, use]]))
    return out

def run(V, proxies=None):
    qs = sorted(V); R = pd.DataFrame({t: one(V[t], V[t - 1], t, proxies) for t in qs if t - 1 in V}).T.astype(float)
    last = contributions(V[qs[-1]]); R["latest"] = last["growth"].reindex(R.index); R["discrepancy_latest"] = last["discrepancy"].reindex(R.index)
    return R

def text(R):
    c = np.array([M.calm(q) for q in R.index]); ms = [m for m in ("trend", "straight", "joint", "joint_all", "all_exp") if m in R]
    L = [f"REAL-TIME TEST (pipeline/gdp_realtime.py, rules declared before the run). {R.index[0]} to {R.index[-1]}: {c.sum()} non-pandemic quarters, {(~c).sum()} pandemic.",
         "", "STATISTICAL DISCREPANCY, contribution to growth, standard deviation, non-pandemic",
         f"  as first published {R['discrepancy'][c].std():.2f}   same quarters today {R['discrepancy_latest'][c].std():.2f}   GDP growth as first published {R['actual'][c].std():.2f}",
         f"  typical revision of growth since first print (RMS) {M.rmse((R['latest'] - R['actual'])[c]):.2f}", "", f"  {'RMSE, points':<12}{'vs first print':>16}{'p vs trend':>12}{'vs latest':>12}{'pandemic':>10}"]
    for m in ms:
        e, t = (R["actual"] - R[m])[c], (R["actual"] - R["trend"])[c]; p = nowcast.dm_test(t.values, e.values)[1] if m != "trend" else float("nan")
        L.append(f"  {m:<12}{M.rmse(e):>16.3f}{p:>12.2f}{M.rmse((R['latest'] - R[m])[c]):>12.3f}{M.rmse((R['actual'] - R[m])[~c]):>10.2f}")
    b = min(M.rmse((R["actual"] - R[m])[c]) for m in ("straight", "joint")) < M.rmse((R["actual"] - R["trend"])[c])
    return "\n".join(L + ["", "DECISION RULE: partials " + ("supported (indication only: few quarters)" if b else "NOT supported") + " against the first print", "", R.round(2).to_string()])

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out"); a = ap.parse_args(argv)
    V = {pd.Period(p.stem, "Q"): read(p) for p in sorted(pathlib.Path(a.dir).glob("*.xls*"))}
    P = M.news(M.load()[0])[list(M.PROXY61)]; t = text(run(V, P)); print(t)
    if a.out: pathlib.Path(a.out).write_text(t)

if __name__ == "__main__":
    main()
