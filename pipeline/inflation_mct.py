"""Multivariate core inflation trend for Australia, after the New York Fed's Multivariate Core Trend (MCT).

The MCT's central idea is that some parts of the CPI carry persistent inflation and others mostly carry noise, so the trend should
be built sector by sector rather than from one aggregate. This version (v1) does that with the 11 ABS CPI expenditure groups:
  1. each group's quarterly inflation (seasonally adjusted where the ABS publishes it, otherwise original), annualised, gets its own
     local-level trend, with its own signal-to-noise ratio estimated by maximum likelihood in real time (inflation_trend.kalman);
  2. the groups are combined with the weights the ABS itself uses: estimated each quarter by non-negative least squares of headline
     CPI on the group changes over the previous 12 quarters (the CPI is a weighted sum of its groups, so this recovers the effective
     weights; the fit is reported as a check);
  3. the multivariate trend is the weighted sum of group trends, and each group's contribution is published.
What it leaves out relative to the NY Fed model: a common factor across sectors and stochastic volatility. Every value in the history is
the real-time estimate (no look-ahead). It is judged, like the univariate trend, as a forecast of the following four quarters."""
import re
import numpy as np, pandas as pd
from scipy.optimize import nnls
from . import abs_api, inflation_trend as U

GROUPS = ["Food and non-alcoholic beverages", "Alcohol and tobacco", "Clothing and footwear", "Housing",
          "Furnishings, household equipment and services", "Health", "Transport", "Communication", "Recreation and culture",
          "Education", "Insurance and financial services"]
HEADLINE = "All groups CPI"
# ABS CPI index codes for the 11 groups, read from the ABS main CPI flow on 3 Dec 2026 (the group codes are not contiguous, and
# Communication and Education share their names with a sub-group and an expenditure class, so they must be matched by code).
CODES = {"Food and non-alcoholic beverages": "20001", "Clothing and footwear": "20002", "Housing": "20003",
         "Furnishings, household equipment and services": "20004", "Transport": "20005", "Alcohol and tobacco": "20006",
         "Health": "115486", "Communication": "115488", "Recreation and culture": "115489", "Education": "115493",
         "Insurance and financial services": "126670", "All groups CPI": "10001"}
# The quarterly CPI flow seasonally adjusts only the headline, trimmed mean and weighted median (first live run, 3 Dec 2026), so the
# groups are taken as ORIGINAL series and their seasonality is removed in real time (see deseasonalise). Weights come from the
# original headline, which is an exact weighted sum of the original groups.
# Second live run: in CPI_Q the % change measure exists only for those three adjusted series, so the groups are read as INDEX
# NUMBERS (measure 1) and their quarterly % change is computed here.
# Third live run: CPI_Q holds only SEASONALLY ADJUSTED index numbers (the seasonal expenditure classes plus three headline
# measures); the 11 groups are not there. The original group indexes are looked for in the main CPI flow, quarterly. Every
# source is tried and the first that holds a group is used; the error lists what each source returned.
SOURCES = [("CPI", "1...50.Q"), ("CPI", "1..10..Q"), ("CPI_Q", "1..10..Q"), ("CPI_Q", "1...50.Q")]
WEIGHT_WINDOW = 12
SEASONAL_YEARS = 5

def _pick(raw, name, code=None):
    """The original (unadjusted) series for a CPI index, matched on its exact label, and on its code when known: some groups share
    their name with an expenditure class inside them (e.g. Communication, Education), so the name alone matches two series."""
    errs = []
    term = f"| {code}: {name} |" if code else f": {name} |"
    for extra in (["Original"], ["Weighted average of eight capital cities", "Original"], []):
        try:
            return abs_api.select_series(raw, [term] + extra, [], "Q")
        except Exception as e:
            errs.append(str(e)[:150])
    raise RuntimeError(" / ".join(errs))

def _labels(raw, dim="INDEX"):
    import io
    df = pd.read_csv(io.BytesIO(raw), dtype=str)
    col = next((c for c in df.columns if c.upper().startswith(dim)), None)
    if col is None:
        return [f"no {dim} column; columns: {list(df.columns)[:12]}"]
    return sorted(df[col].dropna().unique())[:400]

def deseasonalise(y, years=SEASONAL_YEARS):
    """Real-time seasonal adjustment of a quarterly % change: subtract, for each quarter, the average amount by which the same quarter
    of the year exceeded its centred four-quarter average over the previous `years` years. Uses only quarters at least two quarters old."""
    y = y.dropna()
    c = (y.rolling(4, center=True).mean() + y.rolling(4, center=True).mean().shift(-1)) / 2      # centred 2x4 average
    dev = y - c
    out = {}
    for t in y.index:
        past = [t - 4 * k for k in range(1, years + 1)]
        vals = [dev.get(p) for p in past if p in dev.index and dev.get(p) == dev.get(p)]
        if len(vals) >= 3: out[t] = y[t] - float(np.mean(vals))
    return pd.Series(out, dtype=float)

def fetch():
    raws, errs = [], []
    for flow, key in SOURCES:
        try:
            raws.append((flow, key, abs_api.fetch_csv(flow, key, start="1976")[1]))
        except Exception as e:
            errs.append(f"{flow}/{key}: {str(e)[:160]}")
    if not raws:
        raise RuntimeError("quarterly CPI groups not downloadable: " + " | ".join(errs))
    series, idents, basis, why = {}, {}, {}, {}
    # Fourth live run: the main CPI flow (original, quarterly, Australia) holds the groups, but two of the 11 names have changed.
    # So the groups are taken from the data: every index with a group-level code (200xx) in the source that holds the headline.
    names = list(GROUPS); source_labels = []; codes = dict(CODES)
    for flow, key, raw in raws:
        labs = _labels(raw)
        if any(l.startswith("10001:") for l in labs):
            found = [l.split(": ", 1)[1] for l in labs if re.fullmatch(r"200\d\d", l.split(":")[0])]
            known = [n for n in GROUPS if any(l.split(": ", 1)[-1] == n for l in labs)]
            names = list(dict.fromkeys(found + known)) or names              # group-level codes plus any known group name
            codes.update({l.split(": ", 1)[1]: l.split(":")[0] for l in labs if re.fullmatch(r"200\d\d", l.split(":")[0])})
            source_labels = labs
            break
    for name in names + [HEADLINE]:
        for flow, key, raw in raws:
            try:
                try:
                    lvl, ident = _pick(raw, name, codes.get(name))
                except Exception:
                    lvl, ident = _pick(raw, name)
                lvl = lvl.sort_index()
                series[name] = (100 * (lvl / lvl.shift(1) - 1)).dropna(); idents[name] = f"{flow} {ident}"; basis[name] = "ORIG"
                break
            except Exception as e:
                why[name] = str(e)[:200]
    missing = [n for n in names + [HEADLINE] if n not in series]
    if missing:
        seen = "; ".join(f"{flow}/{key}: TSEST {_labels(raw, 'TSEST')}, REGION {_labels(raw, 'REGION')[:6]}, FREQ {_labels(raw, 'FREQ')}, "
                         f"{len(_labels(raw))} indexes incl. {[l for l in _labels(raw) if l.split(':')[0] in ('10001', '20001', '20004', '20007')]}"
                         for flow, key, raw in raws)
        msg = (f"CPI groups not found ({len(missing)}): {missing}. Reasons: {[why.get(m) for m in missing]}. "
               f"ALL INDEX LABELS in the headline source: {source_labels}. Sources: {seen}. Failed downloads: {errs}")
        print(msg)
        raise RuntimeError(msg)
    idents["_source_labels"] = source_labels
    return series, idents, basis

def weights_at(Y, h, t, window=WEIGHT_WINDOW):
    """Effective group weights at quarter t: NNLS of headline on groups over the `window` quarters ending at t, normalised to 1."""
    idx = [q for q in Y.index if q <= t][-window:]
    A, b = Y.loc[idx].values, h.loc[idx].values
    if len(idx) < window or np.isnan(A).any() or np.isnan(b).any(): return None, None
    w, _ = nnls(A, b)
    fit = float(np.sqrt(np.mean((A @ w - b) ** 2)))
    if w.sum() <= 0: return None, None
    return pd.Series(w / w.sum(), index=Y.columns), fit

def build(series, basis=None, min_obs=U.MIN_OBS):
    GROUPS = [k for k in series if k != HEADLINE]                    # whatever groups the ABS publishes
    Y = pd.DataFrame({g: series[g] for g in GROUPS}).dropna()        # original: used to recover the weights exactly
    h = series[HEADLINE].reindex(Y.index)
    Ysa = pd.DataFrame({g: deseasonalise(Y[g]) if (basis or {}).get(g) == "ORIG" else Y[g] for g in GROUPS}).dropna()
    ann = U.annualise(Ysa, 4)
    trends = {g: U.real_time_trend(ann[g], min_obs=min_obs)["trend"] for g in GROUPS}
    T = pd.DataFrame(trends).dropna()
    rows, contrib_last, w_last, fits = [], None, None, []
    for t in T.index:
        w, fit = weights_at(Y, h, t)
        if w is None: continue
        fits.append(fit)
        c = w * T.loc[t]
        rows.append((t, float(c.sum())))
        contrib_last, w_last = c, w
    if not rows:
        raise RuntimeError("not enough overlapping history for the multivariate trend")
    mct = pd.Series(dict(rows))
    tr_tm = None
    out = {"status": "ok", "quarter": str(mct.index[-1]), "trend": round(float(mct.iloc[-1]), 2),
           "history": [[str(q), round(float(v), 2)] for q, v in mct.items()],
           "sectors": [{"group": g, "weight": round(float(w_last[g]), 3), "trend": round(float(T.iloc[-1][g]), 2),
                        "contribution": round(float(contrib_last[g]), 2), "basis": (basis or {}).get(g)} for g in GROUPS],
           "weight_fit_rmse": round(float(np.median(fits)), 3),
           "method": "Sector-by-sector trends for the 11 CPI groups (local-level, real time; group seasonality removed in real time from five years of past quarters), combined with the CPI's effective weights "
                     "recovered by non-negative least squares on the previous 12 quarters. After the NY Fed Multivariate Core Trend, "
                     "without its common factor and stochastic volatility."}
    # track record on headline CPI, for both this trend and the univariate one is attached by the caller
    out["_series"] = mct
    # The groups must add up to the headline. If some are missing (renamed or recoded by the ABS), the recovered weights are
    # distorted (each found group absorbs the missing ones), so the result is withheld from the dashboard until fixed.
    if len(GROUPS) < 11 or out["weight_fit_rmse"] > 0.05:
        out["status"] = "incomplete"
        out["reason"] = (f"{len(GROUPS)} CPI groups found (11 expected) and the recovered weights reproduce headline CPI to within "
                         f"{out['weight_fit_rmse']} points a quarter (should be near zero); withheld until the group list is complete")
    return out

def track(target_q, trend):
    """Forecast record of a trend for the next four quarters of a target (quarterly % change)."""
    rt = pd.DataFrame({"trend": trend})
    tr, _ = U.track_record(target_q.dropna(), rt)
    return tr
