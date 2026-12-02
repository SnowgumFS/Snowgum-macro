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
import numpy as np, pandas as pd
from scipy.optimize import nnls
from . import abs_api, inflation_trend as U

GROUPS = ["Food and non-alcoholic beverages", "Alcohol and tobacco", "Clothing and footwear", "Housing",
          "Furnishings, household equipment and services", "Health", "Transport", "Communication", "Recreation and culture",
          "Education", "Insurance and financial services"]
HEADLINE = "All groups CPI"
# ABS CPI index codes for the 11 groups and the headline, used when label matching fails (checked against the series identity returned)
CODES = dict(zip(GROUPS, [f"200{n:02d}" for n in range(1, 12)])) | {HEADLINE: "10001"}
KEYS = {"SA": "2..20.50.Q", "ORIG": "2..10.50.Q"}        # MEASURE.INDEX.TSEST.REGION.FREQ: % change from previous period, all indexes
WEIGHT_WINDOW = 12

def _pick(raw, name):
    s, ident = abs_api.select_series(raw, [f": {name} |"], [], "Q")
    return s, ident

def _labels(raw):
    import io
    df = pd.read_csv(io.BytesIO(raw), dtype=str)
    col = next((c for c in df.columns if c.upper().startswith("INDEX")), None)
    if col is None:
        return [f"no INDEX column; columns: {list(df.columns)[:12]}"]
    return sorted(df[col].dropna().unique())[:80]

def fetch():
    raws = {}
    for k, key in KEYS.items():
        try:
            raws[k] = abs_api.fetch_csv("CPI_Q", key, start="1976")[1]
        except Exception as e:
            print(f"CPI_Q {key} failed: {e}")
    series, idents, basis, why = {}, {}, {}, {}
    for name in GROUPS + [HEADLINE]:
        for k in ("SA", "ORIG"):                                   # 1. by label in the bulk download
            if k not in raws: continue
            try:
                series[name], idents[name] = _pick(raws[k], name); basis[name] = k; break
            except Exception as e:
                why[name] = str(e)[:200]
        if name in series: continue
        for k, ts in (("SA", "20"), ("ORIG", "10")):              # 2. by ABS index code, one series per request
            try:
                raw = abs_api.fetch_csv("CPI_Q", f"2.{CODES[name]}.{ts}.50.Q", start="1976")[1]
                s_, ident = abs_api.select_series(raw, [CODES[name]], [], "Q")
                if name.split(",")[0].split(" and ")[0].lower() not in ident.lower():
                    raise RuntimeError(f"code {CODES[name]} is '{ident}', not {name}")
                series[name], idents[name], basis[name] = s_, ident, k; break
            except Exception as e:
                why[name] = why.get(name, "") + f" | code {CODES[name]}/{ts}: {str(e)[:160]}"
    missing = [n for n in GROUPS + [HEADLINE] if n not in series]
    if missing:
        labels = _labels(raws["SA"]) if "SA" in raws else []
        msg = f"CPI groups not found ({len(missing)}): {missing}. INDEX labels in the SA download: {labels}. First reason: {why.get(missing[0])}"
        print(msg)                                                 # full text in the workflow log
        raise RuntimeError(msg)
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
    Y = pd.DataFrame({g: series[g] for g in GROUPS}).dropna()
    h = series[HEADLINE].reindex(Y.index)
    ann = U.annualise(Y, 4)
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
           "method": "Sector-by-sector trends for the 11 CPI groups (local-level, real time), combined with the CPI's effective weights "
                     "recovered by non-negative least squares on the previous 12 quarters. After the NY Fed Multivariate Core Trend, "
                     "without its common factor and stochastic volatility."}
    # track record on headline CPI, for both this trend and the univariate one is attached by the caller
    out["_series"] = mct
    return out

def track(target_q, trend):
    """Forecast record of a trend for the next four quarters of a target (quarterly % change)."""
    rt = pd.DataFrame({"trend": trend})
    tr, _ = U.track_record(target_q.dropna(), rt)
    return tr
