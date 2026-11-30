"""GDP nowcasting engine: bridge equations, forecast combination and an honest out-of-sample evaluation.

Design rules (they follow from 'no overfitting, stand up to review'):
  * Every figure in a backtest is produced using only data dated before the target quarter (expanding window).
  * Indicator weights are chosen INSIDE each training window from that window's own recursive errors, so nothing
    about the quarter being forecast leaks into the choice of model.
  * Models are scored out of sample against a benchmark (historical mean of GDP growth) with a
    Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample correction), not by in-sample R-squared.
  * Known limitation, reported with every result: this version evaluates on final-vintage data. Revisions are not
    replayed until the vintage archive is long enough.
Horizons are defined by an as-of date (see ASOF) and by each input's PUBLICATION LAG, so a backtest only sees
  what had actually been released on that date. Lags are conservative estimates until checked against the ABS
  release calendar and the archived vintages (flagged lag_verified: false in the config).
"""
import numpy as np
import pandas as pd
from math import sqrt
from scipy import stats

# As-of date of each horizon, in days relative to the END of the target quarter:
#   prev: 60 days after quarter end (shortly before the ABS publishes GDP)
#   now:  16 days before quarter end (about 75 days into the target quarter)
#   next: 107 days before quarter end (about 75 days into the quarter before the target)
ASOF = {"prev": 60, "now": -16, "next": -107}

def horizon_def(horizon):
    """A horizon is a name ('prev', 'now', 'next') or an explicit (days_after_quarter_end, quarters_back) pair.
    The pair form is what the live nowcast uses, with today's actual distance from the target quarter."""
    if isinstance(horizon, tuple):
        return horizon
    return ASOF[horizon], (1 if horizon == "next" else 0)

def _end(p):
    return p.end_time.normalize()

def _available(spec, q, asof):
    """Months (monthly series) or the quarter itself (quarterly series) of quarter q already published at `asof`."""
    lag = pd.Timedelta(days=spec["lag_days"])
    if spec["freq"] == "Q":
        return [q] if _end(q) + lag <= asof else []
    ms = pd.period_range(q.asfreq("M", "start"), periods=3, freq="M")
    return [m for m in ms if _end(m) + lag <= asof]

def reference_shift(spec, horizon):
    """How many quarters back the series' reference quarter sits: 0 if the series already has data for the horizon's
    reference quarter, otherwise the smallest number of quarters back at which it does. Decided from the publication
    lag alone, on a fixed calendar, so the definition is identical for every historical quarter."""
    off, back = horizon_def(horizon)
    t = pd.Period("2010Q1", "Q"); asof = _end(t) + pd.Timedelta(days=off)
    ref = t - back
    for shift in range(0, 8):
        if _available(spec, ref - shift, asof):
            return shift
    return 8

def quarter_features(panel, specs, horizon):
    """Quarterly feature table for one horizon. For target quarter t the as-of date is end(t) + the horizon's offset.
    Each indicator contributes the average of the months of its reference quarter that were already PUBLISHED by
    then (publication lag = specs[name]['lag_days']). Nothing is imputed: no data means no feature."""
    cols = {}
    off, back = horizon_def(horizon)
    for name, s in panel.items():
        spec = specs[name]; shift = reference_shift(spec, horizon)
        first = s.index[0].asfreq("Q"); last = s.index[-1].asfreq("Q")
        idx = pd.period_range(first, last + 2, freq="Q")
        vals = {}
        for t in idx:
            asof = _end(t) + pd.Timedelta(days=off)
            r = t - back - shift
            avail = _available(spec, r, asof)
            if avail and all(m in s.index for m in avail):
                vals[t] = float(np.mean([s[m] for m in avail]))
        cols[name] = pd.Series(vals, dtype=float)
    return pd.DataFrame(cols)

def _ols(x, y):
    X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None); return b

def _bridge_forecasts(g, X, t, train_q, min_obs=None):
    """One-variable bridge regressions fitted on train_q, predicting quarter t. Returns {indicator: forecast}.
    min_obs: per-indicator minimum number of overlapping quarters (default 24)."""
    out = {}
    for c in X.columns:
        d = pd.concat([g.reindex(train_q), X[c].reindex(train_q)], axis=1).dropna()
        if len(d) < (min_obs or {}).get(c, 24) or t not in X.index or np.isnan(X.at[t, c]):
            continue
        b = _ols(d.iloc[:, 1].values, d.iloc[:, 0].values)
        out[c] = b[0] + b[1] * X.at[t, c]
    return out

def _weights(g, X, train_q, window=20, min_oos=None, shrink_k=10, min_obs=None):
    """Inverse-MSE weights from recursive pseudo-forecasts WITHIN the training sample only.
    A series with a short track record is not excluded, but its weight is scaled by n/(n+shrink_k), n being the
    number of out-of-sample quarters it has been scored on, so it earns influence as the evidence builds."""
    errs = {c: [] for c in X.columns}
    for t in train_q[-window:]:
        past = [q for q in train_q if q < t]
        for c, f in _bridge_forecasts(g, X, t, past, min_obs).items():
            if t in g.index and not np.isnan(g.at[t]):
                errs[c].append((g.at[t] - f) ** 2)
    mse = {c: (np.mean(e), len(e)) for c, e in errs.items() if len(e) >= (min_oos or {}).get(c, 8)}
    if not mse:
        return {}
    w = {c: (1.0 / m) * n / (n + shrink_k) for c, (m, n) in mse.items()}; s = sum(w.values())
    return {c: v / s for c, v in w.items()}

def nowcast_one(g, X, t, min_train=40, min_obs=None, min_oos=None):
    """Forecast of quarter t using only quarters before t. Returns (point, {indicator: weight}) or None."""
    train_q = [q for q in g.dropna().index if q < t]
    if len(train_q) < min_train:
        return None
    w = _weights(g, X, train_q, min_oos=min_oos, min_obs=min_obs)
    f = _bridge_forecasts(g, X, t, train_q, min_obs)
    use = {c: w[c] for c in f if c in w}
    if not use:
        return None
    s = sum(use.values())
    wn = {c: v / s for c, v in use.items()}
    return sum(f[c] * wn[c] for c in wn), wn

def backtest(g, panel, specs, horizon, start=None, min_train=40):
    """Expanding-window pseudo-real-time forecasts for one horizon. Returns a DataFrame of actual, model, benchmark."""
    X = quarter_features(panel, specs, horizon)
    min_obs = {k: v["min_quarters"] for k, v in specs.items() if "min_quarters" in v}
    min_oos = {k: v["min_oos"] for k, v in specs.items() if "min_oos" in v}
    rows = []
    for t in g.dropna().index:
        if start is not None and t < start:
            continue
        r = nowcast_one(g, X, t, min_train, min_obs, min_oos)
        if r is None:
            continue
        bench = g.loc[[q for q in g.dropna().index if q < t]].mean()
        rows.append((t, g.at[t], r[0], bench, len(r[1]), r[1]))
    return pd.DataFrame(rows, columns=["q", "actual", "model", "bench", "n_ind", "weights"]).set_index("q")

def live_nowcast(g, panel, specs, target, today, back=0, min_train=40):
    """Forecast of a not-yet-published quarter using exactly what has been published as of `today`."""
    off = (pd.Timestamp(today) - _end(target)).days
    X = quarter_features(panel, specs, (off, back))
    min_obs = {k: v["min_quarters"] for k, v in specs.items() if "min_quarters" in v}
    min_oos = {k: v["min_oos"] for k, v in specs.items() if "min_oos" in v}
    r = nowcast_one(g, X, target, min_train, min_obs, min_oos)
    return None if r is None else {"point": float(r[0]), "weights": r[1], "off": off, "back": back}

def dm_test(e1, e2, h=1):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction; squared-error loss. Positive stat favours model 2."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d)
    if n < 8:
        return np.nan, np.nan
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    hln = sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * dbar / sqrt(var)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), n - 1))

def _div(a, b):
    return float(a / b) if b else float("nan")

def score(bt):
    """Out-of-sample scorecard for one horizon against the historical-mean benchmark."""
    if len(bt) < 8:
        return None
    e, eb = bt["actual"] - bt["model"], bt["actual"] - bt["bench"]
    sse, sst = (e ** 2).sum(), ((bt["actual"] - bt["actual"].mean()) ** 2).sum()
    stat, p = dm_test(eb, e)
    rm, rb = sqrt((e ** 2).mean()), sqrt((eb ** 2).mean())
    corr = float(np.corrcoef(bt["actual"], bt["model"])[0, 1]) if bt["actual"].std() > 0 and bt["model"].std() > 0 else float("nan")
    return dict(n=int(len(bt)), rmse=float(rm), rmse_bench=float(rb), rel_rmse=_div(rm, rb), mae=float(e.abs().mean()),
                oos_r2=1 - _div(sse, sst) if sst else float("nan"), corr=corr, dm_stat=float(stat), dm_p=float(p))
