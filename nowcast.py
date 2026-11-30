"""GDP nowcasting engine: bridge equations, forecast combination and an honest out-of-sample evaluation.

Design rules (they follow from 'no overfitting, stand up to review'):
  * Every figure in a backtest is produced using only data dated before the target quarter (expanding window).
  * Indicator weights are chosen INSIDE each training window from that window's own recursive errors, so nothing
    about the quarter being forecast leaks into the choice of model.
  * Models are scored out of sample against a benchmark (historical mean of GDP growth) with a
    Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample correction), not by in-sample R-squared.
  * Known limitation, reported with every result: this version evaluates on final-vintage data. Revisions are not
    replayed until the vintage archive is long enough.
Horizon is defined by k = months of the target quarter already observed (0 to 3):
  prev: k=3 (quarter over, ABS not yet published), now: k=1 or 2 (quarter under way), next: k=0 (quarter not started).
"""
import numpy as np
import pandas as pd
from math import sqrt
from scipy import stats

HORIZONS = {"prev": 3, "now": 2, "next": 0}

def quarter_features(M, k):
    """Quarterly features from a monthly panel. Quarter q uses the average of the first k months of q
    (k=1..3), or, when k=0, the average of the preceding quarter (the latest complete information).
    A quarter is NaN for an indicator unless every month it needs is present, so nothing is imputed."""
    out = {}
    q0, q1 = M.index[0].asfreq("Q"), M.index[-1].asfreq("Q") + 1
    for q in pd.period_range(q0, q1, freq="Q"):
        src = q - 1 if k == 0 else q
        months = pd.period_range(src.asfreq("M", "start"), periods=3 if k == 0 else k, freq="M")
        if months[-1] > M.index[-1] or months[0] < M.index[0]:
            continue
        out[q] = M.loc[months].mean(skipna=False)
    return pd.DataFrame(out).T

def _ols(x, y):
    X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None); return b

def _bridge_forecasts(g, X, t, train_q):
    """One-variable bridge regressions fitted on train_q, predicting quarter t. Returns {indicator: forecast}."""
    out = {}
    for c in X.columns:
        d = pd.concat([g.reindex(train_q), X[c].reindex(train_q)], axis=1).dropna()
        if len(d) < 24 or t not in X.index or np.isnan(X.at[t, c]):
            continue
        b = _ols(d.iloc[:, 1].values, d.iloc[:, 0].values)
        out[c] = b[0] + b[1] * X.at[t, c]
    return out

def _weights(g, X, train_q, window=20, min_obs=8):
    """Inverse-MSE weights from recursive pseudo-forecasts WITHIN the training sample only."""
    errs = {c: [] for c in X.columns}
    for t in train_q[-window:]:
        past = [q for q in train_q if q < t]
        for c, f in _bridge_forecasts(g, X, t, past).items():
            if t in g.index and not np.isnan(g.at[t]):
                errs[c].append((g.at[t] - f) ** 2)
    mse = {c: np.mean(e) for c, e in errs.items() if len(e) >= min_obs}
    if not mse:
        return {}
    w = {c: 1.0 / v for c, v in mse.items()}; s = sum(w.values())
    return {c: v / s for c, v in w.items()}

def nowcast_one(g, X, t, min_train=40):
    """Forecast of quarter t using only quarters before t. Returns (point, sd_of_recent_errors, n_indicators) or None."""
    train_q = [q for q in g.dropna().index if q < t]
    if len(train_q) < min_train:
        return None
    w = _weights(g, X, train_q)
    f = _bridge_forecasts(g, X, t, train_q)
    use = {c: w[c] for c in f if c in w}
    if not use:
        return None
    s = sum(use.values())
    return sum(f[c] * v / s for c, v in use.items()), len(use)

def backtest(g, M, horizon, start=None, min_train=40):
    """Expanding-window pseudo-real-time forecasts for one horizon. Returns a DataFrame of actual, model, benchmark."""
    X = quarter_features(M, HORIZONS[horizon])
    rows = []
    for t in g.dropna().index:
        if start is not None and t < start:
            continue
        r = nowcast_one(g, X, t, min_train)
        if r is None:
            continue
        bench = g.loc[[q for q in g.dropna().index if q < t]].mean()
        rows.append((t, g.at[t], r[0], bench, r[1]))
    return pd.DataFrame(rows, columns=["q", "actual", "model", "bench", "n_ind"]).set_index("q")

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

def score(bt):
    """Out-of-sample scorecard for one horizon against the historical-mean benchmark."""
    if len(bt) < 8:
        return None
    e, eb = bt["actual"] - bt["model"], bt["actual"] - bt["bench"]
    sse, sst = (e ** 2).sum(), ((bt["actual"] - bt["actual"].mean()) ** 2).sum()
    stat, p = dm_test(eb, e)
    return dict(n=int(len(bt)), rmse=float(sqrt((e ** 2).mean())), rmse_bench=float(sqrt((eb ** 2).mean())),
                rel_rmse=float(sqrt((e ** 2).mean()) / sqrt((eb ** 2).mean())), mae=float(e.abs().mean()),
                oos_r2=float(1 - sse / sst), corr=float(np.corrcoef(bt["actual"], bt["model"])[0, 1]),
                dm_stat=float(stat), dm_p=float(p))
