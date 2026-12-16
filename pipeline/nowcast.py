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
#   prev: 62 days after quarter end, the day before the ABS publishes GDP (GDP came out 63 days after quarter end for Sep 2025, 3 Dec 2025,
#         and Sep 2026, 2 Dec 2026). This is the last moment before the print, so the estimate uses everything released before it:
#         construction work done (~56 days), private capex (~58 days) and business indicators incl. inventories (~61 days).
#   now:  16 days before quarter end (about 75 days into the target quarter)
#   next: 107 days before quarter end (about 75 days into the quarter before the target)
ASOF = {"prev": 62, "now": -16, "next": -107}

def horizon_def(horizon):
    """A horizon is a name ('prev', 'now', 'next') or an explicit (days_after_quarter_end, quarters_back) pair.
    The pair form is what the live nowcast uses, with today's actual distance from the target quarter."""
    if isinstance(horizon, tuple):
        return horizon
    return ASOF[horizon], (1 if horizon == "next" else 0)

GDP_LAG = 63          # days after quarter end that the ABS publishes GDP: verified for Sep 2025 (3 Dec 2025) and Sep 2026 (2 Dec 2026)

def gdp_age(off, t):
    """Quarters back from target t of the latest GDP quarter already published at end(t)+off."""
    asof = _end(t) + pd.Timedelta(days=off)
    for k in range(1, 12):
        if _end(t - k) + pd.Timedelta(days=GDP_LAG) <= asof:
            return k
    return 12

def anchor_series(g, k, window=12, exclude=None):
    """Mean of the last `window` GDP growth quarters that were published when a forecast of quarter t is made,
    k quarters earlier than t. A regime-adaptive replacement for the long-run mean as the forecast's starting point.
    exclude=(first, last) skips those quarters (the pandemic), so the mean is of the last `window` NORMAL quarters rather than
    being dragged by a -7% and a +3% print for the following three years."""
    ext = g.reindex(pd.period_range(g.index[0], g.index[-1] + 4, freq="Q"))
    if exclude is None:
        return ext.shift(k).rolling(window, min_periods=window).mean()
    v = ext[(ext.index < exclude[0]) | (ext.index > exclude[1])].dropna()
    m = v.rolling(window, min_periods=window).mean().reindex(ext.index).ffill()
    m[m.index > g.dropna().index[-1]] = np.nan                     # nothing is known beyond the last published quarter
    return m.shift(k)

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

def _multi_forecast(y, X, t, train_q, method, groups=None, min_obs=None):
    """Multivariate forecasts using every indicator available at t. Returns (forecast, {group_or_indicator: weight}) or None.
    ridge:  all standardised indicators, shrunk (penalty = number of indicators).
    factor: a diffusion index. Indicators are grouped (activity, labour, financial, surveys...); each group is summarised by its
            first principal component, estimated on the training window only, and growth is regressed on the group factors."""
    if t not in X.index:
        return None
    cols = [c for c in X.columns if not np.isnan(X.at[t, c])]
    if not cols:
        return None
    D = pd.concat([y.reindex(train_q).rename("__y")] + [X[c].reindex(train_q) for c in cols], axis=1)
    mo = lambda c: (min_obs or {}).get(c, 24)
    while cols:
        d = D[["__y"] + cols].dropna()
        if len(d) >= max(20, max(mo(c) for c in cols)):
            break
        cols.remove(min(cols, key=lambda c: D[c].notna().sum()))      # drop the shortest-history indicator and retry
    if not cols:
        return None
    Z = d[cols]; mu, sd = Z.mean(), Z.std().replace(0, 1.0)
    Zs, zt, yv = (Z - mu) / sd, (X.loc[t, cols] - mu) / sd, d["__y"].values
    if method == "ridge":
        M = Zs.values; lam = float(len(cols))
        b = np.linalg.solve(M.T @ M + lam * np.eye(len(cols)), M.T @ (yv - yv.mean()))
        return float(yv.mean() + zt.values @ b), {c: 1.0 / len(cols) for c in cols}
    if method == "ridge_cv":
        # ridge with the penalty chosen by leave-one-out cross-validation INSIDE the training window (closed form via the hat matrix)
        M = Zs.values; yc = yv - yv.mean()
        U, sv, Vt = np.linalg.svd(M, full_matrices=False); Uy = U.T @ yc
        best = None
        for lam in np.logspace(-1, 4, 26):
            dsh = sv ** 2 / (sv ** 2 + lam); hat = ((U ** 2) * dsh).sum(axis=1)
            loo = (yc - U @ (dsh * Uy)) / (1 - hat)
            mse = float(np.mean(loo ** 2))
            if best is None or mse < best[0]: best = (mse, lam)
        b = Vt.T @ ((sv / (sv ** 2 + best[1])) * Uy)
        a = np.abs(b); w = a / a.sum() if a.sum() > 0 else np.full(len(cols), 1.0 / len(cols))
        return float(yv.mean() + zt.values @ b), dict(zip(cols, map(float, w)))
    if method == "pls":
        # one SUPERVISED diffusion index: the weights are the covariance of each standardised indicator with growth (partial least squares,
        # one component), so the index is built to track GDP rather than to summarise the indicators' own variation (which is what PCA does)
        M = Zs.values; yc = yv - yv.mean()
        w = M.T @ yc; nrm = np.linalg.norm(w)
        if nrm == 0:
            return float(yv.mean()), {c: 1.0 / len(cols) for c in cols}
        w = w / nrm; score = M @ w; slope = float(score @ yc / (score @ score))
        a = np.abs(w)
        return float(yv.mean() + slope * (zt.values @ w)), dict(zip(cols, map(float, a / a.sum())))
    grp = {}
    for c in cols:
        grp.setdefault((groups or {}).get(c, "all"), []).append(c)
    F, ft = [], []
    for cs in grp.values():
        M = Zs[cs].values
        v = np.array([1.0]) if len(cs) == 1 else np.linalg.svd(M, full_matrices=False)[2][0]
        f = M @ v
        if np.corrcoef(f, yv)[0, 1] < 0:
            v, f = -v, -f
        F.append(f); ft.append(float(zt[cs].values @ v))
    b = _ols(np.column_stack(F), yv)
    return float(b[0] + b[1:] @ np.array(ft)), {k: 1.0 / len(grp) for k in grp}

def _weights(g, X, train_q, window=20, min_oos=None, shrink_k=10, min_obs=None, skill=False):
    """Weights from recursive pseudo-forecasts WITHIN the training sample only.
    Default (inverse-MSE): w proportional to 1/MSE. When every indicator is only weakly informative the MSEs are nearly equal, so the weights are
    nearly equal and a good indicator is diluted by the poor ones (it was getting about 6% of the weight among 17).
    skill=True: w proportional to max(0, 1 - MSE_indicator / MSE_baseline), the indicator's out-of-sample skill over simply forecasting the baseline.
    An indicator with no skill gets ZERO weight, and a good one keeps most of its weight. If none has skill the result is {} (forecast = baseline).
    A series with a short track record is not excluded, but its weight is scaled by n/(n+shrink_k), n being the
    number of out-of-sample quarters it has been scored on, so it earns influence as the evidence builds."""
    errs = {c: [] for c in X.columns}; base_errs = []
    for t in train_q[-window:]:
        past = [q for q in train_q if q < t]
        if t in g.index and not np.isnan(g.at[t]):
            base_errs.append((g.at[t] - g.reindex(past).mean()) ** 2)
        for c, f in _bridge_forecasts(g, X, t, past, min_obs).items():
            if t in g.index and not np.isnan(g.at[t]):
                errs[c].append((g.at[t] - f) ** 2)
    mse = {c: (np.mean(e), len(e)) for c, e in errs.items() if len(e) >= (min_oos or {}).get(c, 8)}
    if not mse:
        return {}
    if skill:
        mb = float(np.mean(base_errs)) if base_errs else float("nan")
        w = {c: max(0.0, 1.0 - m / mb) * n / (n + shrink_k) for c, (m, n) in mse.items()} if mb > 0 else {}
        w = {c: v for c, v in w.items() if v > 0}
    else:
        w = {c: (1.0 / m) * n / (n + shrink_k) for c, (m, n) in mse.items()}
    s = sum(w.values())
    return {c: v / s for c, v in w.items()} if s > 0 else {}

def _winsorise(X, train_q, k):
    """Clip every indicator to its training-window mean +/- k standard deviations (training window only), so one freak print
    (a -17% lending quarter, a +46% vacancies quarter) cannot set a coefficient."""
    Xc = X.copy()
    for c in X.columns:
        v = X[c].reindex(train_q).dropna()
        if len(v) > 5 and v.std() > 0:
            Xc[c] = X[c].clip(v.mean() - k * v.std(), v.mean() + k * v.std())
    return Xc

def _in(q, span):
    return span is not None and span[0] <= q <= span[1]

def nowcast_one(g, X, t, min_train=40, min_obs=None, min_oos=None, A=None, method="combo", groups=None,
                exclude=None, trend=None, age=None, train_window=None, winsor=None):
    """Forecast of quarter t using only what was published before t. Returns (point, {indicator: weight}) or None.
    Starting point ('baseline'): the anchor series A (rolling mean of recent published quarters), or an OLS linear TREND fitted to the
    training quarters (trend={'window': N or None}), or, with neither, the training mean. The indicators then explain growth RELATIVE
    to that baseline and the baseline is added back.
      exclude=(first, last): quarters kept OUT of every estimation step (the pandemic), though they are still scored.
      age: quarters between t and the latest published GDP quarter at the as-of date (training stops there; a quarter not yet
           published cannot be used to fit the model).
      train_window: fit on only the most recent N usable quarters (the volatility of GDP growth has fallen by about three quarters since the 1980s).
      winsor: clip indicators to mean +/- winsor standard deviations of the training window.
      method 'baseline' returns the baseline itself (a benchmark with no indicators)."""
    train_q = [q for q in g.dropna().index if q <= (t - age if age else t - 1) and not _in(q, exclude)]
    if train_window:
        train_q = train_q[-train_window:]
    if len(train_q) < min_train:
        return None
    y, base = g, 0.0
    if A is not None:
        if np.isnan(A.get(t, np.nan)):
            return None
        y, base = g - A.reindex(g.index), float(A[t])
        train_q = [q for q in train_q if not np.isnan(y.get(q, np.nan))]
        if len(train_q) < min_train - 12:
            return None
    elif trend is not None:
        tq = train_q[-trend["window"]:] if trend.get("window") else train_q
        o = np.array([q.ordinal for q in tq], float); c = o.mean()
        slope, icpt = np.polyfit(o - c, g.reindex(tq).values, 1)
        line = lambda qs: icpt + slope * (np.array([q.ordinal for q in qs], float) - c)
        y, base = g - pd.Series(line(g.index), index=g.index), float(line([t])[0])
    if method == "baseline":
        return (base if (A is not None or trend is not None) else float(g.reindex(train_q).mean())), {"baseline": 1.0}
    if winsor:
        X = _winsorise(X, train_q, winsor)
    if method not in ("combo", "combo_skill"):
        r = _multi_forecast(y, X, t, train_q, method, groups, min_obs)
        return None if r is None else (r[0] + base, r[1])
    w = _weights(y, X, train_q, min_oos=min_oos, min_obs=min_obs, skill=(method == "combo_skill"))
    f = _bridge_forecasts(y, X, t, train_q, min_obs)
    use = {c: w[c] for c in f if c in w}
    if not use:
        if method == "combo_skill" and w == {} and f:
            return base + float(y.reindex(train_q).mean()), {"baseline": 1.0}       # no indicator has shown skill: forecast the baseline
        return None
    s = sum(use.values())
    wn = {c: v / s for c, v in use.items()}
    return sum(f[c] * wn[c] for c in wn) + base, wn

def backtest(g, panel, specs, horizon, start=None, min_train=40, anchor=None, method="combo",
             exclude=None, trend=None, train_window=None, winsor=None, only=None):
    """Expanding-window pseudo-real-time forecasts for one horizon. Returns a DataFrame of actual, model and benchmarks.
    bench = historical mean of the published, non-excluded quarters; bench_roll = the rolling-mean anchor (a stronger benchmark in a changing economy).
    only=(names...) restricts the model to those indicators (a stand-alone single-indicator benchmark)."""
    X = quarter_features(panel, specs, horizon)
    if only:
        X = X[[c for c in only if c in X.columns]]
    min_obs = {k: v["min_quarters"] for k, v in specs.items() if "min_quarters" in v}
    min_oos = {k: v["min_oos"] for k, v in specs.items() if "min_oos" in v}
    groups = {k: v["group"] for k, v in specs.items() if "group" in v}
    off, back = horizon_def(horizon)
    k = gdp_age(off, pd.Period("2010Q1", "Q"))
    A = anchor_series(g, k, anchor or 12, exclude)
    rows = []
    for t in g.dropna().index:
        if start is not None and t < start:
            continue
        r = nowcast_one(g, X, t, min_train, min_obs, min_oos, A if anchor else None, method, groups, exclude, trend, k, train_window, winsor)
        if r is None:
            continue
        bench = g.loc[[q for q in g.dropna().index if q <= t - k and not _in(q, exclude)]].mean()
        rows.append((t, g.at[t], r[0], bench, A.get(t, np.nan), len(r[1]), r[1]))
    return pd.DataFrame(rows, columns=["q", "actual", "model", "bench", "bench_roll", "n_ind", "weights"]).set_index("q")

def live_nowcast(g, panel, specs, target, today, back=0, min_train=40, anchor=None, method="combo",
                 exclude=None, trend=None, train_window=None, winsor=None, only=None, ragged=True):
    """Forecast of a not-yet-published quarter using exactly what has been published as of `today`.
    ragged=True (the default for live use): features come from what the data actually contain today (see quarter_features_live),
    so no release-date assumption is involved. ragged=False reproduces the backtest's calendar-based information set."""
    off = (pd.Timestamp(today) - _end(target)).days
    X = quarter_features_live(panel, specs, target, back) if ragged else quarter_features(panel, specs, (off, back))
    if only:
        X = X[[c for c in only if c in X.columns]]
    min_obs = {k: v["min_quarters"] for k, v in specs.items() if "min_quarters" in v}
    min_oos = {k: v["min_oos"] for k, v in specs.items() if "min_oos" in v}
    age = (target.ordinal - g.index[-1].ordinal) if ragged else gdp_age(off, target)    # live: quarters since the last GDP actually published
    A = anchor_series(g, age, anchor, exclude) if anchor else None
    groups = {k: v["group"] for k, v in specs.items() if "group" in v}
    r = nowcast_one(g, X, target, min_train, min_obs, min_oos, A, method, groups, exclude, trend, None, train_window, winsor)
    return None if r is None else {"point": float(r[0]), "weights": r[1], "off": off, "back": back,
                                   "anchor": None if A is None else float(A[target])}

DM_H = {"prev": 1, "now": 1, "next": 2}      # forecast horizon in quarters: how far the target is past the latest GDP published at the as-of date

def dm_test(e1, e2, h=1):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction; squared-error loss. Positive stat favours model 2.
    h = the forecast horizon in periods. Errors of h-step forecasts made every period overlap, so they are correlated up to lag h-1;
    leaving h at 1 for them understates the variance and overstates significance. The variance uses the h-1 autocovariances with equal
    weight; if that is not positive (possible in small samples) it falls back to Newey-West (Bartlett) weights, which cannot be negative."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d)
    if n < max(8, 2 * h):
        return np.nan, np.nan
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0 and h > 1:
        var = (gam[0] + 2 * sum((1 - k / h) * gam[k] * (n - k) / n for k in range(1, h))) / n      # divisor n: needed for non-negativity
    if var <= 0:
        return np.nan, np.nan
    hln = sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * dbar / sqrt(var)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), n - 1))

def _div(a, b):
    return float(a / b) if b else float("nan")

def score(bt, h=1):
    """Out-of-sample scorecard for one horizon against two benchmarks: the expanding historical mean and,
    where available, the rolling-mean anchor (the harder test). h = forecast horizon in quarters for the significance tests (DM_H)."""
    if len(bt) < 8:
        return None
    e, eb = bt["actual"] - bt["model"], bt["actual"] - bt["bench"]
    sse, sst = (e ** 2).sum(), ((bt["actual"] - bt["actual"].mean()) ** 2).sum()
    stat, p = dm_test(eb, e, h=h)
    rm, rb = sqrt((e ** 2).mean()), sqrt((eb ** 2).mean())
    corr = float(np.corrcoef(bt["actual"], bt["model"])[0, 1]) if bt["actual"].std() > 0 and bt["model"].std() > 0 else float("nan")
    out = dict(n=int(len(bt)), rmse=float(rm), rmse_bench=float(rb), rel_rmse=_div(rm, rb), mae=float(e.abs().mean()),
               oos_r2=1 - _div(sse, sst) if sst else float("nan"), corr=corr, dm_stat=float(stat), dm_p=float(p),
               bias=float((bt["model"] - bt["actual"]).mean()))
    ok = bt["bench_roll"].notna() if "bench_roll" in bt else None
    if ok is not None and ok.sum() >= 8:
        er = (bt["actual"] - bt["bench_roll"])[ok]
        sr, pr = dm_test(er, e[ok], h=h)
        out.update(rmse_roll=float(sqrt((er ** 2).mean())), rel_rmse_roll=_div(rm if ok.all() else sqrt((e[ok] ** 2).mean()), sqrt((er ** 2).mean())), dm_p_roll=float(pr))
    return out


def compound(qoq):
    """Through-the-year growth (%) from four quarterly changes (%)."""
    return (np.prod([1 + x / 100 for x in qoq]) - 1) * 100

def yoy_table(g, bt, bt_now=None, age=1):
    """Year-on-year version of a quarterly backtest. For target t the three earlier quarters are the PUBLISHED ones at
    the as-of date; if the latest earlier quarter is not yet published (age 2) its own current-quarter nowcast stands in.
    Returns actual YoY, model YoY and the persistence benchmark (latest published YoY carried forward)."""
    rows = []
    for t in bt.index:
        prior = [t - 3, t - 2, t - 1]
        if age >= 2:
            if bt_now is None or (t - 1) not in bt_now.index:
                continue
            vals = [g.get(prior[0]), g.get(prior[1]), bt_now.at[t - 1, "model"]]
        else:
            vals = [g.get(q) for q in prior]
        if any(v is None or np.isnan(v) for v in vals):
            continue
        last_pub = t - age
        try:
            pers = compound([g[last_pub - 3], g[last_pub - 2], g[last_pub - 1], g[last_pub]])
            act = compound([g[t - 3], g[t - 2], g[t - 1], g[t]])
        except KeyError:
            continue
        rows.append((t, act, compound(vals + [bt.at[t, "model"]]), pers))
    return pd.DataFrame(rows, columns=["q", "actual", "model", "bench"]).set_index("q")

def _present(s, q, freq):
    """Periods of quarter q actually present in series s (the data as fetched today, so 'present' means 'published')."""
    if freq == "Q":
        return [q] if q in s.index else []
    return [m for m in pd.period_range(q.asfreq("M", "start"), periods=3, freq="M") if m in s.index]

def quarter_features_live(panel, specs, target, back=0, max_shift=8):
    """Live feature table built from the RAGGED EDGE of the data itself, not from assumed release dates.
    For each indicator, look at what has actually been published for the target's reference quarter (target - back):
    if, say, two of its three months are out, the feature for the target is the average of those two months, and every
    historical training row is built the same way (the first two months of its own reference quarter). If nothing has been
    published for that quarter yet, step back a quarter at a time until something has. So the live estimate uses
    everything released up to today and the model is estimated on exactly the same information pattern, whatever the
    release calendar did this quarter. Daily refreshes therefore pick up each release the day it lands."""
    cols = {}
    for name, s in panel.items():
        freq = specs[name]["freq"]
        ref = target - back
        for shift in range(max_shift):
            got = _present(s, ref - shift, freq)
            if got: break
        else:
            continue
        n = len(got)
        vals = {}
        first = s.index[0].asfreq("Q")
        for t in pd.period_range(first, target, freq="Q"):
            r = t - back - shift
            if freq == "Q":
                if r in s.index: vals[t] = float(s[r])
            else:
                ms = list(pd.period_range(r.asfreq("M", "start"), periods=3, freq="M"))[:n]
                if t == target: ms = got                      # the live row: exactly what is out today
                if all(m in s.index for m in ms): vals[t] = float(np.mean([s[m] for m in ms]))
        cols[name] = pd.Series(vals, dtype=float)
    return pd.DataFrame(cols)

def profile(g, panel, specs, offsets, start=None, anchor=12, method="combo", exclude=None, fit_exclude=None, **kw):
    """Forecast accuracy against days relative to the end of the target quarter: how error shrinks as data arrive.
    exclude = quarters left out of the SCORE; fit_exclude = quarters left out of the model's estimation; other options go to backtest."""
    out = []
    for off in offsets:
        back = 0 if off >= -46 else 1
        bt = backtest(g, panel, specs, (off, back), start=start, anchor=anchor, method=method, exclude=fit_exclude, **kw)
        if exclude is not None:
            bt = bt[(bt.index < exclude[0]) | (bt.index > exclude[1])]
        sc = score(bt) if len(bt) >= 8 else None
        if sc:
            out.append((off, sc["n"], sc["rmse"], sc.get("rmse_roll", float("nan")), sc.get("rel_rmse_roll", float("nan")), sc["corr"]))
    return pd.DataFrame(out, columns=["offset_days", "n", "rmse", "rmse_roll_mean", "ratio_vs_roll_mean", "corr"]).set_index("offset_days")
