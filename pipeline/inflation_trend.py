"""Core inflation trend: the persistent part of underlying inflation, estimated in real time.

Model (version 1, univariate): the ABS trimmed mean, quarterly % change, seasonally adjusted, annualised, follows a local-level model
    pi_t  = tau_t + e_t        e_t ~ N(0, s2_e)     (one-off noise)
    tau_t = tau_{t-1} + w_t    w_t ~ N(0, q * s2_e) (persistent trend)
The signal-to-noise ratio q is estimated by maximum likelihood (concentrated likelihood, grid search) on data available at each date,
so every trend value in the history is what the model would have said at the time (no look-ahead). The Kalman filter gives the trend
and its uncertainty. This is the univariate core of the Stock-Watson unobserved-components approach; the New York Fed's Multivariate
Core Trend extends it across CPI components, which is the planned version 2.

Track record: the trend is judged as a forecast of trimmed-mean inflation over the following four quarters, against two simple rules
(the latest year-ended trimmed mean, and the 2.5% target midpoint), with a Diebold-Mariano test that allows for the overlap between
successive four-quarter forecasts (h = 4).

Momentum: 3- and 6-month annualised trimmed mean from the monthly CPI, for the latest months between quarterly releases."""
import numpy as np, pandas as pd
from . import abs_api, nowcast

KEY_Q = "2.999902.20.50.Q"      # MEASURE.INDEX.TSEST.REGION.FREQ: % change from previous period, trimmed mean, seasonally adjusted, Australia, quarterly
KEY_M = "2.999902.20.50.M"      # the same, monthly (full monthly CPI)
QGRID = np.logspace(-3.5, 0.5, 41)
MIN_OBS = 40
TARGET = 2.5
HORIZON = 4                     # the forecasts cover the next four quarters and are made every quarter, so successive errors overlap

def annualise(x, periods):
    return ((1 + x / 100.0) ** periods - 1) * 100.0

def kalman(y, q, s2=1.0, a0=None, p0=1e6):
    """Local-level filter. Returns filtered trend, its variance and the prediction-error terms for the likelihood."""
    y = np.asarray(y, float); n = len(y)
    a = y[0] if a0 is None else a0; p = p0
    tau, var, v, f = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        p_pred = p + q * s2
        v[t] = y[t] - a; f[t] = p_pred + s2
        k = p_pred / f[t]
        a = a + k * v[t]; p = p_pred * (1 - k)
        tau[t], var[t] = a, p
    return tau, var, v, f

def fit_q(y, grid=QGRID):
    """Maximum likelihood signal-to-noise ratio (noise variance concentrated out). The first observation initialises the filter."""
    best = None
    for q in grid:
        _, _, v, f = kalman(y, q)
        v, f = v[1:], f[1:]
        s2 = np.mean(v ** 2 / f)
        ll = -0.5 * (len(v) * np.log(s2) + np.sum(np.log(f)))
        if best is None or ll > best[1]:
            best = (q, ll, s2)
    return best[0], best[2]

def real_time_trend(y, min_obs=MIN_OBS, refit_every=4):
    """Trend at each date using only data to that date; q refitted every `refit_every` periods (expanding window)."""
    y = y.dropna(); out = []
    q = s2 = None
    for i in range(min_obs, len(y) + 1):
        if q is None or (i - min_obs) % refit_every == 0:
            q, s2 = fit_q(y.values[:i])
        tau, var, _, _ = kalman(y.values[:i], q, s2)
        out.append((y.index[i - 1], tau[-1], np.sqrt(var[-1]), q))
    return pd.DataFrame(out, columns=["q", "trend", "se", "snr"]).set_index("q")

def track_record(pi_q, rt):
    """Forecast of the next four quarters' trimmed mean (annual, compounded) made at each quarter: trend vs simple rules."""
    rows = []
    for t in rt.index:
        nxt = [t + k for k in range(1, 5)]
        if not all(p in pi_q.index for p in nxt): continue
        actual = (np.prod([1 + pi_q[p] / 100 for p in nxt]) - 1) * 100
        last4 = [t - k for k in range(0, 4)]
        if not all(p in pi_q.index for p in last4): continue
        yoy = (np.prod([1 + pi_q[p] / 100 for p in last4]) - 1) * 100
        rows.append((t, actual, rt.at[t, "trend"], yoy, TARGET))
    d = pd.DataFrame(rows, columns=["q", "actual", "trend", "last_year", "target"]).set_index("q")
    out = {"n": len(d), "dm_h": HORIZON}
    if len(d) < 12: return out, d
    e = {k: d["actual"] - d[k] for k in ("trend", "last_year", "target")}
    r = {k: float(np.sqrt((v ** 2).mean())) for k, v in e.items()}
    out.update({f"rmse_{k}": v for k, v in r.items()})
    for k in ("last_year", "target"):
        _, p = nowcast.dm_test(e[k].values, e["trend"].values, h=HORIZON)
        out[f"ratio_vs_{k}"] = r["trend"] / r[k]; out[f"p_vs_{k}"] = None if p != p else float(p)
    out["from"], out["to"] = str(d.index[0]), str(d.index[-1])
    return out, d

def momentum(pi_m):
    """3- and 6-month annualised trimmed mean from monthly % changes."""
    pi_m = pi_m.dropna()
    def ann(k):
        if len(pi_m) < k: return None
        return float((np.prod(1 + pi_m.iloc[-k:] / 100) ** (12 / k) - 1) * 100)
    return {"m3": ann(3), "m6": ann(6), "month": str(pi_m.index[-1]) if len(pi_m) else None}

def build(pi_q, pi_m=None):
    """pi_q: quarterly trimmed mean % change (SA). pi_m: monthly (optional)."""
    y = annualise(pi_q.dropna(), 4)
    rt = real_time_trend(y)
    tr, d = track_record(pi_q.dropna(), rt)
    last = rt.iloc[-1]
    q0 = rt.index[-1]
    yoy = (np.prod([1 + pi_q[q0 - k] / 100 for k in range(4)]) - 1) * 100 if all((q0 - k) in pi_q.index for k in range(4)) else None
    out = {"status": "ok", "quarter": str(q0), "trend": round(float(last["trend"]), 2),
           "lo80": round(float(last["trend"] - 1.2816 * last["se"]), 2), "hi80": round(float(last["trend"] + 1.2816 * last["se"]), 2),
           "latest_quarter_annualised": round(float(y.iloc[-1]), 2), "year_ended": None if yoy is None else round(float(yoy), 2),
           "signal_to_noise": round(float(last["snr"]), 4), "track_record": tr,
           "history": [[str(q), round(float(r.trend), 2), round(float(y[q]), 2)] for q, r in rt.iterrows()],
           "method": "Local-level (unobserved components) model of the quarterly trimmed mean, annualised; signal-to-noise by maximum "
                     "likelihood re-estimated as data arrive; every past value is the real-time estimate."}
    if pi_m is not None and len(pi_m.dropna()):
        out["momentum"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in momentum(pi_m).items()}
    return out

# Quarterly CPI lives in its own flow (CPI_Q) since the full monthly CPI began; tried in order, each must give exactly one series.
QUARTERLY_TRIES = [("CPI_Q", KEY_Q, ["999902"]),
                   ("CPI_Q", "..999902..Q", ["Percentage change from previous period", "Seasonally Adjusted"]),
                   ("CPI", KEY_Q, ["999902"])]
QUARTERLY_REGION = ["50:"]          # weighted average of the eight capital cities (Australia)

def fetch_quarterly():
    errs = []
    for flow, key, match in QUARTERLY_TRIES:
        try:
            _, raw = abs_api.fetch_csv(flow, key, start="1976")
            try:
                return abs_api.select_series(raw, match, [], "Q")
            except RuntimeError:
                return abs_api.select_series(raw, match + QUARTERLY_REGION, [], "Q")
        except Exception as e:
            errs.append(f"{flow}/{key}: {str(e)[:400]}")
    raise RuntimeError("quarterly trimmed mean not found: " + " || ".join(errs))

def fetch():
    pi_q, id_q = fetch_quarterly()
    pi_m, id_m = None, None
    try:
        _, raw_m = abs_api.fetch_csv("CPI", KEY_M, start="2015")
        pi_m, id_m = abs_api.select_series(raw_m, ["999902"], [], "M")
    except Exception as e:
        print("monthly trimmed mean not available:", e)
    return pi_q, id_q, pi_m, id_m

def multivariate(pi_q, out):
    """The multivariate (sector) trend, compared with the univariate trend on the SAME quarters, as forecasts of both the trimmed
    mean and headline CPI over the next four quarters. Never raises."""
    try:
        from . import inflation_mct as M
        series, idents, basis = M.fetch()
        m = M.build(series, basis)
        mct = m.pop("_series")
        uni = pd.Series({pd.Period(q, "Q"): t for q, t, _ in out["history"]})
        common = mct.index.intersection(uni.index)
        head = series[M.HEADLINE]
        m["compare"] = {"from": str(common[0]) if len(common) else None, "n_quarters": int(len(common)),
                        "trimmed_mean": {"multivariate": M.track(pi_q, mct[common]), "univariate": M.track(pi_q, uni[common])},
                        "headline": {"multivariate": M.track(head, mct[common]), "univariate": M.track(head, uni[common])}}
        m["source_labels"] = idents.pop("_source_labels", [])
        m["series"] = idents
        return m
    except Exception as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:12000]}"}

def daily():
    """Entry point for the daily build. Never raises."""
    try:
        pi_q, id_q, pi_m, id_m = fetch()
        out = build(pi_q, pi_m)
        out["series"] = {"quarterly": id_q, "monthly": id_m}
        out["multivariate"] = multivariate(pi_q, out)
        return out
    except Exception as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
