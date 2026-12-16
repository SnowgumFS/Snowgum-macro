"""Trend-adjustment factor for the GDP nowcast (owner design, 3 Dec 2026).

The forecast stays anchored on TREND. A diffusion index of timely survey and labour-market data then makes a small adjustment:
    forecast = trend + clip(beta * D, -cap, +cap)
  D     = average over groups (business surveys, PMIs, households, labour, housing and credit) of the average signed z-score of the
          group's indicators; each indicator is standardised against its OWN PAST (real time; pandemic quarters left out of the
          statistics) and signed by economic theory (config/adjustment.yaml). Equal weights: nothing is fitted inside the index.
  beta  = the one fitted number: the no-intercept regression slope of past trend errors (GDP minus trend) on past D, using only GDP
          quarters published at the as-of date and leaving out the pandemic, shrunk by n/(n+k) and floored at zero (a higher index
          cannot mean lower growth).
  cap   = the largest adjustment allowed (config), so the factor can only nudge the trend.

As hard data arrive the adjustment FADES: it is multiplied by 1 - sum_k s_k c_k p_k, where s_k is the share of GDP surprises historically
carried by component k (see component_model.shares; the shares add to 1), c_k is how complete the component's own hard data for the
quarter are (months published / 3), and p_k is how much of that component's news has historically passed through to GDP (capped at 1).
So the survey signal yields to hard data only as far as those data have proved informative about GDP; the confirmed components then
speak through their own news (component_model). (First version faded on s_k c_k alone, which switched off half the adjustment after one
month of household spending, data that have historically told us almost nothing about GDP beyond the aggregate.)"""
import numpy as np, pandas as pd, yaml
from . import nowcast

CFG_PATH = "config/adjustment.yaml"

def load_cfg(path=CFG_PATH):
    return yaml.safe_load(open(path))

def _pandemic(idx, exclude):
    return np.array([nowcast._in(q, exclude) for q in idx], dtype=bool)

def zscores(X, exclude, min_past=12, clip=3.0):
    """Real-time z-scores: each value is standardised with the mean and sd of the SAME indicator's earlier quarters (pandemic out)."""
    mask = pd.Series(_pandemic(X.index, exclude), index=X.index)
    Xs = X.mask(mask, axis=0) if len(X.columns) else X
    mu = Xs.expanding(min_periods=min_past).mean().shift(1)
    sd = Xs.expanding(min_periods=min_past).std().shift(1)
    return ((X - mu) / sd.replace(0, np.nan)).clip(-clip, clip)

def diffusion(X, cfg, exclude):
    """The index D by quarter, and the group averages behind it."""
    ind = {k: v for k, v in cfg["indicators"].items() if k in X.columns}
    if not ind:
        return pd.Series(dtype=float), pd.DataFrame()
    Z = zscores(X[list(ind)], exclude, cfg.get("min_past", 12))
    for k, v in ind.items():
        Z[k] = Z[k] * v["sign"]
    groups = sorted({v["group"] for v in ind.values()})
    G = pd.DataFrame({g: Z[[k for k, v in ind.items() if v["group"] == g]].mean(axis=1) for g in groups})
    n = G.notna().sum(axis=1)
    D = G.mean(axis=1).where(n >= cfg.get("min_groups", 2))
    return D, G

def beta_at(D, err, past, shrink_k=10, min_fit=16):
    """No-intercept slope of trend errors on D over `past` quarters, shrunk by n/(n+k), floored at 0. None until min_fit quarters."""
    d = pd.concat([D.reindex(past), err.reindex(past)], axis=1).dropna()
    if len(d) < min_fit:
        return None
    x, y = d.iloc[:, 0].values, d.iloc[:, 1].values
    if (x ** 2).sum() == 0:
        return 0.0
    b = float((x * y).sum() / (x ** 2).sum())
    return max(0.0, b) * len(d) / (len(d) + shrink_k)

def backtest(trend_bt, X, horizon, cfg, exclude, cap="cfg"):
    """trend_bt: the trend-only backtest at this horizon (actual, model = trend). X: the horizon's feature table (calendar).
    Returns a frame with actual, trend, D, beta, adj and model = trend + adj, for every scored quarter."""
    cap = cfg.get("cap") if cap == "cfg" else cap
    D, G = diffusion(X, cfg, exclude)
    err = (trend_bt["actual"] - trend_bt["model"])
    off, back = nowcast.horizon_def(horizon)
    k = nowcast.gdp_age(off, pd.Period("2010Q1", "Q"))
    rows = []
    for t in trend_bt.index:
        past = [q for q in err.index if q <= t - k and not nowcast._in(q, exclude)]
        b = beta_at(D, err, past, cfg.get("shrink_k", 10), cfg.get("min_fit", 16))
        d = D.get(t, np.nan)
        a = 0.0 if (b is None or d != d) else b * d
        if cap is not None: a = float(np.clip(a, -cap, cap))
        rows.append((t, trend_bt.at[t, "actual"], trend_bt.at[t, "model"], d, b, a))
    out = pd.DataFrame(rows, columns=["q", "actual", "trend", "D", "beta", "adj"]).set_index("q")
    out["model"] = out["trend"] + out["adj"]
    return out, G

def completeness(spec, horizon):
    """Share of the target quarter's own data published at this horizon on the fixed calendar (0, 1/3, 2/3 or 1)."""
    off, back = nowcast.horizon_def(horizon)
    if back:
        return 0.0
    t = pd.Period("2010Q1", "Q"); asof = nowcast._end(t) + pd.Timedelta(days=off)
    avail = nowcast._available(spec, t, asof)
    return (1.0 if avail else 0.0) if spec.get("freq") == "Q" else len(avail) / 3.0

def completeness_live(series, spec, target, back):
    if back:
        return 0.0
    got = nowcast._present(series, target, spec["freq"])
    return (1.0 if got else 0.0) if spec["freq"] == "Q" else len(got) / 3.0

def fade(shares, comp):
    """1 - sum of (share of GDP surprises carried by a component) x (how complete its hard data are), clipped to [0, 1]."""
    return float(np.clip(1.0 - sum(max(0.0, shares.get(c, (0, 0))[1]) * v for c, v in comp.items()), 0.0, 1.0))

def live(g, trend_point, X_live, err_hist, target, cfg, exclude, cap="cfg"):
    """Live adjustment for one target. X_live: the live (ragged-edge) feature table, whose history rows have the same information
    pattern as today's row. err_hist: past trend errors at the matching horizon (from the weekly backtest). Returns a dict."""
    cap = cfg.get("cap") if cap == "cfg" else cap
    D, G = diffusion(X_live, cfg, exclude)
    past = [q for q in err_hist.index if q < target and not nowcast._in(q, exclude)]
    b = beta_at(D, err_hist, past, cfg.get("shrink_k", 10), cfg.get("min_fit", 16))
    d = D.get(target, np.nan)
    a = 0.0 if (b is None or d != d) else b * d
    if cap is not None: a = float(np.clip(a, -cap, cap))
    groups = {c: (None if G.empty or target not in G.index or G.at[target, c] != G.at[target, c] else round(float(G.at[target, c]), 2)) for c in G.columns}
    return {"D": None if d != d else round(float(d), 2), "beta": b, "adj": round(a, 3), "point": trend_point + a, "groups": groups}

def summary(res_adj, exclude, h=1):
    """Scores for the report: RMSE of trend and of trend+adjustment on the same quarters (pandemic out), DM p, direction hit rate.
    h = forecast horizon in quarters for the DM test (nowcast.DM_H)."""
    d = res_adj.dropna(subset=["actual"])
    d = d[~_pandemic(d.index, exclude)]
    e0, e1 = d["actual"] - d["trend"], d["actual"] - d["model"]
    r0, r1 = float(np.sqrt((e0 ** 2).mean())), float(np.sqrt((e1 ** 2).mean()))
    _, p = nowcast.dm_test(e0.values, e1.values, h=h)
    act = d[d["adj"].abs() > 0.02]
    hit = float((np.sign(act["adj"]) == np.sign(act["actual"] - act["trend"])).mean()) if len(act) else None
    cd = d.dropna(subset=["D"])
    corr = float(np.corrcoef(cd["D"], cd["actual"] - cd["trend"])[0, 1]) if len(cd) > 8 and cd["D"].std() > 0 else None
    return {"n": int(len(d)), "rmse_trend": r0, "rmse_adjusted": r1, "ratio": r1 / r0 if r0 else None, "dm_p": None if p != p else float(p),
            "n_adjusted": int(len(act)), "direction_hit_rate": hit, "corr_D_with_trend_error": corr,
            "mean_abs_adj": float(d["adj"].abs().mean())}
