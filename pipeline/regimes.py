"""Regime test for the GDP nowcast: do the indicators earn their keep when growth breaks from trend, and can that be known in advance?

Hypothesis (owner, 2 Dec 2026): a trend wins in stable times because the indicators then look like noise, but at turning points the
indicators carry real information. Three questions, each answered with the backtest's own per-quarter results:
  A. EX POST. Sort quarters by how far GDP landed from trend. Does the model's tilt (model minus trend) predict the surprise, and does it do
     so better when the surprise is large? (A diagnostic: the classification uses the answer, so it cannot be used to forecast.)
  B. EX ANTE. Using only what is known at the as-of date, can a state variable say when to trust the tilt?
       tilt size      - |model - trend| beyond its own past 75th percentile
       growth off trend - |latest published q/q - trend| beyond its past 75th percentile
     Score the gated forecast (trend + tilt in the state, trend otherwise) against trend alone.
  C. CALIBRATION. Trend + b * tilt where b is an expanding-window regression slope of past surprises on past tilts (published quarters only).
Nothing here changes the live model. It reports whether a change is worth building."""
import pathlib
import numpy as np, pandas as pd
from . import nowcast, nowcast_run as R

AGE = R.AGE
MODELS = {   # variants scored here; winsor-free versions test whether clipping hides turning-point signal
    "trend_only": R.VARIANTS["trend_only"],
    "combo_trend": R.VARIANTS["combo_trend"],
    "ridge_cv_trend": R.VARIANTS["ridge_cv_trend"],
    "pls_trend": R.VARIANTS["pls_trend"],
    "combo_nowin": dict(R.VARIANTS["combo_trend"], winsor=None),
    "ridge_cv_nowin": dict(R.VARIANTS["ridge_cv_trend"], winsor=None),
}

def _pandemic(idx):
    return (idx >= R.COVID[0]) & (idx <= R.COVID[1])

def frame(bts, model):
    """One row per scored quarter: actual, trend, model, tilt = model - trend, surprise = actual - trend."""
    tr, m = bts["trend_only"], bts[model]
    d = pd.DataFrame({"actual": tr["actual"], "trend": tr["model"], "model": m["model"]}).dropna()
    d["tilt"], d["surprise"] = d["model"] - d["trend"], d["actual"] - d["trend"]
    d["pandemic"] = _pandemic(d.index)
    return d

def rmse(e): return float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan

def versus(d, pred, mask=None):
    """RMSE of a prediction against trend on the same quarters, ratio, and Diebold-Mariano p (small = the difference is real)."""
    m = d.index == d.index if mask is None else np.asarray(mask)
    e_t, e_p = (d["actual"] - d["trend"])[m], (d["actual"] - pred)[m]
    ok = e_p.notna()
    e_t, e_p = e_t[ok], e_p[ok]
    if len(e_t) < 8: return dict(n=int(len(e_t)), ratio=np.nan, p=np.nan)
    _, p = nowcast.dm_test(e_t.values, e_p.values)
    return dict(n=int(len(e_t)), rmse_trend=rmse(e_t), rmse=rmse(e_p), ratio=rmse(e_p) / rmse(e_t), p=p)

def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 8 or x.std() == 0: return np.nan, np.nan, np.nan
    b = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1); r = np.corrcoef(x, y)[0, 1]
    se = np.sqrt(max(1 - r * r, 1e-12) / (len(x) - 2)) * y.std(ddof=1) / x.std(ddof=1)
    return float(b), float(b / se), float(r)

def ex_post(d):
    """A: terciles of |surprise| (ex-pandemic) plus the pandemic quarters on their own."""
    x = d[~d.pandemic]
    q = x["surprise"].abs().quantile([1 / 3, 2 / 3]).values
    bins = {"calm (smallest third of surprises)": x[x["surprise"].abs() <= q[0]],
            "middle third": x[(x["surprise"].abs() > q[0]) & (x["surprise"].abs() <= q[1])],
            "turning points (largest third)": x[x["surprise"].abs() > q[1]], "pandemic quarters": d[d.pandemic]}
    out = {}
    for k, v in bins.items():
        b, t, r = slope(v["tilt"], v["surprise"])
        out[k] = dict(n=len(v), rmse_trend=rmse(v["surprise"]), rmse_model=rmse(v["actual"] - v["model"]), slope=b, t=t, corr=r)
    return out

def _past_pct(s, k, min_n=20, q=0.75):
    """True where s exceeds the q-quantile of its own PAST values (shifted, so no look-ahead)."""
    thr = s.expanding(min_periods=min_n).quantile(q).shift(1)
    return (s > thr).where(thr.notna())

def ex_ante(d, h, g):
    """B and C. Everything is computed with values published at the as-of date."""
    k = AGE[h]
    abs_tilt = d["tilt"].abs()
    last = g.shift(k).reindex(d.index)                              # latest published q/q when the forecast is made
    off = (last - d["trend"]).abs()
    states = {"tilt size": _past_pct(abs_tilt, k), "growth already off trend": _past_pct(off, k)}
    res = {}
    for name, st in states.items():
        hi = st.fillna(False).astype(bool)
        pred = d["trend"] + d["tilt"].where(hi, 0.0)
        ex = ~d.pandemic
        res[name] = dict(in_state=versus(d, d["model"], (hi & ex).values), gated=versus(d, pred, ex.values), n_state=int((hi & ex).sum()),
                         gated_with_pandemic=versus(d, pred))
    # C. calibrated tilt: expanding slope fitted on quarters published by the as-of date, pandemic left out of the fit
    idx = list(d.index); bpath = []
    for t in idx:
        past = d[(d.index <= t - k) & ~d.pandemic]
        b = slope(past["tilt"], past["surprise"])[0] if len(past) >= 20 else np.nan
        bpath.append(np.clip(b, 0, 1.5) if b == b else np.nan)
    b = pd.Series(bpath, index=d.index)
    cal = d["trend"] + b * d["tilt"]
    res["calibrated"] = dict(ex=versus(d, cal, (~d.pandemic).values), all=versus(d, cal), mean_b=float(b.dropna().mean()) if b.notna().any() else np.nan,
                             last_b=float(b.dropna().iloc[-1]) if b.notna().any() else np.nan)
    return res

def _f(x, n=2): return "  n/a" if x != x else f"{x:.{n}f}"

def text(results):
    L = ["REGIME TEST FOR THE GDP NOWCAST (public inputs only; diagnostic; the live model is unchanged)", "",
         "Question: do the indicators help when growth breaks from trend, and can that be known in advance?",
         "tilt = model forecast minus trend forecast; surprise = actual minus trend forecast. If the indicators carry signal, tilt predicts surprise (slope near 1).",
         "ratio = RMSE of the alternative / RMSE of trend alone on the same quarters (below 1 is better); p is the Diebold-Mariano test of that difference.", ""]
    for h in R.HORIZONS:
        for model, r in results[h].items():
            L.append(f"===== {h.upper()} / {model.upper()}")
            L.append("A. EX POST (classified by the outcome, so not usable to forecast). slope of surprise on tilt (1 = the tilt is exactly right, 0 = no information)")
            for k, v in r["ex_post"].items():
                L.append(f"   {k:38s} n {v['n']:3d}  RMSE trend {_f(v['rmse_trend'])}  model {_f(v['rmse_model'])}  slope {_f(v['slope'])} (t {_f(v['t'], 1)})  corr {_f(v['corr'])}")
            L.append("B. EX ANTE gates (known at the as-of date; ex-pandemic)")
            for name in ("tilt size", "growth already off trend"):
                v = r["ex_ante"][name]; a, g = v["in_state"], v["gated"]
                L.append(f"   state '{name}' ({v['n_state']} quarters): model vs trend inside the state ratio {_f(a['ratio'])} (p {_f(a['p'])}); "
                         f"gated forecast overall ratio {_f(g['ratio'])} (p {_f(g['p'])}); incl. pandemic {_f(v['gated_with_pandemic']['ratio'])}")
            c = r["ex_ante"]["calibrated"]
            L.append(f"C. CALIBRATED tilt (expanding slope, clipped 0 to 1.5): ex-pandemic ratio {_f(c['ex']['ratio'])} (p {_f(c['ex']['p'])}, n {c['ex']['n']}); "
                     f"incl. pandemic ratio {_f(c['all']['ratio'])}; average slope used {_f(c['mean_b'])}, latest {_f(c['last_b'])}")
            L.append("")
    return "\n".join(L)

def run(g, panel, specs, start=R.START, models=None, horizons=R.HORIZONS):
    models = models or MODELS
    results = {}
    for h in horizons:
        bts = {m: nowcast.backtest(g, panel, specs, h, start=start, **o) for m, o in models.items()}
        results[h] = {}
        for m in models:
            if m == "trend_only": continue
            d = frame(bts, m)
            results[h][m] = {"ex_post": ex_post(d), "ex_ante": ex_ante(d, h, g)}
    return results

def main(out="docs/data/regime_report.txt"):
    import yaml
    from . import inputs
    today = pd.Timestamp.today().normalize()
    g, _ = R.load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n: raw for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    t = text(run(g, panel, specs))
    p = pathlib.Path(out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t); print(t)

if __name__ == "__main__":
    main()
