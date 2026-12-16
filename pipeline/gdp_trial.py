"""Second GDP method: the short-history survey test (C8), the true early-quarter stage, and the daily live trial (C9). PRIVATE runs only.

SHORT-HISTORY TEST, DECLARED BEFORE ITS FIRST RUN (16 Dec 2026). Some surveys are standardised on few normal quarters,
so an extreme reading can rest on thin evidence. Variant 'reliability': each indicator's z-score counts with weight
n / (n + 24), n being the normal quarters of its own past behind that z-score; indicators are averaged with those weights inside each
group, and groups with the average weight of the indicators that report. Everything else is the survey rule of gdp_method2, unchanged.
It is reported beside the plain index at 'now' and 'prev' and is not selected on the result: a lower RMSE only makes it a trial candidate.

EARLY QUARTER. 15 days into the quarter (horizon -76 days, the same survey rule; the latest published GDP is then two quarters back).

LIVE TRIAL. Every day, before any release, the estimates of all candidates are appended to a private record, never overwritten:
  current     the published headline                  trend         simple trend
  rule        trend + survey rule (cap 0.6)           rule_rel      the same with the reliability-weighted index
  stage       gdp_method2 at the stage the data have reached for that quarter (equals 'rule' until partials arrive)
They are scored once, against the first GDP print (3 March 2027 for the December quarter). One quarter cannot prove a method; the trial
shows whether the estimates behave and gives an honest record from before the fact.
    python -m pipeline.gdp_trial --private-store S --out ../nowcast [--test]
"""
import argparse, datetime as dt, json, pathlib
import numpy as np, pandas as pd, yaml
from . import nowcast, inputs, adjustment as AJ, nowcast_run as R, gdp_method2 as M, official_contrib

REL = 24
EARLY = (-76, 0)
BEGIN = pd.Period("1985Q1", "Q")

def reliability_index(X, cfg, exclude=M.COVID, k=REL):
    """The diffusion index with each z-score weighted by the length of the history behind it."""
    ind = {c: v for c, v in cfg["indicators"].items() if c in X.columns}
    Z = AJ.zscores(X[list(ind)], exclude, cfg.get("min_past", 12)); W = {}
    out = pd.Series(AJ._pandemic(X.index, exclude), index=X.index)
    for c, v in ind.items():
        Z[c] = Z[c] * v["sign"]; n = X[c].mask(out).notna().cumsum().shift(1); W[c] = (n / (n + k)).where(Z[c].notna())
    W = pd.DataFrame(W); G, GW = {}, {}
    for g in sorted({v["group"] for v in ind.values()}):
        cs = [c for c, v in ind.items() if v["group"] == g]
        G[g] = (Z[cs] * W[cs]).sum(axis=1, min_count=1) / W[cs].sum(axis=1, min_count=1); GW[g] = W[cs].mean(axis=1)
    G, GW = pd.DataFrame(G), pd.DataFrame(GW)
    return ((G * GW).sum(axis=1, min_count=1) / GW.sum(axis=1, min_count=1)).where(G.notna().sum(axis=1) >= cfg.get("min_groups", 2))

def data(store, today):
    g, _ = R.load_gdp(yaml.safe_load(open("config/series.yaml")))
    panel, specs, rows, _ = inputs.load(yaml.safe_load(open("config/nowcast_inputs.yaml")), today)
    use = {n for n, i, raw, s, sp, err in rows if not err and inputs.assess(raw, s, sp, today)[0]}
    panel = {k: v for k, v in panel.items() if k in use}
    from . import private_inputs
    p2, s2, r2 = private_inputs.load("config/private_inputs.yaml", store, today)
    for n, i, raw, s, sp, err in r2:
        if not err and inputs.assess(raw, s, sp, today)[0]: panel[n], specs[n] = p2[n], s2[n]
    return g, panel, specs

def trend_errors(g, panel, specs, h):
    tb = nowcast.backtest(g, R._model_panel(panel, specs), specs, h, start=BEGIN, **R.VARIANTS["trend_only"]); return tb["actual"], tb["model"]

def survey_test(g, panel, specs, cfg):
    dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}; res = {}
    for name, h, age in (("early", EARLY, 2), ("now", "now", 1), ("prev", "prev", 1)):
        act, tr = trend_errors(g, panel, specs, h); X = nowcast.quarter_features(dp, specs, h); D, _ = AJ.diffusion(X, cfg, M.COVID); Dr = reliability_index(X, cfg)
        P = {"trend": tr, "fixed": tr + M.survey_adj(D, act - tr, age, cap=0.3, shrink=10, transform=False)[0].reindex(tr.index).fillna(0.0),
             "rule": tr + M.survey_adj(D, act - tr, age)[0].reindex(tr.index).fillna(0.0), "rule_rel": tr + M.survey_adj(Dr, act - tr, age)[0].reindex(tr.index).fillna(0.0)}
        res[name] = M.scores(act, P, D)
    return res

def estimates(g, panel, specs, today, cfg, partials=None, official=None):
    """Today's estimate by method for each live target."""
    dp = {k: v for k, v in panel.items() if k in cfg["indicators"]}; out = {}
    for h, (t, back) in R.live_targets(g.index[-1], today).items():
        tr = nowcast.live_nowcast(g, R._model_panel(panel, specs), specs, t, today, back=back, **R.VARIANTS["trend_only"])
        if tr is None: continue
        act, hist = trend_errors(g, panel, specs, h); err = act - hist; past = [q for q in err.index if q < t and M.calm(q)]
        X = nowcast.quarter_features_live(dp, {k: specs[k] for k in dp}, t, back); e = {"target": str(t), "trend": tr["point"]}
        for n, D in (("rule", AJ.diffusion(X, cfg, M.COVID)[0]), ("rule_rel", reliability_index(X, cfg))):
            if h == "next":                                                          # next quarter keeps the current rule
                a = AJ.live(g, tr["point"], X, err[err.index >= R.START], t, cfg, M.COVID)["adj"] if n == "rule" else None      # production fits from 2000Q1
            else:
                b, d = M.slope(M.switch(D), err, past), D.get(t, np.nan); a = 0.0 if b is None or d != d else float(np.clip(b * M.switch(d), -M.CAP, M.CAP))
            if a is not None: e[n] = tr["point"] + a
        if partials is not None and h == "prev": e.update(stage(partials, act, hist, err, t, tr["point"], e["rule"] - tr["point"], official, M.survey_adj(AJ.diffusion(X, cfg, M.COVID)[0], err)[0]))
        out[h] = {k: v if isinstance(v, str) else round(float(v), 3) for k, v in e.items()}
    return out

def stage(P, act, hist, err, t, trend, adj, official, past_adj=None):
    """gdp_method2 for the quarter awaiting its GDP print, at the latest stage for which every partial is out."""
    C, _, nom, cover = P; C = C.copy(); C.index = pd.PeriodIndex(C.index, freq="Q")
    if t not in C.index: return {}
    for k in M.OFFICIAL:                                                             # the statement in the ABS release fills what the API lacks
        if C.at[t, k] != C.at[t, k] and official and official.get(k) is not None: C.at[t, k] = official[k]
    N = M.news(C); st = "d30"
    for s in ("d55", "d61", "d62"):
        if all(N.at[t, c] == N.at[t, c] for c in M.STAGES[s][1] + M.STAGES[s][2]): st = s
    h = act.index.union([t]); tr = hist.reindex(h); tr[t] = trend; x = (past_adj if past_adj is not None else pd.Series(dtype=float)).reindex(h).fillna(0.0)
    nom = nom.reindex(nom.index.union([t])); cover = cover.reindex(cover.index.union([t]))
    x[t] = adj; r = M.stage_backtest(act, tr, x, M.share_known(nom, cover, st), N, M.STAGES[st][1], M.STAGES[st][2]) if st != "d30" else None
    return {"stage_name": st, "stage": float(trend + adj) if r is None else float(r.at[t, "model"])}

def record(path, row):
    """One line per run, appended; an existing line is never changed."""
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f: f.write(json.dumps(row, sort_keys=True) + "\n")

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--private-store", required=True); ap.add_argument("--out", required=True); ap.add_argument("--test", action="store_true")
    a = ap.parse_args(argv); now = dt.datetime.now(dt.timezone.utc); today = pd.Timestamp.now(tz="Australia/Sydney").tz_localize(None).normalize()
    cfg = AJ.load_cfg(); g, panel, specs = data(a.private_store, today); out = pathlib.Path(a.out)
    if a.test:
        r = survey_test(g, panel, specs, cfg); d = out / "gdp_method2"; d.mkdir(parents=True, exist_ok=True); (d / "short_history.json").write_text(json.dumps(r, default=float, indent=1)); return r
    tg = R.live_targets(g.index[-1], today); P = off = None
    if "prev" in tg: P = M.load(); off = official_contrib.fetch(tg["prev"][0])
    e = estimates(g, panel, specs, today, cfg, P, off); f = out / "gdp_daily" / f"{today.date()}.json"
    row = {"run_at": now.isoformat(timespec="seconds"), "date": str(today.date()), "latest_gdp": str(g.index[-1]), "estimates": e, "current": json.loads(f.read_text()) if f.exists() else None, "official": off}
    record(out / "gdp_trial" / "estimates.jsonl", row); print("trial estimates recorded:", {h: x["target"] for h, x in e.items()})
    return row

if __name__ == "__main__":
    main()
