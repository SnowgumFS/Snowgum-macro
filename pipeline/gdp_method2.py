"""GDP nowcast, second method: trend + a survey signal that yields to hard data + the official parts of GDP. Runs BESIDE the headline.

    estimate(t, stage) = trend + (1 - share of GDP known) * w(signal) * survey index + hard-data news

DECLARED BEFORE THE FIRST RUN (16 Dec 2026). Rules, settings, stages, comparisons and pass mark are fixed here and committed first.
HONESTY NOTE: the survey rule (section 1) was designed by the owner AFTER seeing the results of the 8 December test
(pipeline/adjust_regimes.py, which is not altered). Its backtest is therefore not independent evidence. The real test is the live trial
that ends with the March 2027 GDP release. Section 2 is declared without having seen any score of it; what WAS looked at first is whether
the official partials reproduce the GDP components (an accounting check: the Balance of Payments does so exactly).

SAMPLE. Run-up from 1985Q1, scored from 2000Q1 to the latest published quarter. Pandemic quarters (2020Q1-2021Q4) are left out of all
fitting and scoring and shown separately. Results are reported for all quarters, strong-signal quarters (|D| >= 1 at that stage) and calm
quarters. Coefficients for quarter t use only quarters whose GDP was published at the as-of date. Data are the latest vintage, so
revisions are not replayed: this flatters every method, most of all the official partials.

1. SURVEY RULE (previous and current quarter; the next quarter keeps the current rule)
   x = D / (1 + exp(-6 (|D| - 1)))            a switch: mild readings count for little, readings beyond about 1 count in full
   a = clip(b x, -0.6, 0.6)                   b = no-intercept slope of past trend errors on x, floored at 0, times n/(n+3), n >= 16
   Sensitivity (reported, never selected): switching point 0.8 and 1.2.

2. HARD DATA. Every partial c_k is a contribution to quarterly GDP growth in points, and its news is n_k = c_k minus its mean over the
   latest 60 published non-pandemic quarters (at least 20).
   OFFICIAL (known the day before GDP; used one for one): net exports (Balance of Payments, chain volume), government consumption and
     public investment (Government Finance Statistics). The quarterly GFS is not in the ABS API, so its history is represented by the
     contributions in the national accounts, which is an assumption to be checked against the GFS release itself.
   PROXIES (measure part of a component; weights estimated jointly): household consumption (retail volumes to 2014Q3, then the quarterly
     Household Spending Indicator, each scaled by its size relative to GDP), goods exports and imports volumes, equipment capex, private
     construction work done, inventories (QBIS), and as income-side evidence wages and company profits (QBIS, nominal).
   JOINT REMAINDER. y = GDP - trend - (1-s) a - sum of official news is regressed on the news of all proxies AND of the official partials
     available at that stage, because inventories, imports and the statistical discrepancy offset each other. Ridge, standardised, no
     intercept, penalty by leave-one-out inside the training window (grid 10^-1..10^4, 26 points), at least 40 past quarters; a partial
     enters once it has 40. A heavy penalty leaves the official figures at exactly one for one.
   SHARE KNOWN s = sum over expenditure groups of (group size x part of the group measured) / sum of group sizes, sizes being absolute
     current-price values in the latest published quarter: household consumption, private investment, government consumption, public
     investment, exports, imports.

3. STAGES (days after the quarter ends) and what is out
   early   survey rule with the index known before the quarter starts     no partials      (reported with the 'next' index)
   end     about quarter end                                             no partials      ('now' index, 16 days before the end)
   d30     30 days after                                                 no complete partial ('prev' index)
   d55     55 days after     consumption proxy, goods trade volumes
   d61     the evening before the official partials      + capex, construction, inventories, wages, profits
   d62     the day before GDP (official releases out)    + net exports, government consumption, public investment

4. COMPARISONS at d62
   trend; fixed (current rule, cap 0.3); blend (the current previous-quarter headline, combo_anchored_ex, where supplied);
   full (this method); no_income (full without wages and profits); straight (official one for one, everything else at trend: no joint
   remainder); goods_only (as straight, with goods-only trade volumes in place of the official net exports and no government figures: the
   kind of replacement that failed before).
   Limits (not forecasts): oracle_exp = every expenditure component known exactly, statistical discrepancy at its mean;
   oracle_hh = full, with household consumption known exactly.

5. PASS MARK for recommending the method to the owner
   Survey rule: lower RMSE than trend AND than the fixed rule, on all and on strong-signal quarters, at 'now' and 'prev'.
   Day before: 'full' has lower RMSE than trend, fixed and blend, both since 2000Q1 and since 2012Q3. p-values (Diebold-Mariano, h = 1)
   are reported and a difference with p >= 0.10 is called inconclusive. The 0.25 point aim is reported as met or not met; nothing is
   changed to meet it.
   SWITCHING: there is none by RMSE. One formula is used at every date; the weight moves only with the signal |D| and with s.

Uses the private survey index: reports go to the PRIVATE repository only.
    python -m pipeline.gdp_method2 --series ../private/adjust_regimes.json --blob ../private/nowcast_backtest.json --out ../private/dir
"""
import argparse, io, json, pathlib
import numpy as np, pandas as pd
from . import abs_api, nowcast

COVID = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))
START, SINCE = pd.Period("2000Q1", "Q"), pd.Period("2012Q3", "Q")
KNOT, STEEP, CAP, SHRINK, MIN_FIT = 1.0, 6.0, 0.6, 3, 16
WIN, MIN_MEAN, MIN_TRAIN = 60, 20, 40
GRID = np.logspace(-1, 4, 26)
OFFICIAL = ("net_exports", "gov_consumption", "public_investment")
PROXY55 = ("consumption", "goods_exports", "goods_imports")
PROXY61 = PROXY55 + ("equipment", "construction", "inventories", "profits", "wages")
STAGES = {"early": ("next", (), ()), "end": ("now", (), ()), "d30": ("prev", (), ()), "d55": ("prev", PROXY55, ()),
          "d61": ("prev", PROXY61, ()), "d62": ("prev", PROXY61, OFFICIAL)}

def calm(q): return not nowcast._in(q, COVID)

# ---------- 1. the survey rule ----------
def switch(D, knot=KNOT, steep=STEEP):
    return D / (1.0 + np.exp(-steep * (np.abs(D) - knot)))

def slope(x, err, past, shrink=SHRINK, min_fit=MIN_FIT):
    d = pd.concat([x.reindex(past), err.reindex(past)], axis=1).dropna()
    if len(d) < min_fit: return None
    a, b = d.iloc[:, 0].values, d.iloc[:, 1].values; ss = float((a ** 2).sum())
    return 0.0 if ss == 0 else max(0.0, float((a * b).sum() / ss)) * len(d) / (len(d) + shrink)

def survey_adj(D, err, age=1, knot=KNOT, cap=CAP, shrink=SHRINK, transform=True):
    """Adjustment for every quarter of D. age = quarters back of the latest GDP published at the as-of date."""
    x = switch(D, knot) if transform else D
    out, bs = {}, {}
    for t in D.index:
        b = slope(x, err, [q for q in err.index if q <= t - age and calm(q)], shrink)
        v = x.get(t, np.nan)
        out[t] = 0.0 if b is None or v != v else float(np.clip(b * v, -cap, cap)); bs[t] = b
    return pd.Series(out).sort_index(), pd.Series(bs, dtype=float).sort_index()

# ---------- 2. hard data ----------
_F = {}
def _flow(f):
    if f not in _F:
        df = pd.read_csv(io.BytesIO(abs_api.fetch_csv(f, "all", start="1959")[1]), dtype=str)
        df.columns = [c.split(":")[0] for c in df.columns]; _F[f] = df
    return _F[f]

def series(flow, **dims):
    """One ABS series chosen by dimension CODES; anything but exactly one series is an error."""
    d = _flow(flow); m = d["TIME_PERIOD"].str.contains("Q")
    for k, v in dims.items(): m &= d[k].str.split(":").str[0] == v
    x = d[m]
    s = pd.Series(pd.to_numeric(x["OBS_VALUE"], errors="coerce").values, index=pd.PeriodIndex(x["TIME_PERIOD"].str.replace("-Q", "Q"), freq="Q")).dropna().sort_index()
    if s.empty or s.index.has_duplicates: raise LookupError(f"{flow} {dims}: need exactly one series, got {len(s)} rows with duplicates={s.index.has_duplicates}")
    return s

def load():
    """(contributions by partial, actual component contributions for the oracles, share-known inputs)."""
    A = lambda m, i, sec: series("ANA_EXP", MEASURE=m, DATA_ITEM=i, SECTOR=sec, TSEST="20")
    Y, N = A("VCH", "GPM", "SSS"), A("C", "GPM", "SSS")
    con = lambda s: s.diff() / Y.shift(1) * 100
    scaled = lambda vol, nom: vol.pct_change() * 100 * (nom / N).shift(1)          # growth x size relative to GDP in the previous quarter
    bop = lambda i: series("BOP", MEASURE="2", DATA_ITEM=i, TSEST="20", FREQ="Q", UNIT_MULT="6")
    x, m = bop("110"), bop("120").abs(); gx, gm = bop("1000"), bop("2000").abs()
    Q = lambda me, p, sc="TOT": series("QBIS", MEASURE=me, PRICE_ADJUSTMENT=p, INDUSTRY="TOT", SCOPE=sc, TSEST="20", REGION="AUS")
    cx = lambda a, p: series("CAPEX", MEASURE="M1", PRICE_ADJUSTMENT=p, ASSET=a, INDUSTRY="TOT", TSEST="20", STATE="AUS")
    cw = lambda o, p: series("CWD", PRICE_ADJUSTMENT=p, SECTOR_OWN=o, CONSTRUCTION_TYPE="TOT", TSEST="20", REGION="AUS") / 1000
    rt = lambda me: series("RT", MEASURE=me, INDUSTRY="20", TSEST="20", REGION="AUS", FREQ="Q")
    hs = lambda p: series("HSI_Q", MEASURE="7", CATEGORY="TOT", PRICE_ADJUSTMENT=p, TSEST="20", STATE="AUS")
    try: rn = rt("M1")
    except LookupError:                                                             # current-price retail is monthly: add up the quarter
        d = _flow("RT"); k = (d["MEASURE"].str[:2] == "M1") & (d["INDUSTRY"].str[:3] == "20:") & (d["TSEST"].str[:2] == "20") & (d["REGION"].str[:3] == "AUS") & (d["FREQ"].str[0] == "M")
        mth = pd.Series(pd.to_numeric(d[k]["OBS_VALUE"]).values, index=pd.PeriodIndex(d[k]["TIME_PERIOD"], freq="M")).sort_index()
        c = mth.groupby(mth.index.asfreq("Q")).count(); rn = mth.groupby(mth.index.asfreq("Q")).sum()[c == 3]
    retail, hsi = scaled(rt("M3"), rn), scaled(hs("CVM"), hs("CUR"))
    inv = Q("M3", "CVM"); prof, wage = Q("M7", "CUR", "2"), Q("M5", "CUR")
    C = {"net_exports": con(x) - con(m), "gov_consumption": con(A("VCH", "FCE", "GGS")), "public_investment": con(A("VCH", "GFC", "GSS")),
         "consumption": hsi.combine_first(retail), "goods_exports": con(gx), "goods_imports": -con(gm), "equipment": con(cx("2", "CVM")),
         "construction": con(cw("1", "CVM")), "inventories": inv.diff().diff() / Y.shift(1) * 100, "profits": prof.diff() / N.shift(1) * 100,
         "wages": wage.diff() / N.shift(1) * 100}
    C = pd.DataFrame({k: v.dropna() for k, v in C.items()}).sort_index()
    act = pd.DataFrame({"household": con(A("VCH", "FCE", "PHS")), "private_investment": con(A("VCH", "GFC", "PSS")), "gov_consumption": C["gov_consumption"],
                        "public_investment": C["public_investment"], "net_exports": C["net_exports"], "inventories": A("TCH", "IST", "SSS"), "discrepancy": A("TCH", "SDE", "SSS")})
    nom = pd.DataFrame({"household": A("C", "FCE", "PHS"), "private_investment": A("C", "GFC", "PSS"), "gov_consumption": A("C", "FCE", "GGS"),
                        "public_investment": A("C", "GFC", "GSS"), "exports": A("C", "XGS", "SSS"), "imports": A("C", "MGS", "SSS")})
    bn = lambda i: series("BOP", MEASURE="1", DATA_ITEM=i, TSEST="20", FREQ="Q", UNIT_MULT="6").abs()
    cover = pd.DataFrame({"household": hs("CUR").combine_first(rn) / nom["household"], "private_investment": (cx("2", "CUR") + cw("1", "CUR")) / nom["private_investment"],
                          "exports": bn("1000") / nom["exports"], "imports": bn("2000") / nom["imports"]}).clip(upper=1.0)
    return C, act, nom, cover

def news(C):
    """Each contribution less its mean over the latest WIN calm quarters published before it."""
    out = {}
    for k in C:
        s = C[k].dropna(); v = s[[calm(q) for q in s.index]]
        m = {t: (lambda p: p.mean() if len(p) >= MIN_MEAN else np.nan)(v[v.index < t].tail(WIN)) for t in s.index}
        out[k] = s - pd.Series(m)
    return pd.DataFrame(out)

def share_known(nom, cover, stage):
    """Real-time share of expenditure measured at a stage, sized with the previous quarter's values."""
    n, c = nom.shift(1), cover.shift(1); part = pd.DataFrame(0.0, index=n.index, columns=n.columns)
    _, proxies, official = STAGES[stage]
    if "consumption" in proxies: part["household"] = c["household"]
    if "goods_exports" in proxies: part["exports"], part["imports"] = c["exports"], c["imports"]
    if "equipment" in proxies: part["private_investment"] = c["private_investment"]
    if official: part[["gov_consumption", "public_investment", "exports", "imports"]] = 1.0
    return ((n * part.fillna(0.0)).sum(axis=1) / n.sum(axis=1)).where(n.notna().all(axis=1))

def ridge(X, y, z):
    """Standardised ridge without intercept (news are already centred), penalty by leave-one-out. Returns (forecast, coefficients in points, penalty)."""
    sd = np.sqrt((X ** 2).mean(axis=0)); M = X / sd
    U, sv, Vt = np.linalg.svd(M, full_matrices=False); Uy = U.T @ y; best = None
    for lam in GRID:
        f = sv ** 2 / (sv ** 2 + lam); h = ((U ** 2) * f).sum(axis=1)
        mse = float(np.mean(((y - U @ (f * Uy)) / (1 - h)) ** 2))
        if best is None or mse < best[0]: best = (mse, lam)
    b = Vt.T @ ((sv / (sv ** 2 + best[1])) * Uy) / sd
    return float(z @ b), b, float(best[1])

def stage_backtest(g, trend, adj, s, N, proxies, official, joint=True, extra=None):
    """Pseudo-real-time estimates at one stage. N: news by partial. extra: additional news used one for one (oracles only)."""
    rows = []
    off = list(official); use = list(proxies) + off
    for t in trend.index:
        if t not in N.index and use: continue
        sk = float(s.get(t, 0.0)) if s is not None else 0.0
        if sk != sk: continue
        a = (1.0 - sk) * float(adj.get(t, 0.0)); o = N.loc[t, off] if off else pd.Series(dtype=float)
        if len(o) and o.isna().any(): continue
        base = float(trend[t]) + a + float(o.sum()) + (float(extra.get(t, 0.0)) if extra is not None else 0.0)
        rem, coef, lam = 0.0, {}, None
        if joint and use:
            past = [q for q in trend.index if q < t and calm(q) and q in N.index and g.get(q, np.nan) == g.get(q, np.nan)]
            cols = [c for c in use if N.at[t, c] == N.at[t, c] and N.loc[past, c].notna().sum() >= MIN_TRAIN]
            if cols:
                P = N.loc[past, cols].dropna()
                y = pd.Series({q: g[q] - trend[q] - (1.0 - float(s.get(q, 0.0))) * adj.get(q, 0.0) - (N.loc[q, off].sum() if off else 0.0)
                                  - (extra.get(q, 0.0) if extra is not None else 0.0) for q in P.index}).dropna()
                P = P.loc[y.index]
                if len(P) >= MIN_TRAIN:
                    rem, b, lam = ridge(P.values, y.values, N.loc[t, cols].values.astype(float)); coef = dict(zip(cols, b))
        rows.append(dict(q=t, actual=float(g.get(t, np.nan)), trend=float(trend[t]), survey=a, official=float(o.sum()), remainder=rem, model=base + rem, share=sk, coef=coef, lam=lam))
    return pd.DataFrame(rows).set_index("q")

# ---------- scoring ----------
def rmse(e): e = np.asarray(e, float); return float(np.sqrt(np.mean(e ** 2))) if len(e) else None

def scores(actual, preds, D, start=START):
    """RMSE for every model on identical quarters: all, strong, calm, since 2012Q3, and the pandemic for information only."""
    d = pd.DataFrame({"actual": actual, **preds}).dropna(); d = d[d.index >= start]
    c = np.array([calm(q) for q in d.index]); big = (D.reindex(d.index).abs() >= 1).values
    masks = {"all": c, "strong": c & big, "calm": c & ~big, "since2012": c & (d.index >= SINCE), "pandemic": ~c}
    out = {k: {"n": int(m.sum()), **{p: rmse((d["actual"] - d[p])[m]) for p in preds}} for k, m in masks.items()}
    e = lambda p: (d["actual"] - d[p])[c].values
    out["p"] = {f"{a} vs {b}": nowcast.dm_test(e(b), e(a))[1] for a in preds for b in preds if a != b}
    return out

# ---------- the declared run ----------
def saved(path):
    """Trend, actual and index D by quarter and horizon, as saved by the 8 December job with a 1985Q1 start."""
    J = json.load(open(path))["series"]; out = {}
    for h, d in J.items():
        f = pd.DataFrame(d).T; f.index = pd.PeriodIndex(f.index, freq="Q"); out[h] = f.astype(float).sort_index()
    return out

def run(D, data, blend=None):
    C, act, nom, cover = data; N, Na = news(C), news(act)
    res = {"checks": [], "survey": {}, "stages": {}}; adj = {}
    for h, age in (("prev", 1), ("now", 1), ("next", 2)):
        d = D[h]; err = d["actual"] - d["trend"]
        cur, _ = survey_adj(d["D"], err, age, cap=0.3, shrink=10, transform=False)
        res["checks"].append((f"{h}: current rule reproduced, max difference", float((cur - d["linear_cap03"]).abs().max())))
        adj[h] = cur
        if h == "next": continue
        P = {"trend": d["trend"], "fixed": d["trend"] + cur}
        for k in (1.0, 0.8, 1.2): P["rule" if k == 1.0 else f"rule_{k}"] = d["trend"] + survey_adj(d["D"], err, age, knot=k)[0]
        adj[h] = P["rule"] - d["trend"]; res["survey"][h] = scores(d["actual"], P, d["D"])
    bt = {}
    for st, (h, px, of) in STAGES.items():
        d = D[h]; bt[st] = stage_backtest(d["actual"], d["trend"], adj[h], share_known(nom, cover, st), N, px, of)
        res["stages"][st] = scores(bt[st]["actual"], {"trend": bt[st]["trend"], "model": bt[st]["model"]}, d["D"])
    p = D["prev"]; g, tr, ad = p["actual"], p["trend"], adj["prev"]; sk = share_known(nom, cover, "d62")
    G = N.copy(); G["net_exports"] = N["goods_exports"] + N["goods_imports"]
    P = {"trend": tr, "fixed": tr + p["linear_cap03"], "rule_only": tr + ad, "d55": bt["d55"]["model"], "d61": bt["d61"]["model"], "full": bt["d62"]["model"],
         "no_income": stage_backtest(g, tr, ad, sk, N, [c for c in PROXY61 if c not in ("profits", "wages")], OFFICIAL)["model"],
         "straight": stage_backtest(g, tr, ad, sk, N, (), OFFICIAL, joint=False)["model"],
         "goods_only": stage_backtest(g, tr, ad, sk, G, (), ("net_exports",), joint=False)["model"],
         "oracle_exp": stage_backtest(g, tr, ad * 0, None, N, (), OFFICIAL, joint=False, extra=Na[["household", "private_investment", "inventories"]].sum(axis=1, skipna=False))["model"],
         "oracle_hh": stage_backtest(g, tr, ad, sk, N, [c for c in PROXY61 if c != "consumption"], OFFICIAL, extra=Na["household"])["model"]}
    if blend is not None: P["blend"] = blend
    res["day_before"] = scores(g, P, p["D"])
    s = act["discrepancy"]; res["discrepancy_sd"] = {f"{a} to {b}": float(s[a:b].std()) for a, b in (("2000Q1", "2011Q4"), ("2012Q1", "2019Q4"), ("2022Q1", str(s.dropna().index[-1])))}
    S, B = res["survey"], res["day_before"]
    res["verdict"] = {"survey rule": all(S[h][k]["rule"] < min(S[h][k]["trend"], S[h][k]["fixed"]) for h in ("now", "prev") for k in ("all", "strong")),
                      "day before": all(B[k]["full"] < B[k][m] for k in ("all", "since2012") for m in ("trend", "fixed", "blend") if m in P),
                      "0.25 point aim": B["all"]["full"] <= 0.25}
    return res, bt

def text(res):
    tab = lambda s: "\n".join(f"  {m:<12}" + "".join(f"{s[k][m]:>11.3f}" if s[k][m] is not None else f"{'-':>11}" for k in ("all", "strong", "calm", "since2012", "pandemic"))
                              for m in s["all"] if m != "n")
    head = lambda s: f"  {'RMSE, points':<12}" + "".join(f"{k + ' ' + str(s[k]['n']):>11}" for k in ("all", "strong", "calm", "since2012", "pandemic"))
    L = ["GDP METHOD 2: BACKTEST (pipeline/gdp_method2.py; rules declared in commit 7db7627 before the run). INTERNAL.", "Latest-vintage data. Pandemic quarters are information only.", ""]
    L += [f"  check: {n} {v:.1e}" for n, v in res["checks"]]
    for h, s in res["survey"].items():
        L += ["", f"SURVEY RULE, {h}", head(s), tab(s)] + [f"  p {k}: {v:.2f}" for k, v in s["p"].items() if k in ("rule vs trend", "rule vs fixed")]
    for st, s in res["stages"].items(): L += ["", f"STAGE {st}", head(s), tab(s), f"  p model vs trend: {s['p']['model vs trend']:.2f}"]
    s = res["day_before"]; L += ["", "DAY BEFORE, all comparisons", head(s), tab(s)] + [f"  p {k}: {v:.2f}" for k, v in s["p"].items() if k.startswith("full vs")]
    L += ["", "Standard deviation of the statistical discrepancy's contribution to growth: " + "; ".join(f"{k}: {v:.2f}" for k, v in res["discrepancy_sd"].items())]
    return "\n".join(L + ["", "PASS MARK"] + [f"  {k}: {'met' if v else 'NOT met'}" for k, v in res["verdict"].items()])

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--series", required=True); ap.add_argument("--blob"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv); blend = None
    if a.blob: blend = pd.Series({pd.Period(q, "Q"): m for q, _, m in json.load(open(a.blob))["variants"]["combo_anchored_ex"]["prev"]})
    res, _ = run(saved(a.series), load(), blend); t = text(res); print(t)
    o = pathlib.Path(a.out); o.mkdir(parents=True, exist_ok=True)
    (o / "report.txt").write_text(t); (o / "results.json").write_text(json.dumps(res, default=float, indent=1))

if __name__ == "__main__":
    main()
