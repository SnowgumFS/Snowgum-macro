"""Verification for a component (expenditure-side) GDP model. DISCOVERY AND INTEGRITY ONLY: nothing here feeds a model yet.

The component model builds GDP growth the way the national accounts do: household consumption + government consumption +
investment + inventories + exports - imports (+ the statistical discrepancy). Before any bridge equation is written, this
module proves from the ABS's own data that
  (1) each expenditure component can be selected as exactly one series (no guessing which row is meant),
  (2) the published contributions to growth add up to published GDP growth (the identity the model will rely on),
  (3) how long each component's history is, and which quarter each was last published for.
It runs in GitHub Actions because the ABS API is not reachable from the build sandbox.
"""
import io, pathlib, sys
import numpy as np, pandas as pd
from . import abs_api

FLOW = "ANA_EXP"
# (label, DATA_ITEM code, SECTOR code). Contribution to growth, chain volume, seasonally adjusted. Selected by CODE, never by position.
COMPONENTS = [
    ("household consumption", "FCE", "PHS"),
    ("government consumption", "FCE", "GGS"),
    ("investment (GFCF, all sectors)", "GFC", "SSS"),
    ("change in inventories", "IST", "SSS"),
    ("exports", "XGS", "SSS"),
    ("imports", "MGS", "SSS"),
    ("statistical discrepancy (E)", "SDE", "SSS"),
]
TOTAL = ("GDP (E)", None, "SSS")           # data item code resolved from the label list: see find_total()
ROUND = 0.05                                # the ABS publishes contributions to ONE decimal place, so each carries up to +/-0.05 of rounding error

def load(csv_bytes):
    df = pd.read_csv(io.BytesIO(csv_bytes), dtype=str)
    tcol = next(c for c in df.columns if c.upper().startswith("TIME_PERIOD"))
    vcol = next(c for c in df.columns if c.upper().startswith("OBS_VALUE"))
    df = df.rename(columns={tcol: "_t", vcol: "_v"})
    df["_v"] = pd.to_numeric(df["_v"], errors="coerce")
    return df

def _col(df, name):
    return next(c for c in df.columns if c == name or c.upper().startswith(name.upper()))

def code(x):
    return str(x).split(":")[0].strip()

def pick(df, measure, item, sector, tsest="20"):
    """The single series for one component, or an error naming what was found. Dimension columns carry 'CODE: label'."""
    m = df[_col(df, "MEASURE")].map(code) == measure
    i = df[_col(df, "DATA_ITEM")].map(code) == item
    s = df[_col(df, "SECTOR")].map(code) == sector
    t = df[_col(df, "TSEST")].map(code) == tsest
    sub = df[m & i & s & t]
    if sub.empty:
        raise LookupError(f"no series for measure={measure} item={item} sector={sector} tsest={tsest}")
    keys = sub[[c for c in df.columns if c.upper().startswith(("UNIT_MEASURE",))]].drop_duplicates()
    if len(keys) != 1:
        raise LookupError(f"{item}/{sector}: {len(keys)} unit variants, need exactly 1")
    s = pd.Series(sub["_v"].values, index=[abs_api._period(t_, "Q") for t_ in sub["_t"]]).dropna()
    if s.index.has_duplicates:
        raise LookupError(f"{item}/{sector}: duplicate periods")
    return s.sort_index()

def find_total(df):
    """The GDP item code, found by label so it is reported rather than assumed."""
    labs = df[_col(df, "DATA_ITEM")].drop_duplicates()
    hits = [x for x in labs if code(x) == "GPM" or "gross domestic product" in x.lower()]
    return hits

def identity(df, measure="TCH", total_item="GPM", total_sector="SSS", components=COMPONENTS):
    comp = {}
    for label, item, sec in components:
        try:
            comp[label] = pick(df, measure, item, sec)
        except LookupError as e:
            comp[label] = e
    ok = {k: v for k, v in comp.items() if isinstance(v, pd.Series)}
    out = {"components": comp, "found": list(ok), "missing": [k for k, v in comp.items() if not isinstance(v, pd.Series)]}
    try:
        tot = pick(df, "PCT_VCH", total_item, total_sector)
    except LookupError as e:
        out["total_error"] = str(e); return out
    X = pd.DataFrame(ok)
    out["total"] = tot
    if X.shape[1]:
        both = X.join(tot.rename("GDP"), how="inner").dropna()
        both["sum"] = both[list(ok)].sum(axis=1)
        both["resid"] = both["GDP"] - both["sum"]
        out["table"] = both
    return out

def identity_levels(df, total_item="GPM", total_sector="SSS", components=COMPONENTS):
    """Unrounded contributions from chain-volume levels: change in the component divided by the previous quarter's GDP."""
    gdp = pick(df, "VCH", total_item, total_sector)
    X = {}
    for label, item, sec in components:
        sign = -1 if item == "MGS" else 1          # imports are subtracted from GDP
        try: X[label] = sign * pick(df, "VCH", item, sec).diff() / gdp.shift(1) * 100
        except LookupError: pass
    if not X: return None
    X = pd.DataFrame(X); g = gdp.pct_change() * 100
    both = X.join(g.rename("GDP"), how="inner").dropna()
    both["sum"] = both[list(X)].sum(axis=1); both["resid"] = both["GDP"] - both["sum"]
    return both

def text(res, flow=FLOW, items=None):
    L = ["COMPONENT-MODEL INTEGRITY CHECK (discovery only; nothing here feeds a model yet)", f"flow {flow}", ""]
    if items:
        L += ["GDP-like data items found: " + "; ".join(items), ""]
    L.append("Components found: " + (", ".join(res["found"]) or "none"))
    if res["missing"]:
        L.append("MISSING: " + "; ".join(f"{k} ({res['components'][k]})" for k in res["missing"]))
    for k in res["found"]:
        s = res["components"][k]
        L.append(f"  {k:34s} {s.index[0]} to {s.index[-1]}  n={len(s):3d}  last={s.iloc[-1]:+.2f}")
    if "total_error" in res:
        L += ["", "TOTAL NOT FOUND: " + res["total_error"]]; return "\n".join(L)
    t = res.get("table")
    if t is not None and len(t):
        k = len(res["found"]); r = t["resid"]; recent = t.tail(40)["resid"]
        bound = ROUND * (k + 1); expect_sd = ROUND / np.sqrt(3) * np.sqrt(k + 1)
        ok = abs(r.mean()) <= max(0.02, 3 * expect_sd / np.sqrt(len(r))) and r.abs().max() <= bound + 1e-9 and r.std() <= 1.4 * expect_sd
        L += ["", f"IDENTITY: GDP growth minus the sum of {k} component contributions, {t.index[0]} to {t.index[-1]} (n={len(t)})",
              f"  mean {r.mean():+.3f}  sd {r.std():.3f}  max |resid| {r.abs().max():.3f}  last 40 quarters max |resid| {recent.abs().max():.3f}",
              f"  one-decimal rounding alone allows |resid| up to {bound:.2f} and gives sd about {expect_sd:.3f}",
              "  PASS (residual is consistent with rounding: no bias, no excess spread)" if ok else
              "  FAIL: the residual is larger than rounding explains; do not build on these components until explained",
              "", "Last 8 quarters (contribution, percentage points):", t.tail(8).round(2).to_string()]
    lv = res.get("levels")
    if lv is not None and len(lv):
        r = lv["resid"]
        L += ["", f"CROSS-CHECK FROM CHAIN-VOLUME LEVELS (unrounded): contribution = change in component / previous GDP, n={len(lv)}",
              f"  mean {r.mean():+.3f}  sd {r.std():.3f}  max |resid| {r.abs().max():.3f}  (chain-volume levels are not exactly additive, so small gaps are expected)"]
    return "\n".join(L)

def main(path="docs/data/component_check.txt"):
    _, raw = abs_api.fetch_csv(FLOW, "all", start="1990")
    df = load(raw)
    res = identity(df)
    try: res["levels"] = identity_levels(df)
    except Exception as e: print("levels cross-check failed:", e)
    out = text(res, items=find_total(df))
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(out); print(out)
    return res

if __name__ == "__main__":
    main()
