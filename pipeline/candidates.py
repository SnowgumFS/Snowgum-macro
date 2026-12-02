"""Manual discovery for the GDP nowcast. Lists (1) ABS dataflows by theme and (2) series in selected RBA tables.
Writes docs/data/candidates.txt so a human can read it, then pick series. Nothing here feeds any model."""
import io, pathlib, sys
import pandas as pd
from . import abs_api
from .http import get
import csv, io

THEMES = {
    "household spending / retail": ["retail", "household spending"],
    "trade": ["international trade", "merchandise", "goods and services"],
    "building and construction": ["building approvals", "building activity", "construction", "dwelling"],
    "labour": ["labour force", "hours", "job vacanc", "payroll", "labour account", "jobs", "employment"],
    "business and investment": ["business indicators", "capital expenditure", "private new capital", "inventories", "company profits"],
    "prices and wages": ["consumer price", "wage price", "producer price", "export price", "import price"],
    "credit and housing": ["lending", "housing finance", "residential property", "total value of dwellings"],
    "activity and other": ["motor vehicle", "tourism", "overseas arrivals", "industrial", "mining", "agricult", "national accounts", "income", "balance of payments"],
}
RBA = {"f1": "interest rates", "f2": "capital market yields, government bonds", "f3": "capital market yields, other",
       "f11.1": "exchange rates", "d1": "credit and money aggregates", "d2": "lending and credit aggregates",
       "g3": "inflation expectations", "i2": "commodity prices"}

def rba_table(code):
    url = f"https://www.rba.gov.au/statistics/tables/csv/{code}-data.csv"
    rows = list(csv.reader(io.StringIO(get(url, retries=2).content.decode("utf-8-sig", errors="replace"))))
    h = {r[0].strip(): r for r in rows if r and r[0].strip() in ("Title", "Series ID", "Frequency", "Units")}
    ids, titles = h["Series ID"], h["Title"]
    return url, [(ids[j].strip(), titles[j].strip(), h.get("Frequency", [""] * len(ids))[j].strip()) for j in range(1, len(ids))]

def main(path="docs/data/candidates.txt"):
    out = ["CANDIDATE SOURCES FOR THE GDP NOWCAST (discovery only; nothing here is used by any model yet)", ""]
    flows = abs_api.list_dataflows()
    out.append(f"ABS dataflows available: {len(flows)}\n")
    skip = ("C21_", "C16_", "ABS_C", "ABS_CENSUS", "C11_", "C06_", "C01_")
    seen = set()
    for theme, terms in THEMES.items():
        hits = [(i, n) for i, n in flows if any(t in n.lower() for t in terms) and not i.startswith(skip) and i not in seen]
        seen.update(i for i, _ in hits)
        out.append(f"== ABS: {theme} ({len(hits)} flows)")
        out += [f"   {i} = {n}" for i, n in hits[:40]]
        out.append("")
    out.append("== RBA statistical tables (series ID = title [frequency])")
    for code, label in RBA.items():
        try:
            url, items = rba_table(code)
            out.append(f"-- {code}: {label}  {url}  ({len(items)} series)")
            out += [f"   {i} = {t} [{f}]" for i, t, f in items[:45]]
        except Exception as e:
            out.append(f"-- {code}: {label}: could not read ({str(e)[:120]})")
        out.append("")
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out)); print("\n".join(out))

# Pre-specified candidate pool (chosen for economic relevance to GDP, BEFORE any backtest is looked at).
POOL = ["HSI_M", "RT", "ITGS", "BOP_GOODS", "BA_GCCSA", "BUILDING_ACTIVITY", "CWD", "JV", "LF_HOURS", "LABOUR_ACCT_Q",
        "CAPEX", "QBIS", "ANA_SFD", "LEND_HOUSING", "LEND_BUSINESS", "LEND_PERSONAL", "RPPI", "CPI_M", "WPI",
        "ITPI_EXP", "ITPI_IMP", "PPI_FD", "ANA_EXP", "BOP"]
KEEP = ("seasonally adjusted", "trend")

def scan_flow(flow, start="2024"):
    """Compact description of one flow: dimensions with their distinct values, and the headline-looking series
    (Australia total, seasonally adjusted or trend) as full identity strings."""
    _, raw = abs_api.fetch_csv(flow, "all", start=start)
    df = pd.read_csv(io.BytesIO(raw), dtype=str)
    skip = ("DATAFLOW", "DECIMALS", "UNIT_MULT", "BASE_PERIOD", "OBS_", "TIME_PERIOD")
    dims = [c for c in df.columns if not c.upper().startswith(skip)]
    ids = df[dims].fillna("").agg(" | ".join, axis=1).unique()
    out = [f"-- flow {flow}: {len(df)} rows, {len(ids)} series", "   dimensions:"]
    for d in dims:
        vals = sorted(df[d].dropna().unique())
        out.append(f"     {d} ({len(vals)}): " + "; ".join(vals[:14]) + (" ..." if len(vals) > 14 else ""))
    head = [i for i in ids if any(k in i.lower() for k in KEEP) and ("| AUS" in i or "Australia" in i)]
    out.append(f"   headline-looking series (Australia, seasonally adjusted or trend): {len(head)}")
    out += [f"     {i}" for i in head[:70]]
    return out

def main_series(path="docs/data/candidate_series.txt", pool=POOL):
    out = ["SERIES INSIDE THE SHORTLISTED ABS FLOWS (discovery only; nothing here is used by any model yet)", ""]
    for flow in pool:
        try:
            out += scan_flow(flow)
        except Exception as e:
            out.append(f"-- flow {flow}: could not scan ({str(e)[:150]})")
        out.append("")
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out)); print("\n".join(out))

if __name__ == "__main__":
    main_series() if sys.argv[1:] == ["series"] else main()
