"""Other published forecasts beside Snowgum's (config/comparisons.yaml). Like is compared with like: our figure is shown only when we have an
estimate for the same quarter on the same basis. Where we make no forecast the table says so, and the latest official figure is shown with its own
period, so it cannot be mistaken for one. Expired entries are dropped here, not by hand."""
import pathlib
import pandas as pd, yaml

FILE = pathlib.Path(__file__).resolve().parent.parent / "config/comparisons.yaml"
BASES = {"gdp": ("annual", "quarterly"), "unemployment": ("level",), "trimmed_mean": ("annual",)}
NEEDS = ("measure", "basis", "period", "value", "publisher", "edition", "date", "link", "expires")

def valid(e):
    return all(e.get(k) not in (None, "") for k in NEEDS) and e["basis"] in BASES.get(e["measure"], ()) and str(e["link"]).startswith("https://") and pd.Timestamp(e["expires"]) > pd.Timestamp(e["date"])

def ours(e, G):
    if e["measure"] != "gdp" or G.get("status") != "ok": return None
    x = next((x for x in (G.get("horizons") or {}).values() if x["target"] == str(e["period"])), None)
    return None if x is None else x.get("yoy") if e["basis"] == "annual" else x["point"]

def latest(e, out):
    L, B = out["latest"], (out.get("banner") or {}).get("gdp_annual")
    if e["measure"] == "gdp": x = (B and {"value": B["value"], "period": B["period"]}) if e["basis"] == "annual" else L["gdp_qoq"]
    else: x = L["unemployment_rate" if e["measure"] == "unemployment" else "trimmed_mean_annual"]
    return {"value": round(x["value"], 2), "period": str(x["period"])} if x else None

def build(out, today, entries=None):
    E = entries if entries is not None else yaml.safe_load(open(FILE)) or []; G = out.get("gdp") or {}
    return [{"measure": e["measure"], "basis": e["basis"], "period": str(e["period"]), "value": e["value"], "publisher": e["publisher"], "edition": e["edition"], "date": str(e["date"]), "link": e["link"],
             "ours": ours(e, G), "latest": latest(e, out)} for e in E if valid(e) and pd.Timestamp(e["date"]) <= pd.Timestamp(today) < pd.Timestamp(e["expires"])]
