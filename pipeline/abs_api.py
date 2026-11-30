"""ABS Data API client (free, no key). Series are chosen by label terms and must resolve to exactly one."""
import io
import pandas as pd
from .http import get

BASE = "https://data.api.abs.gov.au/rest"

def list_dataflows():
    j = get(f"{BASE}/dataflow/ABS", {"Accept": "application/vnd.sdmx.structure+json"}).json()
    out = []
    for d in j["data"]["dataflows"]:
        name = d.get("name") or (d.get("names") or {}).get("en", "")
        out.append((d["id"], name))
    return out

def resolve_flow(spec, flows):
    if spec.get("dataflow_id"):
        return spec["dataflow_id"]
    hits = [(i, n) for i, n in flows if spec["dataflow_name"].lower() in n.lower()]
    if len(hits) != 1:
        raise RuntimeError(f"Dataflow name '{spec['dataflow_name']}' matched {len(hits)} flows; set dataflow_id. Candidates: {hits}")
    return hits[0][0]

def fetch_csv(flow, key="all", start="1978"):
    url = f"{BASE}/data/{flow}/{key}?startPeriod={start}"
    r = get(url, {"Accept": "application/vnd.sdmx.data+csv;labels=both"})
    return url, r.content

def _period(s, freq):
    return pd.Period(str(s).replace("-Q", "Q"), freq=freq)

def select_series(csv_bytes, match, exclude, freq):
    """Return (series, identity_label). Raises unless exactly one series matches all terms."""
    df = pd.read_csv(io.BytesIO(csv_bytes), dtype=str)
    tcol = next(c for c in df.columns if c.upper().startswith("TIME_PERIOD"))
    vcol = next(c for c in df.columns if c.upper().startswith("OBS_VALUE"))
    # Version stamps, decimals and rebasing labels are left out of the identity so routine ABS updates
    # do not trip the pin check; everything that defines WHAT the series measures stays in.
    # Observation-level attributes (OBS_STATUS such as "r: revised") describe single data points, not the series.
    skip = ("DATAFLOW", "DECIMALS", "UNIT_MULT", "BASE_PERIOD", "OBS_", "TIME_PERIOD")
    dims = [c for c in df.columns if c not in (tcol, vcol) and not c.upper().startswith(skip)]
    df["_id"] = df[dims].fillna("").agg(" | ".join, axis=1)
    ids = [i for i in df["_id"].unique()
           if all(m.lower() in i.lower() for m in match) and not any(x.lower() in i.lower() for x in exclude)]
    if len(ids) != 1:
        msg = f"Series spec matched {len(ids)} series (need exactly 1): {ids[:8]}"
        if not ids:
            # Say which terms are the problem and show the nearest real labels, so the spec can be corrected from facts.
            low = {i: i.lower() for i in df["_id"].unique()}
            per = {m: sum(m.lower() in v for v in low.values()) for m in match}
            score = {i: sum(m.lower() in v for m in match) for i, v in low.items()}
            best = max(score.values())
            near = [i for i, sc in score.items() if sc == best][:6]
            msg += f" | series matching each term alone: {per} | closest labels ({best} of {len(match)} terms): {near}"
        raise RuntimeError(msg)
    sub = df[df["_id"] == ids[0]]
    s = pd.Series(pd.to_numeric(sub[vcol], errors="coerce").values,
                  index=[_period(t, freq) for t in sub[tcol]]).dropna().sort_index()
    return s, ids[0]
