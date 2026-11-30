"""RBA statistical-table CSV reader. Verifies the series ID and title before trusting a value."""
import csv, io
import pandas as pd
from .http import get

def fetch_series(url, series_id, title_contains):
    raw = get(url).content
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig", errors="replace"))))
    hdr = {r[0].strip(): r for r in rows if r and r[0].strip() in ("Title", "Series ID")}
    ids = [c.strip() for c in hdr["Series ID"]]
    if series_id not in ids:
        raise RuntimeError(f"RBA series {series_id} not found in {url}; IDs present: {ids[1:12]}")
    j = ids.index(series_id)
    title = hdr["Title"][j]
    if title_contains.lower() not in title.lower():
        raise RuntimeError(f"RBA series {series_id} title is '{title}', expected it to contain '{title_contains}'")
    start = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Series ID") + 1
    pts = {}
    for r in rows[start:]:
        if len(r) > j and r[j].strip() not in ("", "n/a"):
            d = pd.to_datetime(r[0], dayfirst=True, errors="coerce")
            if pd.notna(d):
                pts[d] = float(r[j])
    return raw, pd.Series(pts).sort_index(), f"{series_id} | {title}"
