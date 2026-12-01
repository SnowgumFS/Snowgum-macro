"""RBA statistical-table CSV reader. Verifies the series ID and title before trusting a value."""
import csv, io
import pandas as pd
from .http import get

def fetch_series(url, series_id, title_contains):
    raw = get(url).content
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig", errors="replace"))))
    hdr = {r[0].strip(): r for r in rows if r and r[0].strip() in ("Title", "Series ID")}
    ids = [c.strip() for c in hdr["Series ID"]]
    titles = [c.strip() for c in hdr["Title"]]
    listing = "; ".join(f"{i} = {t}" for i, t in list(zip(ids, titles))[1:25])
    if series_id not in ids:
        raise RuntimeError(f"RBA series {series_id} not found in {url}. Series present (ID = title): {listing}")
    j = ids.index(series_id)
    title = titles[j]
    if title_contains.lower() not in title.lower():
        raise RuntimeError(f"RBA series {series_id} title is '{title}', expected it to contain '{title_contains}'. "
                           f"Series present (ID = title): {listing}")
    start = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Series ID") + 1
    pts = {}
    for r in rows[start:]:
        if len(r) > j and r[j].strip() not in ("", "n/a"):
            d = pd.to_datetime(r[0], dayfirst=True, errors="coerce")
            if pd.notna(d):
                pts[d] = float(r[j])
    return raw, pd.Series(pts).sort_index(), f"{series_id} | {title}"


def series_meta(url, series_id):
    """The table's own description rows for one series (Description, Units, Type, Frequency, Source...), so a series is never assumed to
    be the seasonally adjusted, trend or original version without the RBA saying so."""
    rows = list(csv.reader(io.StringIO(get(url).content.decode("utf-8-sig", errors="replace"))))
    ids = next(r for r in rows if r and r[0].strip() == "Series ID")
    j = [c.strip() for c in ids].index(series_id)
    return {r[0].strip(): r[j].strip() for r in rows if r and r[0].strip() in ("Title", "Description", "Frequency", "Type", "Units", "Source", "Publication date") and len(r) > j}
