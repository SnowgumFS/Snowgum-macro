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


# ---------- the decision itself, on the day ----------
CASH_PAGE = "https://www.rba.gov.au/statistics/cash-rate/"

def decisions(page):
    """Rows of the RBA's table of interest rate decisions, newest first: [(effective date, change, target)]. Decisions to hold are listed too."""
    import re
    out = []
    for r in re.findall(r"<tr.*?</tr>", re.sub(r"<!--.*?-->", "", page, flags=re.S), re.S):
        c = [re.sub(r"<[^>]+>|&nbsp;", " ", x).strip() for x in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)]
        if len(c) < 3: continue
        try: out.append((pd.to_datetime(c[0], format="%d %b %Y"), float(c[1].replace("\u2212", "-").replace("&minus;", "-")), float(c[2])))
        except ValueError: continue
    return sorted(out, reverse=True)

def with_announced(cash, rows):
    """The daily table runs a day or two behind, so on decision day the new target is only in the RBA's table of decisions. It is added, dated the
    day it takes effect, only if the two sources agree on everything they both cover and the row's own arithmetic holds. Returns (series, note)."""
    if not rows: return cash, "no decision table"
    last = cash.index[-1]; old = [r for r in rows if r[0] <= last][:8]
    if not old or any(abs(float(cash[cash.index >= d].iloc[0]) - t) > 1e-9 for d, _, t in old): return cash, "decision table disagrees with table F1: not used"
    new = [r for r in rows if r[0] > last]
    if not new: return cash, "nothing newer than table F1"
    if len(new) > 1: return cash, "more than one decision newer than table F1: not used"
    d, c, t = new[0]
    if abs(float(cash.iloc[-1]) + c - t) > 1e-9 or abs(c) > 1.0: return cash, "newest decision does not add up: not used"
    return pd.concat([cash, pd.Series({d: t})]), f"target of {t:.2f}% from {d.date()} added from the RBA's decision table"

def announced(cash):
    """Never raises: without the table the page simply waits for F1, as before."""
    try: return with_announced(cash, decisions(get(CASH_PAGE, retries=2, timeout=60).text))
    except Exception as e: return cash, f"decision table not read: {type(e).__name__}"
