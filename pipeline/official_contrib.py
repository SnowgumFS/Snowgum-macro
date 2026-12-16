"""Official expected contributions to GDP growth, read from the two ABS releases that come out the day before GDP.

Neither is in the ABS Data API in this form, and quarterly Government Finance Statistics is not in it at all. Each release page says in
words what it is 'expected to contribute' (or 'detract'), to 0.1 points. The reader accepts only a sentence that names the right item and
the right quarter's page; if it finds none, or two different figures, it returns None: a missing figure is never guessed."""
import html, re
import pandas as pd
from .http import get

BASE = "https://www.abs.gov.au/statistics/economy/"
PAGES = {"gfs": BASE + "government/government-finance-statistics-australia/", "bop": BASE + "international-trade/balance-payments-and-international-investment-position-australia/"}
ITEMS = {"public_demand": ("gfs", r"public(?: sector)? demand"), "gov_consumption": ("gfs", r"general government final consumption expenditure"),
         "public_investment": ("gfs", r"total public gross fixed capital formation"), "net_exports": ("bop", r"(?:balance on goods and services|net (?:exports|trade)|trade surplus|trade balance)")}
MONTH = {1: "mar", 2: "jun", 3: "sep", 4: "dec"}; NAME = {1: "March", 2: "June", 3: "September", 4: "December"}
MOVE = r"expected to (contribute|add|detract|subtract)\s*(?:by\s*)?(-?\d+\.\d+)\s*(?:ppt|percentage points?)"
NIL = r"expected to (?:have (?:no|a negligible|a nil)|make no)"

def plain(page):
    t = re.sub(r"<(script|style).*?</\1>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).replace("−", "-").replace("–", "-")

def read(text, item):
    """The stated contribution in points, or None."""
    found = set()
    for m in re.finditer(ITEMS[item][1], text, re.I):
        w = text[m.end(): m.end() + 260]; w = re.split(r"(?<=[a-z\)])\.\s|(?<=20\d\d)\.?\s(?=[A-Za-z]+ )(?!GDP|chain|volume|quarter|movement|estimate)", w)[0]
        x = re.search(MOVE, w, re.I)
        if x:
            if any(re.search(p, w[: x.start()], re.I) for k, (_, p) in ITEMS.items() if k != item): continue          # the figure belongs to another item
            v = abs(float(x.group(2))); found.add(-v if x.group(1).lower() in ("detract", "subtract") else (float(x.group(2))))
        elif re.search(NIL, w, re.I): found.add(0.0)
    return found.pop() if len(found) == 1 else None

def fetch(q):
    """All items for one quarter from the ABS pages. A page that is not out yet gives None."""
    q = pd.Period(q, "Q"); T = {}
    for k, u in PAGES.items():
        try: t = plain(get(f"{u}{MONTH[q.quarter]}-{q.year}", retries=1, timeout=60).text)
        except RuntimeError: t = ""
        T[k] = t if f"{NAME[q.quarter]} {q.year}" in t or f"{NAME[q.quarter]} quarter {q.year}" in t else ""
    return {i: read(T[p], i) for i, (p, _) in ITEMS.items()}
