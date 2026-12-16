"""Reads release dates from the ABS calendar and compares them with config/release_calendar.yaml, so a moved or mistyped date is noticed."""
import html, re
import pandas as pd

URL = "https://www.abs.gov.au/release-calendar/future-releases/{:%Y%m}/all"
TITLES = {"Labour Force, Australia": ("labour_force", "M"), "Consumer Price Index, Australia": ("cpi", "M"),
          "Australian National Accounts: National Income, Expenditure and Product": ("gdp", "Q")}

def parse(page):
    """{kind: {period: date}} from one calendar page."""
    t = re.sub(r"<(script|style).*?</\1>", "", page, flags=re.S)
    L = [x.strip() for x in html.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n") if x.strip()]; out = {}
    for i, x in enumerate(L):
        if x not in TITLES or i == 0: continue
        d = re.search(r"(\d{1,2} [A-Z][a-z]+ \d{4})", L[i - 1]); near = L[i:i + 8]
        if not d or "Reference period" not in near: continue
        ref = near[near.index("Reference period") + 1:][:1]
        if not ref or not re.fullmatch(r"[A-Z][a-z]+ \d{4}", ref[0]): continue
        kind, f = TITLES[x]; out.setdefault(kind, {})[str(pd.Period(pd.Timestamp("1 " + ref[0]), f))] = pd.Timestamp(d.group(1)).date()
    return out

def fetch(today, months=6):
    from .http import get
    out = {}
    for p in pd.period_range(pd.Period(today, "M"), periods=months, freq="M"):
        try:
            for k, v in parse(get(URL.format(p.start_time), retries=2, timeout=60).text).items(): out.setdefault(k, {}).update(v)
        except Exception as e: print("ABS calendar page not read:", p, e)
    return out

def differences(cal, abs_dates, today):
    """Plain sentences: dates that differ, and dates the ABS has announced that our file does not have yet."""
    out = []; names = {"labour_force": "jobs", "cpi": "inflation", "gdp": "GDP"}
    for kind, d in sorted(abs_dates.items()):
        ours = {str(k): pd.Timestamp(v).date() for k, v in (cal.get(kind) or {}).items()}
        for p, day in sorted(d.items()):
            if day < pd.Timestamp(today).date(): continue
            if p not in ours and (kind == "gdp" or (day - pd.Timestamp(today).date()).days <= 45): out.append(f"The ABS lists {names[kind]} for {p} on {day}; config/release_calendar.yaml has no date for it.")
            elif p in ours and ours[p] != day: out.append(f"The ABS lists {names[kind]} for {p} on {day}; config/release_calendar.yaml says {ours[p]}.")
    return out
