"""Reads release dates from the ABS calendar, compares them with config/release_calendar.yaml and, since 22 December 2026, brings that file up to date by
itself (update), so nobody has to type a date in. Also finds the link to the Reserve Bank's latest decision (rba_statement)."""
import html, pathlib, re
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

WINDOW = {"labour_force": (5, 60), "cpi": (5, 60), "gdp": (40, 100)}       # days after the period ends in which a release date is believable

def update(path, today, got=None):
    """Adds the dates the ABS has listed and we do not have, and corrects any it has moved, in the text of the calendar file (comments are kept). Only future
    releases are touched, only on weekdays and only inside a believable window. Returns plain sentences for the log. No answer from the ABS: no change."""
    import yaml
    f = pathlib.Path(path); text = f.read_text(); cal = yaml.safe_load(text); today = pd.Timestamp(today).date(); done = []
    got = fetch(today) if got is None else got
    for kind, d in sorted(got.items()):
        lo, hi = WINDOW[kind]; fr = "Q" if kind == "gdp" else "M"; ours = {str(k): pd.Timestamp(v).date() for k, v in (cal.get(kind) or {}).items()}
        for q, day in sorted(d.items()):
            age = (pd.Timestamp(day) - pd.Period(q, fr).end_time.normalize()).days
            if day <= today or day.weekday() > 4 or not lo <= age <= hi or ours.get(q) == day: continue
            if q in ours:
                if ours[q] <= today: continue                       # already released on our dates: leave the record alone
                text, n = re.subn(rf'(?ms)^({kind}:\n(?:  .*\n)*?  "{q}": )\S+', rf"\g<1>{day}", text, count=1); word = f"moved from {ours[q]} to {day}"
            else:
                text, n = re.subn(rf"(?m)^({kind}:\n(?:  .*\n)*)", rf'\g<1>  "{q}": {day}\n', text, count=1); word = f"added as {day}"
            if n: done.append(f"{kind} {q} {word}")
    if done:
        text = re.sub(r"(?m)^checked: .*$", f"checked: {today}", text); new = yaml.safe_load(text)       # must still be a valid file with nothing lost
        assert all(str(k) in {str(x) for x in new[a]} for a in WINDOW for k in (cal.get(a) or {})) and new["rba_decisions"] == cal["rba_decisions"]
        f.write_text(text)
    return done

def rba_statement(date, read=None):
    """The address of the Reserve Bank's own statement for a decision date. Candidates come from its list of media releases, by title; each is opened, newest
    first, and only one whose own page carries the decision date is accepted. None if there is no such page."""
    d = pd.Timestamp(date); says = re.compile(rf"\b0?{d.day}\s+{d:%B}\s+{d.year}\b")
    if read is None:
        from .http import get
        read = lambda u: get(u, retries=2, timeout=60).text
    links = re.findall(r'href="(?:https://www\.rba\.gov\.au)?(/media-releases/\d{4}/mr-\d\d-\d\d\.html)"[^>]*>(.*?)</a>', read(f"https://www.rba.gov.au/media-releases/{d.year}/"), flags=re.S); seen = []
    for u, title in links:
        if u not in seen and "Monetary Policy Decision" in re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(title))): seen.append(u)
    for u in sorted(seen, reverse=True)[:12]:
        if says.search(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(read("https://www.rba.gov.au" + u))))): return "https://www.rba.gov.au" + u
    return None
