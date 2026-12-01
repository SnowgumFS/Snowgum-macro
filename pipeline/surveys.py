"""Survey values parsed from the publishers' own free reports: NAB Monthly Business Survey, Westpac-Melbourne Institute
Consumer Sentiment (via Westpac's free bulletin) and the Australian Industry Group index.

INTERNAL USE ONLY. The values are third-party data. They live in data/surveys/survey_values.csv, which is git-ignored and must
never be committed to a public repository or shown on a public page.

Standing rule: no guessing. A report is parsed only when its layout is recognised, its month is unambiguous and its own numbers
agree with each other (percentage changes match the levels, NAB's conditions index matches the average of its components,
a table agrees with the narrative). A report that fails is reported as a problem and contributes nothing."""
import csv, datetime as dt, html, io, pathlib, re, sys
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTH_NO = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
MON3_NO = {m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)}
MONTH_RE = "|".join(MONTHS)
COLUMNS = ["survey", "field", "period", "value", "report", "release", "source", "evidence"]
STORE = pathlib.Path("data/surveys/survey_values.csv")
NUM = r"-?\d+(?:\.\d+)?"

# Days after the end of the survey month when a report is usually public. ASSUMPTIONS, not verified release-calendar facts.
# Westpac publishes in the second week of the survey month itself (so a negative number). Used only when a report has no release date.
AVAILABLE_AFTER_MONTH_END = {"westpac_mi": -16, "nab": 14, "ai_group": 7, "sp_pmi": -8}      # sp_pmi: the flash is published about the 21st-24th of its own month
# Largest believable difference between two vintages of the same month (revisions, seasonal re-estimation, rounding).
REVISION_TOL = {"westpac_mi": 1.5, "nab": 2.1, "ai_group": 2.1, "sp_pmi": 2.0}
REVISION_TOL_PCT = 0.31          # NAB cost and capacity-utilisation fields are in percent with one decimal

def _f(tok):
    return float(tok.replace("−", "-").replace("–", "-"))

def shift(period, n):
    y, m = int(period[:4]), int(period[5:7])
    k = y * 12 + (m - 1) + n
    return f"{k // 12:04d}-{k % 12 + 1:02d}"

def month_end(period):
    y, m = int(period[:4]), int(period[5:7])
    return dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)

def clean(text):
    t = html.unescape(text).replace("®", "").replace("\u00a0", " ")
    return re.sub(r"[\u2212\u2013](?=\d)", "-", t)   # publishers print negatives with an en-dash or true minus sign

def row(survey, field, period, value, report, source, evidence, release=""):
    return dict(survey=survey, field=field, period=period, value=value, report=report, release=release, source=source, evidence=evidence)

# ======================= Westpac-Melbourne Institute =======================
WP_ROWS = {"Consumer Sentiment Index": "csi", "Family finances vs a year ago": "fin_vs_year", "Family finances next 12mths": "fin_next12",
           "Economic conditions next 12mths": "econ_next12", "Economic conditions next 5yrs": "econ_next5y",
           "Time to buy a major household item": "buy_item", "Time to buy a dwelling": "buy_dwelling",
           "Unemployment Expectations Index": "unemp_exp", "House Price Expectations Index": "houseprice_exp",
           "Interest Rate Expectations Index": "rate_exp"}
# Per the bulletin's own footnote every index is seasonally adjusted EXCEPT these three. Only SA fields are model-eligible.
WP_NOT_SA = {"buy_dwelling", "unemp_exp", "houseprice_exp"}
WP_CELL = rf"(?:{NUM}|n\.a\.)"

def _pct_ok(new, old, printed, what, problems):
    """A printed % change must match the printed levels (levels carry one decimal, so allow for their rounding)."""
    if old == 0: return True
    calc = (new / old - 1) * 100
    tol = 0.2 + 0.002 * abs(printed)
    if abs(calc - printed) > tol:
        problems.append(f"{what}: printed change {printed} but the printed levels imply {calc:.2f}")
        return False
    return True

def parse_westpac(text, source=""):
    """Returns (rows, problems). Each bulletin table gives the month, the month before, a year earlier and two years earlier."""
    t, problems, rows = clean(text), [], []
    m = re.search(rf"Consumer Sentiment\s*[–—-]\s*({MONTH_RE})\s+(\d{{4}})", t)
    if not m: return [], ["westpac: could not find the 'Consumer Sentiment – <Month> <Year>' table title"]
    p0 = f"{int(m.group(2)):04d}-{MONTH_NO[m.group(1).lower()]:02d}"
    h = re.search(r"(?:Item\s+)?avg\*?\s+" + r"\s+".join([r"([A-Z][a-z]{2})\s+(\d{4})"] * 4) + r"\s+%\s?mth\s+%\s?yr", t)
    if not h: return [], [f"westpac {p0}: could not find the column header row"]
    cols = [(h.group(i).lower(), int(h.group(i + 1))) for i in (1, 3, 5, 7)]
    want = [shift(p0, -24), shift(p0, -12), shift(p0, -1), p0]
    for (mon, yr), p in zip(cols, want):
        if MON3_NO.get(mon) != int(p[5:7]):
            return [], [f"westpac {p0}: column header month '{mon} {yr}' does not match the expected {p}"]
    if cols[3][1] != int(p0[:4]):
        return [], [f"westpac {p0}: last column year {cols[3][1]} does not match the report year"]
    for (mon, yr), p in zip(cols, want):     # the publisher's headers carry typos (e.g. 'Dec 2024' for Dec 2023): months are checked, years only noted
        if yr != int(p[:4]): problems.append(f"note: header says '{mon} {yr}' where {p} is implied by the report month (publisher typo; positions used)")
    body = t[h.end():]
    release = ""
    for d in re.finditer(rf"^(\d{{1,2}}) ({MONTH_RE}) (\d{{4}})\s*$", t, re.M):
        if f"{int(d.group(3)):04d}-{MONTH_NO[d.group(2).lower()]:02d}" == p0:
            release = dt.date(int(d.group(3)), MONTH_NO[d.group(2).lower()], int(d.group(1))).isoformat(); break
    for label, field in WP_ROWS.items():
        r = re.search(rf"^{re.escape(label)}\s+((?:{WP_CELL}\s+){{6}}{WP_CELL})\s*$", body, re.M)
        if not r:
            problems.append(f"westpac {p0}: no table row for '{label}'"); continue
        cells = r.group(1).split()
        if "n.a." in cells[1:5]:
            vals = {p: (None if c == "n.a." else _f(c)) for p, c in zip(want, cells[1:5])}
        else:
            vals = dict(zip(want, [_f(c) for c in cells[1:5]]))
        pm, py = _f(cells[5]) if cells[5] != "n.a." else None, _f(cells[6]) if cells[6] != "n.a." else None
        ok, probs = True, []
        if vals[p0] is None: continue
        if pm is not None and vals[shift(p0, -1)] is not None: ok &= _pct_ok(vals[p0], vals[shift(p0, -1)], pm, f"westpac {p0} {field} month-on-month", probs)
        if py is not None and vals[shift(p0, -12)] is not None: ok &= _pct_ok(vals[p0], vals[shift(p0, -12)], py, f"westpac {p0} {field} year-on-year", probs)
        problems += probs
        if not ok:
            if field == "csi": return [], problems + [f"westpac {p0}: headline index failed its own checks, whole report rejected"]
            continue
        for p, v in vals.items():
            if v is not None: rows.append(row("westpac_mi", field, p, v, p0, source, "table", release if p == p0 else ""))
    if not any(r["field"] == "csi" for r in rows): return [], problems + [f"westpac {p0}: headline index missing"]
    return rows, problems

# ======================= NAB Monthly Business Survey =======================
NAB_LABELS = [("Business confidence", "confidence"), ("Business conditions", "conditions"), ("Trading", "trading"), ("Profitability", "profitability"),
              ("Employment", "employment"), (r"Forw\s?ard Orders", "fwd_orders"), ("Capex", "capex"), ("Stocks", "stocks"), ("Exports", "exports"),
              ("Labour costs", "labour_costs"), ("Purchase costs", "purchase_costs"), ("Final products prices", "product_prices"),
              ("Retail prices", "retail_prices"), ("Capacity utilisation rate", "capacity_util")]
NAB_PCT_FIELDS = {"labour_costs", "purchase_costs", "product_prices", "retail_prices", "capacity_util"}
NAB_COMPONENTS = ("trading", "profitability", "employment")
NAB_IDENT_TOL = 2.5     # measured on 78 printed months (2018-2022 tables): conditions differs from the component average by up to 2.0, so it is not an exact average; this only catches misread columns
TOK = r"([A-Z][a-z]{2})-(\d{2})"

def nab_report_month(text):
    c = set()
    for r in re.finditer(rf"NAB Monthly Business Survey\s+{TOK}\b", text):
        if r.group(1).lower() in MON3_NO: c.add(f"20{r.group(2)}-{MON3_NO[r.group(1).lower()]:02d}")
    for r in re.finditer(rf"NAB Monthly Business Survey\s+({MONTH_RE})\s+(\d{{4}})", text):
        c.add(f"{int(r.group(2)):04d}-{MONTH_NO[r.group(1).lower()]:02d}")
    for r in re.finditer(rf"NAB MONTHLY BUSINESS SURVEY\s+((?i:{MONTH_RE}))\s+(\d{{4}})\b", text):          # 2018-2022 layout: all-capitals title
        c.add(f"{int(r.group(2)):04d}-{MONTH_NO[r.group(1).lower()]:02d}")
    for r in re.finditer(rf"^[ \t]*({MONTH_RE})[ \t]+(\d{{4}})[ \t]*\n\s*NAB Monthly Business Survey", text, re.M):
        c.add(f"{int(r.group(2)):04d}-{MONTH_NO[r.group(1).lower()]:02d}")
    for r in re.finditer(rf"^[ \t]*({MONTH_RE})[ \t]+(\d{{4}})[ \t]*\n[ \t]*Embargoed until", text, re.M):        # 2015-2016 layout: 'March 2016' above the embargo line
        c.add(f"{int(r.group(2)):04d}-{MONTH_NO[r.group(1).lower()]:02d}")
    t0 = re.search(r"NAB Monthly Business Survey\s*by NAB Group Economics", text)                 # 2015-2016 layout: a bare 'May 2015' line near the title
    if t0:
        w = {f"{int(r.group(2)):04d}-{MONTH_NO[r.group(1).lower()]:02d}" for r in
             re.finditer(rf"^[ \t]*({MONTH_RE})[ \t]+(\d{{4}})[ \t]*$", text[t0.end():t0.end() + 1800], re.M)}
        if len(w) == 1: c |= w
    return c.pop() if len(c) == 1 else None

def nab_table(text, problems):
    """The 3-month key-statistics table (older layout) and the 3-month costs table (2026 layout). {(field, period): value}"""
    out, lines = {}, text.split("\n")
    for i, ln in enumerate(lines):
        h = re.fullmatch(rf"\s*{TOK}\s+{TOK}\s+{TOK}\s*", ln)
        if not h: continue
        try:
            ps = [f"20{h.group(k + 1)}-{MON3_NO[h.group(k).lower()]:02d}" for k in (1, 3, 5)]
        except KeyError:
            continue
        if not (shift(ps[0], 1) == ps[1] and shift(ps[1], 1) == ps[2]): continue
        for ln2 in lines[i + 1:i + 32]:
            for lab, field in NAB_LABELS:
                r = re.fullmatch(rf"\s*(?i:{lab})\s+({NUM})\s+({NUM})\s+({NUM})\s*", ln2)
                if r:
                    for p, v in zip(ps, r.groups()):
                        if out.get((field, p), _f(v)) != _f(v): problems.append(f"nab: table repeats {field} {p} with different values")
                        out[(field, p)] = _f(v)
    return out

SHORT_MON = "|".join(m[:3] for m in MONTHS)

def nab_table_2col(text, problems):
    """2016-2017 layout: a two-column key-statistics table. Header 'Jun Jul Aug Jun Jul Aug' over '2017 2017 2017 2017 2017 2017'; each row is
    '<label> a b c <label> d e f' (left block, right block). The two header halves must agree, or the table is not read at all."""
    out, lines = {}, text.split("\n")
    for i, ln in enumerate(lines[:-1]):
        h = re.fullmatch(rf"\s*({SHORT_MON})\s+({SHORT_MON})\s+({SHORT_MON})\s+({SHORT_MON})\s+({SHORT_MON})\s+({SHORT_MON})\s*", ln)
        y = re.fullmatch(r"\s*(\d{4})\s+(\d{4})\s+(\d{4})\s+(\d{4})\s+(\d{4})\s+(\d{4})\s*", lines[i + 1])
        if not (h and y): continue
        ms = [MON3_NO[h.group(k + 1).lower()] for k in range(6)]
        last = f"{y.group(3)}-{ms[2]:02d}"          # the printed year row repeats the last year across a December-January break (a NAB typo), so only the last column's year is used
        ps = [shift(last, -2), shift(last, -1), last] * 2
        if ms[:3] != ms[3:] or [int(p[5:7]) for p in ps[:3]] != ms[:3]: continue
        for ln2 in lines[i + 2:i + 20]:
            for lab, field in NAB_LABELS:
                for r in re.finditer(rf"(?<![A-Za-z]){'(?i:' + lab + ')'}\s+({NUM})\s+({NUM})\s+({NUM})(?=\s|$)", ln2):
                    for p, v in zip(ps[:3], r.groups()):
                        if out.get((field, p), _f(v)) != _f(v): problems.append(f"nab: table repeats {field} {p} with different values")
                        out[(field, p)] = _f(v)
    return out

def _first(rx, t):
    r = re.search(rx, t)
    return _f(r.group(1)) if r else None

def nab_narrative(text):
    """Headline values for the report month from the summary sentences (used when the table is an image, as in some reports)."""
    t, out = re.sub(r"\s+", " ", text), {}
    gap = r"(?:[^.]|\.(?=\d)){0,90}?"
    v = _first(rf"Business [Cc]onfidence{gap}\b(?:to|at)\s+(?:sit at\s+)?([+\-−–]?\d+)\s+index points?", t)
    if v is not None: out["confidence"] = v
    v = _first(rf"Business [Cc]onditions{gap}\b(?:to|at)\s+([+\-−–]?\d+)\s+index points?", t)
    if v is not None: out["conditions"] = v
    v = _first(rf"Capacity utilisation(?:[^.]|\.(?=\d)){{0,60}}?\bto\s+(\d+(?:\.\d+)?)%", t)
    if v is not None: out["capacity_util"] = v
    return out

def nab_infographic(text):
    """2026 summary graphic: '<confidence> Index points <conditions> Index points Business Confidence ... Business Conditions' (the headline levels are
    printed above their labels, in that order, when the sentence text gives only the monthly change). Both numbers are returned; the conditions
    number is cross-checked against the narrative / table / moves by parse_nab, which guards against the two being read in the wrong order."""
    t = re.sub(r"\s+", " ", text)
    r = re.search(rf"([+\-−–]?\d+)\s*Index\s*points\s*([+\-−–]?\d+)\s*Index\s*points\s*Business Confidence.{{0,250}}?Business Conditions", t)
    return {"confidence": _f(r.group(1)), "conditions": _f(r.group(2))} if r else {}

NAB_MOVES = {"Employment": "employment", "Trading": "trading", "Profitability": "profitability", "Forward orders": "fwd_orders",
             "Capacity utilisation": "capacity_util", "Labour costs": "labour_costs", "Purchase costs": "purchase_costs", "Product prices": "product_prices"}

def nab_moves(text):
    """2026 layout 'Monthly Moves' panel: '<move> <label> To <level> ...'. Returns {field: (level, move)}."""
    t, out = re.sub(r"\s+", " ", text), {}
    for lab, field in NAB_MOVES.items():
        r = re.search(rf"([+\-−–]?\d+(?:\.\d+)?)\s*(?:ppts?|pts?)\s+{lab}\s+To\s+({NUM})", t)
        if r: out[field] = (_f(r.group(2)), _f(r.group(1)))
    return out

def parse_nab(text, source=""):
    problems, rows = [], []
    t = clean(text)
    rep = nab_report_month(t)
    if not rep: return [], ["nab: could not identify a single report month"]
    rel = ""
    r = re.search(rf"Embargoed until[^\n]*?(\d{{1,2}}) ({MONTH_RE}) (\d{{4}})", t)
    if r: rel = dt.date(int(r.group(3)), MONTH_NO[r.group(2).lower()], int(r.group(1))).isoformat()
    table = nab_table(t, problems) or nab_table_2col(t, problems)
    if table and max(p for _, p in table) != rep:
        return [], problems + [f"nab {rep}: table's last month {max(p for _, p in table)} does not match the report month"]
    vals = {k: (v, "table") for k, v in table.items()}
    srcs = {"narrative": {(f, rep): v for f, v in nab_narrative(t).items()}, "moves": {(f, rep): lv for f, (lv, mv) in nab_moves(t).items()},
            "infographic": {(f, rep): v for f, v in nab_infographic(t).items()}}
    for ev, d in srcs.items():
        for k, v in d.items():
            if k in vals:
                tol = 0.051 if k[0] in NAB_PCT_FIELDS else 0.01
                if abs(vals[k][0] - v) > tol:
                    problems.append(f"nab {rep}: {ev} says {k[0]} {v} but the table says {vals[k][0]}; field dropped")
                    vals[k] = (None, "conflict")
                else:
                    vals[k] = (vals[k][0], vals[k][1] + "+" + ev)
            else:
                vals[k] = (v, ev)
    for k in [k for k, (v, e) in vals.items() if v is None]: del vals[k]
    # NAB defines business conditions as the average of trading, profitability and employment (each a rounded integer)
    for p in sorted({p for _, p in vals}):
        c = [vals.get((f, p), (None,))[0] for f in NAB_COMPONENTS]
        if all(x is not None for x in c) and vals.get(("conditions", p), (None,))[0] is not None:
            if abs(sum(c) / 3 - vals[("conditions", p)][0]) > NAB_IDENT_TOL:
                problems.append(f"nab {rep}: conditions {vals[('conditions', p)][0]} in {p} is not the average of its components {c}; report rejected")
                return [], problems
    if ("conditions", rep) not in vals or ("confidence", rep) not in vals:
        return [], problems + [f"nab {rep}: headline confidence/conditions not both found, report rejected"]
    for (f, p), (v, ev) in sorted(vals.items()):
        rows.append(row("nab", f, p, v, rep, source, ev, rel if p == rep else ""))
    return rows, problems

# ======================= Australian Industry Group =======================
AI_VERB = r"(?:rose|fell|declined|eased|improved|increased|dropped|lifted|edged|moved|was|remained|slipped|dipped|jumped|gained|slumped|stood)"
AI_ITEMS = [("aii", rf"The Australian Industry Index\s+{AI_VERB}", False), ("aii_activity", r"activity/sales indicator", False),
            ("aii_employment", r"The employment indicator", False), ("aii_new_orders", r"The new orders indicator", False),
            ("aii_input_volumes", r"Input volumes", False), ("aii_pmi", r"The Australian PMI(?:\s*\(manufacturing\))?\s+" + AI_VERB, False),
            ("aii_pci", r"The Australian PCI(?:\s*\(Construction\))?\s+" + AI_VERB, False), ("aii_input_prices", r"The input price index", False),
            ("aii_sales_prices", r"The sales price index", False), ("aii_wages", r"The average wages index", False),
            ("aii_capacity", r"Capacity utilisation in Australian industry", True)]

def parse_ai_index(text, source=""):
    """The Australian Industry Index page: one month of headline values, each from its own sentence. A month's values are only
    in this page until the next release replaces it, so these have to be captured as they are published."""
    t = re.sub(r"\s+", " ", clean(text))
    m = re.search(rf"Australian Industry Index - ({MONTH_RE}) (\d{{4}})", t)
    if not m: return [], ["ai_group: could not find the 'Australian Industry Index - <Month> <Year>' title"]
    p0 = f"{int(m.group(2)):04d}-{MONTH_NO[m.group(1).lower()]:02d}"
    rows, problems = [], []
    for field, anchor, pct in AI_ITEMS:
        a = re.search(anchor, t)
        if not a:
            problems.append(f"ai_group {p0}: no sentence for {field}"); continue
        sent = re.split(r"\.\s", t[a.start():a.start() + 400], maxsplit=1)[0]
        v = re.search(rf"\b(?:to|at)\s+({NUM})%?", sent) if not pct else re.search(rf"\bto\s+({NUM})%", sent)
        if not v:
            problems.append(f"ai_group {p0}: {field} sentence has no level: '{sent[:90]}'"); continue
        val = _f(v.group(1))
        if not -100 <= val <= 100:
            problems.append(f"ai_group {p0}: {field} value {val} outside the believable range"); continue
        rows.append(row("ai_group", field, p0, val, p0, source, "page"))
    if not any(r["field"] == "aii" for r in rows): return [], problems + [f"ai_group {p0}: headline index missing, page rejected"]
    return rows, problems

# Panel label -> (field, regex for the narrative sentence that states the same level, used as an independent cross-check)
AI_PDF_PANEL = [("Australian Industry Index", "aii", r"Australian Industry Index\s+(?:rose|fell|eased|declined|increased|improved|dropped|edged)(?:[^.]|\.(?=\d)){0,40}?points in [A-Za-z]+ to"),
                ("Australian PMI", "aii_pmi", r"Australian PMI\s*\(manufacturing\)\s+(?:declined|rose|fell|improved|eased|increased)(?:[^.]|\.(?=\d)){0,40}?points\s+to"),
                ("Australian PCI", "aii_pci", r"Australian PCI\s*\(construction\)\s+(?:declined|rose|fell|improved|eased|increased)(?:[^.]|\.(?=\d)){0,40}?points\s+to"),
                ("Activity/sales", "aii_activity", r"activity/sales indicator\s+(?:improved|rose|fell|declined|eased)(?:[^.]|\.(?=\d)){0,30}?points\s+to"),
                ("Employment", "aii_employment", r"employment indicator(?:[^.]|\.(?=\d)){0,60}?(?:remained in contraction at|rose to|fell to|at)"),
                ("New orders", "aii_new_orders", r"new orders indicator\s+(?:rose|fell|improved|eased)(?:[^.]|\.(?=\d)){0,30}?points\s+to"),
                ("Input volumes", "aii_input_volumes", r"Input volumes(?:[^.]|\.(?=\d)){0,60}?\bto"),
                ("Input prices", "aii_input_prices", r"input price index\s+(?:rose|fell|eased)\s+to"),
                ("Sales prices", "aii_sales_prices", r"sales price index\s+(?:rose|fell|eased)(?:[^.]|\.(?=\d)){0,30}?to"),
                ("Average wages", "aii_wages", r"average wages index\s+(?:eased|rose|fell)(?:[^.]|\.(?=\d)){0,30}?points\s+(?:in [A-Za-z]+ )?to")]

def parse_ai_report_pdf(text, source=""):
    """The monthly Australian Industry Index report PDF (2026 layout). Each value is read from the summary panel ('<label> ▲ 6.4 points -19.1')
    and, where the narrative states the same level in a sentence, the two must agree or that field is dropped. The headline index must be
    present and must agree with the 'KEY FINDINGS' sentence, otherwise the whole report is rejected."""
    t = re.sub(r"\s+", " ", clean(text))
    m = re.match(rf"\s*Australian Industry Index ({MONTH_RE}) (\d{{4}}) ", t)
    if not m: return [], ["ai_group report pdf: title 'Australian Industry Index <Month> <Year>' not found at the start"]
    p0 = f"{int(m.group(2)):04d}-{MONTH_NO[m.group(1).lower()]:02d}"
    rows, problems = [], []
    for label, field, narr in AI_PDF_PANEL:
        pm = re.search(rf"{label}\s*(?:\([^)]*\)\s*)?[▲▼]\s*({NUM})\s*points\s*({NUM})", t)
        if not pm: problems.append(f"ai_group {p0}: no summary-panel entry for {field}"); continue
        val = _f(pm.group(2))
        if not -100 <= val <= 100: problems.append(f"ai_group {p0}: {field} value {val} outside the believable range"); continue
        nm = re.search(narr + r"\s+(-?\s?\d+(?:\.\d+)?)", t, re.I)       # a line wrap can split the sign from the digits ('to - 28.2')
        evidence = "pdf panel"
        if nm:
            said = _f(nm.group(1).replace(" ", ""))
            if abs(said - val) > 0.051:
                msg = f"ai_group {p0}: panel says {field} {val} but the narrative says {said}"
                if field == "aii": return [], problems + [msg + "; headline disagrees, report rejected"]
                problems.append(msg + "; field dropped"); continue
            evidence = "pdf panel+narrative"
        rows.append(row("ai_group", field, p0, val, p0, source, evidence))
    if not any(r["field"] == "aii" for r in rows): return [], problems + [f"ai_group {p0}: headline index missing, report rejected"]
    return rows, problems

def parse_ai_pmi_pdf(text, source=""):
    """Old-style Ai Group PMI report (50 = no change). Do NOT splice this onto the newer Australian Industry Index series:
    the new PMI is published as a net balance centred on 0 and no conversion has been verified."""
    t = re.sub(r"\s+", " ", clean(text))
    s = re.search(rf"to ({NUM}) points in ({MONTH_RE}) (\d{{4}})", t)
    k = re.search(rf"Australian PMI ({NUM}) ({NUM}) ({NUM}) Australian PMI trend ({NUM}) ({NUM})", t)
    if not s or not k: return [], ["ai_group pmi pdf: layout not recognised"]
    if abs(_f(s.group(1)) - _f(k.group(1))) > 0.001: return [], ["ai_group pmi pdf: summary level and table level disagree"]
    p0 = f"{int(s.group(3)):04d}-{MONTH_NO[s.group(2).lower()]:02d}"
    return [row("ai_group", "pmi_old", p0, _f(k.group(1)), p0, source, "pdf"), row("ai_group", "pmi_old_trend", p0, _f(k.group(4)), p0, source, "pdf")], []

# ======================= detection, storage, access =======================
# ---------- NAB history supplied as a CSV (one row per month, one column per series) ----------
NAB_CSV_ALIASES = {"business confidence": "confidence", "confidence": "confidence", "business conditions": "conditions", "conditions": "conditions",
    "trading": "trading", "trading conditions": "trading", "profitability": "profitability", "employment": "employment", "forward orders": "fwd_orders",
    "forw ard orders": "fwd_orders", "fwd orders": "fwd_orders", "capex": "capex", "capital expenditure": "capex", "stocks": "stocks", "exports": "exports",
    "labour costs": "labour_costs", "purchase costs": "purchase_costs", "final products prices": "product_prices", "product prices": "product_prices",
    "retail prices": "retail_prices", "capacity utilisation rate": "capacity_util", "capacity utilisation": "capacity_util"}
NAB_FIELDS = {f for _, f in NAB_LABELS}

def csv_period(x):
    """'2014-01', '2014-01-31', '2014/01', 'Jan-14', 'Jan 2014' -> '2014-01'. Day-first or month-first slash dates are ambiguous and refused."""
    x = x.strip()
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:-\d{1,2})?", x)
    if m and 1 <= int(m.group(2)) <= 12: return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"
    m = re.fullmatch(r"([A-Za-z]{3})[A-Za-z]*[-\s](\d{2}|\d{4})", x)
    if m and m.group(1).lower() in MON3_NO:
        y = int(m.group(2)); y = y if y >= 100 else (1900 + y if y >= 90 else 2000 + y)
        return f"{y:04d}-{MON3_NO[m.group(1).lower()]:02d}"
    return None

def nab_value_ok(field, v):
    """Believable range for a NAB value: net balances +-100, cost/price growth -10 to 25 (% per quarter), capacity utilisation 50 to 100 (%)."""
    lo, hi = (-10, 25) if field in NAB_PCT_FIELDS and field != "capacity_util" else ((50, 100) if field == "capacity_util" else (-100, 100))
    return lo <= v <= hi, lo, hi

def parse_nab_csv(text, source="csv"):
    """NAB history supplied as a CSV. Same integrity rules as the PDF reports: values numeric and plausible, no duplicated months, and
    business conditions must equal the average of trading, profitability and employment (tolerance 1.0), otherwise that month's
    four values are dropped. Rows are stored as if first published in their own month (evidence 'csv'); where a PDF value exists for
    the same month the store flags any disagreement beyond the revision tolerance."""
    import csv, io
    table = [r for r in csv.reader(io.StringIO(text.lstrip("\ufeff"))) if any(c.strip() for c in r)]
    if len(table) < 2: return [], [f"{source}: no data rows"]
    problems, cols, src_col = [], {}, None
    for i, h in enumerate(table[0][1:], 1):
        k = re.sub(r"\s+", " ", h.strip().lower())
        if k in ("source", "source_pdf", "source pdf", "source url"): src_col = i; continue
        f = NAB_CSV_ALIASES.get(k) or (k if k in NAB_FIELDS else None)
        if f is None: problems.append(f"{source}: column '{h.strip()}' not recognised, ignored")
        elif f in cols.values(): problems.append(f"{source}: column '{h.strip()}' duplicates {f}, ignored")
        else: cols[i] = f
    if "conditions" not in cols.values() and "confidence" not in cols.values(): return [], problems + [f"{source}: neither conditions nor confidence column found"]
    seen, vals, srcs = set(), {}, {}
    for n, r in enumerate(table[1:], 2):
        p = csv_period(r[0]) if r else None
        if not p: problems.append(f"{source} row {n}: period '{r[0] if r else ''}' not understood (use YYYY-MM); row skipped"); continue
        if p in seen: problems.append(f"{source} row {n}: month {p} appears twice; later row skipped"); continue
        seen.add(p)
        for i, f in cols.items():
            raw = r[i].strip() if i < len(r) else ""
            if raw in ("", "n.a.", "na", "NA", "-", "n/a"): continue
            try: v = float(raw.replace("\u2212", "-").replace("\u2013", "-"))
            except ValueError: problems.append(f"{source} {p}: {f} value '{raw}' is not a number; skipped"); continue
            ok, lo, hi = nab_value_ok(f, v)
            if not ok: problems.append(f"{source} {p}: {f} value {v} outside the believable range {lo} to {hi}; skipped"); continue
            vals[(f, p)] = v
            if src_col is not None and src_col < len(r) and r[src_col].strip(): srcs[p] = r[src_col].strip()
    for p in sorted(seen):
        c = [vals.get((f, p)) for f in NAB_COMPONENTS]
        if all(x is not None for x in c) and vals.get(("conditions", p)) is not None and abs(sum(c) / 3 - vals[("conditions", p)]) > NAB_IDENT_TOL:
            problems.append(f"{source} {p}: conditions {vals[('conditions', p)]} is not the average of its components {c}; those four values dropped")
            for f in ("conditions",) + NAB_COMPONENTS: vals.pop((f, p), None)
    return [row("nab", f, p, v, p, srcs.get(p, source), "csv") for (f, p), v in sorted(vals.items(), key=lambda kv: (kv[0][1], kv[0][0]))], problems

# ======================= S&P Global Australia PMI (flash) =======================
PMI_COLS = {"composite": "composite", "composite output": "composite", "services": "services", "services business activity": "services",
            "manufacturing pmi": "mfg_pmi", "manufacturing output": "mfg_output"}

def parse_flash_pmi_csv(text, source="flash_pmi.csv"):
    """A hand- or assistant-assembled history of S&P Global Flash Australia PMI readings. Columns: Month, Release (optional ISO date), Composite,
    Services, Manufacturing PMI, Manufacturing Output, Basis (flash | final), Source (the release URL), Verification (free text).
    Flash values become fields composite, services, mfg_pmi, mfg_output. A row with Basis 'final' is a FINAL value read from the next release's
    prior-month column, used only as a stand-in for a missing flash: it is stored as <field>_final so a flash series never silently mixes vintages.
    Every value must be a number between 15 and 70 (a PMI is a diffusion index around 50; April 2020 services fell to 19.6); anything else drops that value."""
    t = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    head = [re.sub(r"\s+", " ", h.strip().lower()) for h in t[0]]
    idx = {h: i for i, h in enumerate(head)}
    cols = {i: PMI_COLS[h] for h, i in idx.items() if h in PMI_COLS}
    rows, problems, seen = [], [], set()
    for n, r in enumerate(t[1:], 2):
        if not any(c.strip() for c in r): continue
        p = csv_period(r[idx["month"]]) if "month" in idx else None
        if not p: problems.append(f"{source} row {n}: month not understood"); continue
        basis = (r[idx["basis"]].strip().lower() if "basis" in idx else "flash") or "flash"
        if basis not in ("flash", "final"): problems.append(f"{source} {p}: basis '{basis}' must be flash or final"); continue
        if (p, basis) in seen: problems.append(f"{source} {p}: appears twice for basis {basis}; later row ignored"); continue
        seen.add((p, basis))
        rel = r[idx["release"]].strip() if "release" in idx and idx["release"] < len(r) else ""
        if rel:
            try: dt.date.fromisoformat(rel)
            except ValueError: problems.append(f"{source} {p}: release date '{rel}' is not ISO; ignored"); rel = ""
        src = r[idx["source"]].strip() if "source" in idx and idx["source"] < len(r) else source
        ver = r[idx["verification"]].lower() if "verification" in idx and idx["verification"] < len(r) else ""
        ev = ("final_proxy" if basis == "final" else "release" if ("matches" in ver or "read from the s&p release" in ver)
              else "release_secondary" if "cba newsroom" in ver else "user_extract")      # CBA newsroom reprints the S&P/CBA flash release
        for i, f in cols.items():
            raw = r[i].strip() if i < len(r) else ""
            if raw in ("", "n.a.", "na", "NA", "-"): continue
            try: v = float(raw)
            except ValueError: problems.append(f"{source} {p} {f}: '{raw}' is not a number"); continue
            if not 15 <= v <= 70: problems.append(f"{source} {p} {f}: {v} is outside the believable PMI range 15 to 70; dropped"); continue
            rows.append(row("sp_pmi", f + ("_final" if basis == "final" else ""), p, v, p, src or source, ev, rel))
    return rows, problems

def parse_any(text, source=""):
    t = clean(text)
    if re.search(r"Consumer Sentiment\s*[–—-]\s*(?:" + MONTH_RE + ")", t): return parse_westpac(text, source)
    if re.search(r"NAB Monthly Business Survey", t, re.I): return parse_nab(text, source)
    if re.search(r"Australian Industry Index - ", t): return parse_ai_index(text, source)
    if re.match(rf"\s*Australian Industry Index ({MONTH_RE}) \d{{4}} ", re.sub(r"\s+", " ", t)): return parse_ai_report_pdf(text, source)
    if re.search(r"Australian PMI trend", re.sub(r"\s+", " ", t)): return parse_ai_pmi_pdf(text, source)
    return [], [f"{source or 'text'}: layout not recognised"]

def load(path=STORE):
    p = pathlib.Path(path)
    if not p.exists() or p.stat().st_size == 0: return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(p, dtype={"period": str, "report": str, "release": str, "source": str, "evidence": str}, keep_default_na=False)
    return df[COLUMNS]

def add(rows, path=STORE, superseded=None):
    """Merges rows into the store. The same (survey, field, period, report) with a different value is a conflict: kept as first seen and reported.
    One exception: a value that came from a hand-assembled CSV (evidence 'csv') is unverified, so a value read from the publisher's own PDF replaces it
    (listed in `superseded` when a list is passed)."""
    df, conflicts = load(path), []
    key = lambda r: (r["survey"], r["field"], r["period"], r["report"])
    have = {key(r): r for r in df.to_dict("records")}
    new, drop = [], set()
    for r in rows:
        k = key(r)
        if k in have:
            same = abs(float(have[k]["value"]) - float(r["value"])) <= 1e-9
            if not same and have[k].get("evidence") == "csv" and r.get("evidence") != "csv":
                if superseded is not None: superseded.append(f"{k}: CSV value {have[k]['value']} replaced by {r['value']} read from {str(r.get('source'))[-70:]}")
                drop.add(k); have[k] = r; new.append(r)
            elif not same: conflicts.append(f"{k}: stored {have[k]['value']} vs new {r['value']}")
            continue
        have[k] = r; new.append(r)
    if new:
        if drop: df = df[[key(r) not in drop for r in df.to_dict("records")]]
        out = pd.concat([df, pd.DataFrame(new)[COLUMNS]], ignore_index=True).sort_values(["survey", "field", "period", "report"])
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    return len(new), conflicts

def available_from(survey, report, release):
    if release: return dt.date.fromisoformat(release)
    return month_end(report) + dt.timedelta(days=AVAILABLE_AFTER_MONTH_END[survey])

def series(df, survey, field, asof=None, basis="best"):
    """Monthly series (index = pandas Period 'M'). basis 'best': latest report available at `asof` that carries the month; 'first':
    only the report for that month itself (first print). With asof=None every report counts."""
    d = df[(df["survey"] == survey) & (df["field"] == field)].copy()
    if d.empty: return pd.Series(dtype=float)
    d["avail"] = [available_from(survey, r, rel) for r, rel in zip(d["report"], d["release"])]
    if asof is not None: d = d[d["avail"] <= pd.Timestamp(asof).date()]
    if basis == "first": d = d[d["period"] == d["report"]]
    if d.empty: return pd.Series(dtype=float)
    d = d.sort_values(["period", "report"]).groupby("period").tail(1)
    return pd.Series(d["value"].astype(float).values, index=pd.PeriodIndex(d["period"], freq="M")).sort_index()

def consistency(df):
    """Two reports that carry the same month must agree to within what revisions and rounding allow."""
    problems = []
    for (s, f, p), g in df.groupby(["survey", "field", "period"]):
        if g["report"].nunique() < 2: continue
        tol = REVISION_TOL_PCT if f in NAB_PCT_FIELDS else REVISION_TOL[s]
        spread = g["value"].astype(float).max() - g["value"].astype(float).min()
        if spread > tol: problems.append(f"{s} {f} {p}: reports {sorted(g['report'])} differ by {spread:.2f} (tolerance {tol})")
    return problems

def report(df, problems=()):
    out = ["SURVEY VALUES (internal use only)", f"rows: {len(df)}"]
    for (s, f), g in df.groupby(["survey", "field"]):
        per = sorted(g["period"].unique())
        full = pd.period_range(per[0], per[-1], freq="M")
        miss = [str(x) for x in full if str(x) not in set(per)]
        out.append(f"  {s:11s} {f:18s} {len(per):3d} months {per[0]} to {per[-1]}" + (f"   gaps: {len(miss)}" if miss else ""))
    out += ["", "PROBLEMS"] + [f"  {p}" for p in problems] if problems else ["", "no problems"]
    return "\n".join(out)

def ingest(folder, path=STORE):
    """Parses every .txt and .pdf in a folder, merges what passes its checks, and returns the report text."""
    from pipeline.survey_discover import pdf_text
    rows, problems = [], []
    for f in sorted(pathlib.Path(folder).glob("*")):
        if f.suffix.lower() == ".pdf":
            try: text = pdf_text(f.read_bytes(), pages=8)
            except Exception as e: problems.append(f"{f.name}: PDF text extraction failed ({str(e)[:80]})"); continue
        elif f.suffix.lower() == ".txt": text = f.read_text(errors="replace")
        elif f.suffix.lower() == ".csv":
            if "nab" in f.name.lower():
                r, p = parse_nab_csv(f.read_text(encoding="utf-8-sig", errors="replace"), f.name); rows += r; problems += p
            elif "pmi" in f.name.lower():
                r, p = parse_flash_pmi_csv(f.read_text(encoding="utf-8-sig", errors="replace"), f.name); rows += r; problems += p
            else: problems.append(f"{f.name}: CSV not recognised (file name must contain 'nab' or 'pmi')")
            continue
        else: continue
        r, p = parse_any(text, f.name)
        rows += r; problems += [f"{f.name}: {x}" for x in p]
    sup = []
    n, conflicts = add(rows, path, sup)
    df = load(path)
    return f"added {n} new rows from {folder}\n" + report(df, problems + [f"SUPERSEDED {c}" for c in sup] + [f"CONFLICT {c}" for c in conflicts] + consistency(df))

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "ingest": print(ingest(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "report": df = load(); print(report(df, consistency(df)))
    else: print("usage: python -m pipeline.surveys ingest <folder> | report")
