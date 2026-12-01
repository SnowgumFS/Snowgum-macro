"""Turns a hand-assembled NAB history CSV into (1) a clean file the importer accepts and (2) a quarantine file listing everything held back,
with the reason. Nothing is corrected or guessed: a value either passes every check or is quarantined for a person to look at.

Checks, in order, for each month and field:
  * the month must be understood (YYYY-MM);
  * months from `verified_from` on are not taken from the CSV at all, because those come from the PDF parser, which reads the reports itself;
  * the source must be NAB's monthly survey, not the separate ASX300 survey;
  * the source file cannot be impossible: dated more than a month BEFORE the data month, or more than 6 months after it (a long-history chart or
    quarterly table, not that month's report). A source that is merely the neighbouring month's report is NOT held back: in this file many
    values are right but cite the previous report, so provenance is noted as unreliable and the value checks below carry the weight;
  * a month identical to the previous month in confidence, conditions and trading is held back as a probable duplicate;
  * the value must be a number in a believable range;
  * business conditions must be within NAB_IDENT_TOL of the average of trading, profitability and employment (tolerance S.NAB_IDENT_TOL, measured at 2.0 on 114 printed months), otherwise those four are held back;
  * no single-month jump beyond 35 points outside the 2020 shutdown (a probable transcription error).
What passes is still only 'unverified until cross-checked': the RBA H3 test (survey_crosscheck) is the independent audit of the conditions series.
"""
import argparse, csv, io, re, sys
from pipeline import surveys as S

ORDER = ["confidence", "conditions", "trading", "profitability", "employment", "fwd_orders", "stocks", "exports", "capex", "capacity_util",
         "labour_costs", "purchase_costs", "product_prices", "retail_prices"]
NAMES = {"confidence": "Business confidence", "conditions": "Business conditions", "trading": "Trading", "profitability": "Profitability",
         "employment": "Employment", "fwd_orders": "Forward orders", "stocks": "Stocks", "exports": "Exports", "capex": "Capex",
         "capacity_util": "Capacity utilisation rate", "labour_costs": "Labour costs", "purchase_costs": "Purchase costs",
         "product_prices": "Final products prices", "retail_prices": "Retail prices"}
JUMP = 35.0
JUMP_EXEMPT = ("2020-03", "2020-06")           # the shutdown produced genuine moves of this size

def _mn(a, b):
    """months from period a to period b"""
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])

def source_month(url):
    """(period, kind) of the source file's own date: the upload folder for wp-content links ('upload'), or a 2017m10 code / 'March-2022' name ('name')."""
    m = re.search(r"/wp-content/uploads/(\d{4})/(\d{2})/", url)
    if m: return f"{m.group(1)}-{m.group(2)}", "upload"
    m = re.search(r"(\d{4})m(\d{2})", url)
    if m: return f"{m.group(1)}-{m.group(2)}", "name"
    m = re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)[-_% 0-9A-Fa-f]{0,6}?(\d{4})", url, re.I)
    if m: return f"{int(m.group(2)):04d}-{S.MON3_NO[m.group(1)[:3].lower()]:02d}", "name"
    return None, None

def clean_table(text, verified_from="2025-09", ref_conditions=None):
    """ref_conditions: optional {YYYY-MM: value} from an independent standalone conditions series. It can only RELEASE a conditions value the
    identity check held back (when it agrees within 1 point); it never adds a value and never releases the components, which stay quarantined."""
    table = [r for r in csv.reader(io.StringIO(text.lstrip("﻿"))) if any(c.strip() for c in r)]
    head = table[0]; cols, src = {}, None
    for i, h in enumerate(head[1:], 1):
        k = re.sub(r"\s+", " ", h.strip().lower())
        if k in ("source", "source_pdf", "source pdf", "source url"): src = i
        else:
            f = S.NAB_CSV_ALIASES.get(k) or (k if k in S.NAB_FIELDS else None)
            if f: cols[i] = f
    keep, held, seen = {}, [], set()
    def hold(p, f, v, why, url): held.append({"Month": p, "Field": f, "Value": v, "Reason": why, "Source_PDF": url})
    for n, r in enumerate(table[1:], 2):
        p = S.csv_period(r[0]) if r else None
        url = r[src].strip() if src is not None and src < len(r) else ""
        cells = {f: r[i].strip() for i, f in cols.items() if i < len(r) and r[i].strip() not in ("", "n.a.", "na", "NA", "-", "n/a")}
        if not p: hold(r[0] if r else "", "(row)", "", f"month not understood (row {n})", url); continue
        if p in seen: hold(p, "(row)", "", "month appears twice; later row held back", url); continue
        seen.add(p)
        if p >= verified_from:
            for f, v in cells.items(): hold(p, f, v, f"months from {verified_from} are taken from the PDF parser, which reads the reports itself", url)
            continue
        if "asx300" in url.lower():
            for f, v in cells.items(): hold(p, f, v, "source is NAB's separate ASX300 survey, not the Monthly Business Survey", url)
            continue
        sm, kind = source_month(url)
        if sm:
            lag = _mn(p, sm)
            lo, hi = (0, 6) if kind == "upload" else (-1, 6)       # an upload folder can equal the data month when the survey is published early in the next month
            if not lo - 1 <= lag <= hi:
                for f, v in cells.items(): hold(p, f, v, f"source file is dated {sm} ({lag:+d} months from the data month), which cannot contain that month's report", url)
                continue
        vals = {}
        for f, raw in cells.items():
            try: v = float(raw.replace("−", "-").replace("–", "-"))
            except ValueError: hold(p, f, raw, "not a number", url); continue
            ok, a, b = S.nab_value_ok(f, v)
            if not ok: hold(p, f, v, f"outside the believable range {a} to {b}", url); continue
            vals[f] = v
        c = [vals.get(f) for f in S.NAB_COMPONENTS]
        if all(x is not None for x in c) and "conditions" in vals and abs(sum(c) / 3 - vals["conditions"]) > S.NAB_IDENT_TOL:
            why = f"conditions {vals['conditions']:g} is not the average of trading, profitability and employment {c} (average {sum(c) / 3:.2f})"
            r = (ref_conditions or {}).get(p)
            released = r is not None and abs(vals["conditions"] - r) <= 1.0
            if released: why += f"; conditions released because an independent reference series gives {r:g} (components stay held: nothing confirms them)"
            for f in (() if released else ("conditions",)) + S.NAB_COMPONENTS: hold(p, f, vals.pop(f), why, url)
        keep[p] = {"vals": vals, "url": url}
    months = sorted(keep)
    for i, p in enumerate(months):                 # identical to the previous month in the three headline fields = a month copied down
        if i and _mn(months[i - 1], p) == 1:
            a, b = keep[months[i - 1]]["vals"], keep[p]["vals"]
            keys = [f for f in ("confidence", "conditions", "trading") if f in a and f in b]
            if len(keys) >= 2 and all(a[f] == b[f] for f in keys):
                for f in list(b): hold(p, f, b.pop(f), f"headline values identical to {months[i - 1]} (probable duplicate row)", keep[p]["url"])
    months = [p for p in months if keep[p]["vals"]]
    for f in ORDER:
        prev = None
        for p in months:
            if f not in keep[p]["vals"]: continue
            v = keep[p]["vals"][f]
            if prev and _mn(prev[0], p) <= 3 and abs(v - prev[1]) > JUMP and not (JUMP_EXEMPT[0] <= p <= JUMP_EXEMPT[1] or JUMP_EXEMPT[0] <= prev[0] <= JUMP_EXEMPT[1]):
                hold(p, f, keep[p]["vals"].pop(f), f"jumps {v - prev[1]:+.0f} from {prev[0]} outside the 2020 shutdown (probable transcription error)", keep[p]["url"]); continue
            prev = (p, v)
    clean = [{"Month": p, **{NAMES[f]: ("%g" % keep[p]["vals"][f]) if f in keep[p]["vals"] else "" for f in ORDER}, "Source_PDF": keep[p]["url"]}
             for p in months if keep[p]["vals"]]
    return clean, held

def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--out", default="."); ap.add_argument("--verified-from", default="2025-09")
    ap.add_argument("--ref-conditions", help="standalone 'Date,Value' conditions reference (sense-check only)")
    a = ap.parse_args(argv)
    ref = None
    if a.ref_conditions:
        from pipeline.survey_crosscheck import load_reference
        ref = {str(k): float(v) for k, v in load_reference(a.ref_conditions).items()}
    clean, held = clean_table(open(a.csv, encoding="utf-8-sig").read(), a.verified_from, ref)
    write_csv(f"{a.out}/nab_history_clean.csv", clean, ["Month"] + [NAMES[f] for f in ORDER] + ["Source_PDF"])
    write_csv(f"{a.out}/nab_history_quarantine.csv", held, ["Month", "Field", "Value", "Reason", "Source_PDF"])
    n = sum(1 for r in clean for f in ORDER if r[NAMES[f]] != "")
    print(f"{len(clean)} months and {n} values kept; {len(held)} values held back")
    return 0

if __name__ == "__main__":
    sys.exit(main())
