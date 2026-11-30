"""S&P Global Flash Australia PMI: reads the monthly release PDFs that a person has saved from the public S&P Global site.

INTERNAL USE ONLY. The runner cannot fetch S&P pages (HTTP 403) and the release disclaims unauthorised copying, so this reads files
placed in a PRIVATE folder (default data/surveys/spglobal_flash/, git-ignored). It stores only the headline numbers, never the PDF text.

Each release gives two readings per series: the new flash value for the month and the (revised) value for the month before.
Every field is checked: the month named in the report, the month named in the data-collection line, and the month label on the
prior reading must all agree, or the file is rejected, not guessed at."""
import calendar, hashlib, pathlib, re, sys
import pandas as pd

MONTHS = list(calendar.month_name)[1:]
FIELDS = {   # field name: heading exactly as printed in the release header
    "composite": "Flash Australia Composite PMI Output Index",
    "services": "Flash Australia Services PMI Business Activity Index",
    "manufacturing": "Flash Australia Manufacturing PMI",
    "mfg_output": "Flash Australia Manufacturing PMI Output Index",
}
PMI_RANGE = (20.0, 80.0)      # a diffusion index outside this is a misread, not a reading

def _norm(text):
    return " ".join(text.replace("’", "'").split())

def pdf_text(path, pages=2):
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages[:pages])

def parse_flash_text(text):
    """Returns {month (Period), release_date, composite, composite_prev, services, ... , prior_label}. Raises ValueError on any doubt."""
    t = _norm(text)
    mon_re = "(" + "|".join(MONTHS) + ")"
    comment = re.search(r"Comment " + mon_re + r" (20\d\d)", t)
    collected = re.search(r"Data were collected \d{1,2}-\d{1,2} " + mon_re + r" (20\d\d)", t)
    if not comment or not collected:
        raise ValueError("could not find the report month ('Comment <Month> <Year>') and the data-collection line")
    if comment.groups() != collected.groups():
        raise ValueError(f"report month {comment.groups()} disagrees with data-collection month {collected.groups()}")
    month = pd.Period(f"{comment.group(2)}-{MONTHS.index(comment.group(1)) + 1:02d}", freq="M")
    out = {"month": month}
    prior_label = month - 1
    for key, heading in FIELDS.items():
        # the heading must be followed directly by the value, so 'Manufacturing PMI' does not match 'Manufacturing PMI Output Index'
        m = re.search(re.escape(heading) + r":\s*(\d{2}(?:\.\d)?)\s*\(([A-Z][a-z]{2,8}):\s*(\d{2}(?:\.\d)?)\)", t)
        if not m:
            raise ValueError(f"could not find '{heading}: <value> (<prior month>: <value>)'")
        val, label, prev = float(m.group(1)), m.group(2), float(m.group(3))
        if not (PMI_RANGE[0] <= val <= PMI_RANGE[1] and PMI_RANGE[0] <= prev <= PMI_RANGE[1]):
            raise ValueError(f"{key}: values {val}/{prev} outside the plausible range {PMI_RANGE}")
        if not MONTHS[prior_label.month - 1].startswith(label[:3]):
            raise ValueError(f"{key}: prior reading is labelled '{label}' but the month before {month} is {MONTHS[prior_label.month - 1]}")
        out[key], out[key + "_prev"] = val, prev
    rel = re.search(r"Embargoed until \d{4} AE[SD]T (\d{1,2}) " + mon_re + r" (20\d\d)", t)
    if rel:
        out["release_date"] = pd.Timestamp(int(rel.group(3)), MONTHS.index(rel.group(2)) + 1, int(rel.group(1)))
        if out["release_date"].to_period("M") != month:
            raise ValueError(f"release date {out['release_date'].date()} is not in the survey month {month}")
    return out

def load_dir(folder="data/surveys/spglobal_flash"):
    """Parses every PDF in the folder. Returns (table indexed by month, problems). A file that fails any check is reported and left out."""
    rows, problems = [], []
    for p in sorted(pathlib.Path(folder).glob("*.pdf")):
        try:
            r = parse_flash_text(pdf_text(p)); r["file"] = p.name; r["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            rows.append(r)
        except Exception as e:
            problems.append(f"{p.name}: REJECTED ({e})")
    if not rows:
        return pd.DataFrame(), problems
    df = pd.DataFrame(rows)
    dup = df[df["month"].duplicated(keep=False)]
    for m, g in dup.groupby("month"):
        if g[list(FIELDS)].nunique().max() > 1:
            problems.append(f"{m}: {len(g)} files give different values ({', '.join(g['file'])}); none used")
        df = df[df["month"] != m]
        df = pd.concat([df, g.iloc[[0]]]) if g[list(FIELDS)].nunique().max() <= 1 else df
    return df.set_index("month").sort_index(), problems

ACCEPTED_FLASH = {"verified_two_reads", "primary_single_read", "corroborated", "primary_parsed"}   # anything else is shown but never modelled
ACCEPTED_PRIOR = {"primary_single_read", "primary_parsed", ""}                                        # 'secondary' restatements are shown, not modelled
REVISION_TOLERANCE = 1.5     # a restated value this far from the flash print of the same month is flagged (the largest seen so far is 1.3)

def series(df, field="composite", asof=None, basis="best"):
    """The reading a user would have had on a date. basis='flash' uses each month's first print only. basis='best' (the default)
    uses the restated value (the prior reading printed in the NEXT month's report) wherever one exists, and the flash print for
    the newest month. `asof` hides reports released after that date. Values whose status is not accepted are left out.
    Returns (series, notes)."""
    d = df if asof is None else df[(df["release_date"].isna()) | (df["release_date"] <= pd.Timestamp(asof))]
    if "flash_status" in d: d = d[d["flash_status"].fillna("primary_parsed").isin(ACCEPTED_FLASH)]
    flash = d[field].dropna()
    s, notes = flash.copy(), []
    if basis == "best":
        pr = df if asof is None else df[(df["release_date"].isna()) | (df["release_date"] <= pd.Timestamp(asof))]
        if "prior_status" in pr: pr = pr[pr["prior_status"].fillna("").isin(ACCEPTED_PRIOR)]
        prior = pr[field + "_prev"].dropna(); prior.index = prior.index - 1          # next month's report restates this month
        for m, v in prior.items():
            if m in flash.index and v != flash[m]: notes.append(f"{m}: flash {flash[m]:.1f} later restated {v:.1f}")
            s.loc[m] = v
    return s.sort_index(), notes

def consistency(df, tol=REVISION_TOLERANCE):
    """Flash print of month m versus the value report m+1 gives for m. Large gaps point to a misread number. Returns (rows, summary)."""
    out = []
    for m in df.index:
        if (m + 1) not in df.index: continue
        for f in FIELDS:
            a, b = df.loc[m, f], df.loc[m + 1, f + "_prev"]
            if pd.notna(a) and pd.notna(b): out.append((str(m), f, float(a), float(b), round(float(b) - float(a), 2)))
    t = pd.DataFrame(out, columns=["month", "field", "flash", "restated", "diff"])
    summary = {f: (len(g), g["diff"].abs().mean(), g["diff"].abs().max()) for f, g in t.groupby("field")} if len(t) else {}
    return t[t["diff"].abs() > tol], summary

def check_row(r):
    """Structural checks on one report row. Returns a list of problems (empty = fine)."""
    bad = []
    for kind in ("", "_prev"):
        v = {f: r.get(f + kind) for f in ("composite", "services", "manufacturing", "mfg_output")}
        for f, x in v.items():
            if pd.notna(x) and not (PMI_RANGE[0] <= x <= PMI_RANGE[1]): bad.append(f"{f}{kind} {x} outside {PMI_RANGE}")
        c, sv, mo = v["composite"], v["services"], v["mfg_output"]
        if pd.notna(c) and pd.notna(sv) and pd.notna(mo) and not (min(sv, mo) - 0.15 <= c <= max(sv, mo) + 0.15):
            bad.append(f"composite{kind} {c} is not between services {sv} and manufacturing output {mo}")
    rd = r.get("release_date")
    if pd.notna(rd):
        if pd.Timestamp(rd).weekday() >= 5: bad.append(f"release date {pd.Timestamp(rd).date()} is a weekend")
        if pd.Timestamp(rd).to_period("M") != r["month"]: bad.append(f"release date {pd.Timestamp(rd).date()} is not in {r['month']}")
    return bad

def load_csv(path):
    """The private table of reports (one row per release). Rows failing a check are rejected and listed, never repaired."""
    raw = pd.read_csv(path, dtype={"month": str})
    rows, problems = [], []
    for _, x in raw.iterrows():
        r = x.to_dict()
        try:
            r["month"] = pd.Period(r["month"], freq="M"); r["release_date"] = pd.Timestamp(r["release_date"])
        except Exception:
            problems.append(f"row '{x.get('month')}': unreadable month or date"); continue
        r["flash_status"] = str(r.get("flash_status") or ""); r["prior_status"] = "" if pd.isna(r.get("prior_status")) else str(r["prior_status"])
        bad = check_row(r)
        if r["flash_status"] not in ACCEPTED_FLASH | {"user_only"}: bad.append(f"unknown flash_status '{r['flash_status']}'")
        if bad: problems.append(f"{r['month']}: REJECTED ({'; '.join(bad)})"); continue
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty: return df, problems
    if df["month"].duplicated().any():
        problems.append(f"duplicate months in table: {sorted(set(df.loc[df['month'].duplicated(), 'month'].astype(str)))}")
        df = df[~df["month"].duplicated(keep=False)]
    return df.set_index("month").sort_index(), problems

def load_all(folder="data/surveys/spglobal_flash", table="data/surveys/spglobal_flash_reports.csv"):
    """The table plus any release PDFs in the folder. A PDF is the better evidence, so it replaces a table row for the same month;
    a disagreement beyond rounding is reported."""
    parts, problems = [], []
    if pathlib.Path(table).exists():
        t, p = load_csv(table); problems += p; parts.append(t)
    pdf, p = load_dir(folder) if pathlib.Path(folder).exists() else (pd.DataFrame(), [])
    problems += p
    if not pdf.empty:
        pdf = pdf.assign(flash_status="primary_parsed", prior_status="primary_parsed")
        if parts and not parts[0].empty:
            for m in pdf.index.intersection(parts[0].index):
                for f in FIELDS:
                    if abs(pdf.loc[m, f] - parts[0].loc[m, f]) > 0.05: problems.append(f"{m}: PDF says {f} {pdf.loc[m, f]} but the table says {parts[0].loc[m, f]}; PDF used")
            parts[0] = parts[0].drop(pdf.index.intersection(parts[0].index))
        parts.append(pdf)
    parts = [x for x in parts if not x.empty]
    return (pd.concat(parts).sort_index() if parts else pd.DataFrame()), problems

def report(df, problems):
    L = ["S&P GLOBAL FLASH AUSTRALIA PMI (private; headline numbers only)", ""]
    if df.empty:
        return "\n".join(L + ["no valid release files found"] + problems)
    full = pd.period_range(df.index.min(), df.index.max(), freq="M")
    miss = [str(m) for m in full.difference(df.index)]
    L.append(f"{len(df)} releases, {df.index.min()} to {df.index.max()}; months with no release file: {', '.join(miss) if miss else 'none'}")
    best, _ = series(df, "composite"); gaps = [str(m) for m in pd.period_range(best.index.min(), best.index.max(), freq="M").difference(best.index)]
    L.append(f"best-known composite series: {best.index.min()} to {best.index.max()}, months still missing inside that span: {', '.join(gaps) if gaps else 'none'}")
    for f in FIELDS:
        s, notes = series(df, f)
        L.append(f"{f}: latest {s.iloc[-1]:.1f} ({s.index[-1]}), prior {s.iloc[-2]:.1f}; {len(s)} months in the best-known series, {len(notes)} restated" if len(s) > 1 else f"{f}: latest {s.iloc[-1]:.1f}")
    big, summ = consistency(df)
    for f, (n, mabs, mx) in summ.items():
        L.append(f"flash vs next report's restatement, {f}: {n} pairs, mean abs {mabs:.2f}, max abs {mx:.1f}")
    L.append(f"pairs beyond {REVISION_TOLERANCE} points (possible misread): {len(big)}")
    L += [f"   {r.month} {r.field}: flash {r.flash}, restated {r.restated}" for r in big.itertuples()]
    if "flash_status" in df:
        L.append("evidence: " + ", ".join(f"{k} {v}" for k, v in df["flash_status"].value_counts().items()))
    q = best.groupby(best.index.asfreq("Q")).count()
    L.append(f"complete quarters (3 months) usable for the composite: {int((q == 3).sum())} of {len(q)} quarters touched")
    L += problems
    return "\n".join(L)

def main(folder="data/surveys/spglobal_flash"):
    df, problems = load_dir(folder)
    print(report(df, problems))

if __name__ == "__main__":
    main(*sys.argv[1:])
