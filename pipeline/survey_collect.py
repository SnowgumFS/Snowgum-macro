"""Automatic collector for the survey store. INTERNAL USE ONLY (see config/surveys.yaml).

For each survey it (1) crawls the publisher's own pages for report links (NAB's article pages each link their PDF), and (2) tries the
URL patterns marked `collect: true` for the months asked for. Every document it finds goes through the parsers in pipeline.surveys,
whose integrity checks (printed changes must match printed levels, table must agree with narrative, month must be unambiguous...) decide
what is accepted. The collector never trusts a file because of where it came from. PDFs are read in memory and not stored; only the
extracted values and a short evidence string are written to the store.

    python -m pipeline.survey_collect                       # the last 4 months (daily job)
    python -m pipeline.survey_collect --from 2022-02 --to 2026-10      # back-fill
"""
import argparse, datetime as dt, pathlib, re, sys
import yaml
from pipeline import surveys as S
from pipeline import survey_discover as D

def month_range(a, b):
    y, m = int(a[:4]), int(a[5:7]); ey, em = int(b[:4]), int(b[5:7]); out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}"); y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out

def recent_months(today, n=4):
    p = f"{today.year:04d}-{today.month:02d}"
    return month_range(S.shift(p, -(n - 1)), p)

def candidates(f, sid, spec, months, base="."):
    """URLs of documents to try, with the reason each was chosen. Probes only run for months inside their validity window."""
    out, log = {}, []
    if spec.get("seeds"):
        docs, _ = D.crawl(f, spec)
        for u in docs: out.setdefault(u, "crawl")
    if spec.get("known_urls_file"):         # report links found by hand (e.g. archived copies); each is still parsed and checked like any other
        try: lines = [l.strip() for l in open(pathlib.Path(base) / spec["known_urls_file"], encoding="utf-8") if l.strip() and not l.startswith("#")]
        except OSError as e: lines = []; log.append(f"   {sid}: known_urls_file unreadable ({e})")
        for u in lines: out.setdefault(u, "known url")
    for p in spec.get("probes", []):
        if not p.get("collect"): continue
        lo, hi = p.get("from", "0000-00"), p.get("to", "9999-99")
        for period in months:
            if not (lo <= period <= hi): continue
            hit, codes = None, {}
            for url in D.expand(p["template"], period, p.get("days")):
                status, content, note = f.get(url)
                if status == 200 and content: hit = url; break
                k = f"HTTP {status}" if status else (note or "no response"); codes[k] = codes.get(k, 0) + 1
            if hit: out.setdefault(hit, f"{p['name']} {period}")
            else: log.append(f"   {sid} {period} via {p['name']}: nothing ({', '.join(f'{k} x{n}' for k, n in sorted(codes.items()))})")
    return out, log

def collect(cfg, months, f=None, path=S.STORE, to_text=D.doc_text, only=None, reject_dir=None, base="."):
    f = f or D.Fetcher()
    rows, notes, saved = [], [], 0
    for sid, spec in cfg["surveys"].items():
        if spec.get("skip") or (only and sid not in only): continue
        cands, log = candidates(f, sid, spec, months, base); notes += log
        notes.append(f"== {sid}: {len(cands)} candidate documents")
        for url, why in sorted(cands.items()):
            status, content, note = f.get(url)
            if status != 200 or not content: notes.append(f"   {url}: could not download ({status or note})"); continue
            try: text = to_text(content)
            except Exception as e: notes.append(f"   {url}: text extraction failed ({str(e)[:80]})"); continue
            r, problems = S.parse_any(text, url)
            if not r and reject_dir and saved < 60:      # cap what is written to the repo per run      # keep the text of anything rejected so the parser can be fixed against the real layout (private repo only)
                d = pathlib.Path(reject_dir); d.mkdir(parents=True, exist_ok=True)
                (d / (re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("//", 1)[-1])[-120:] + ".txt")).write_text(text[:30000])
                saved += 1; notes.append(f"   {url}: text saved to {reject_dir}/ for inspection")
            if r: notes.append(f"   {url}: {len(r)} values accepted ({why})")
            rows += r; notes += [f"   {url}: {x}" for x in problems]
    sup = []
    n, conflicts = S.add(rows, path, sup)
    df = S.load(path)
    head = [f"SURVEY COLLECTION (internal use only) {dt.date.today()}", f"months asked for: {months[0]} to {months[-1]}", f"{n} new values stored", ""]
    return "\n".join(head + notes + ["", S.report(df, [f"SUPERSEDED {c}" for c in sup] + [f"CONFLICT {c}" for c in conflicts] + S.consistency(df))])

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="a"); ap.add_argument("--to", dest="b"); ap.add_argument("--only", nargs="*")
    ap.add_argument("--config", default="config/surveys.yaml")
    a = ap.parse_args(argv)
    today = dt.date.today()
    months = month_range(a.a, a.b or f"{today.year:04d}-{today.month:02d}") if a.a else recent_months(today)
    print(collect(yaml.safe_load(open(a.config)), months, only=a.only, reject_dir="rejected", base=pathlib.Path(a.config).resolve().parent.parent))

if __name__ == "__main__":
    sys.exit(main())
