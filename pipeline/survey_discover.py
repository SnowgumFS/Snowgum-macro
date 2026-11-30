"""Discovery for survey sources. Crawls each publisher's pages a few levels deep, lists the documents it finds, and saves the
extracted text of a spread of them so parsers can be written against REAL text instead of guessed layouts.

INTERNAL USE ONLY. Output goes to survey_discovery/ and is uploaded as a private workflow artifact. It is never committed.
The crawler identifies itself, obeys robots.txt, waits between requests and stays inside each survey's own allowed pages."""
import datetime as dt, io, pathlib, re, sys, time, urllib.parse, urllib.robotparser
import requests, yaml

UA = {"User-Agent": "SnowgumMacro/1.0 (internal research; contact@snowgumfs.com)"}
OUT = pathlib.Path("survey_discovery")
PAUSE = 1.0

class Fetcher:
    def __init__(self, pause=PAUSE, session=None, retry_wait=10):
        self.s = session or requests.Session(); self.pause = pause; self.robots = {}; self.last = 0.0; self.retry_wait = retry_wait

    def allowed(self, url):
        host = "{0.scheme}://{0.netloc}".format(urllib.parse.urlparse(url))
        if host not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(host + "/robots.txt", headers=UA, timeout=30)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self.robots[host] = rp
        return self.robots[host].can_fetch(UA["User-Agent"], url)

    def get(self, url):
        """Returns (status, content_bytes, note). Never raises."""
        if not self.allowed(url):
            return None, b"", "blocked by robots.txt"
        for attempt in (0, 1):                      # one polite retry when the server says "busy" (503) or "slow down" (429)
            wait = self.pause - (time.time() - self.last)
            if wait > 0: time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(url, headers=UA, timeout=60)
            except requests.RequestException as e:
                return None, b"", str(e)[:120]
            if r.status_code in (429, 503) and attempt == 0:
                time.sleep(self.retry_wait); continue
            return r.status_code, (r.content if r.status_code == 200 else b""), ""

HREF = re.compile(r"""href=["']([^"'#]+)["']""", re.I)

def links(html, base):
    out = []
    for m in HREF.finditer(html):
        u = urllib.parse.urljoin(base, m.group(1).strip().replace("&amp;", "&"))
        if u.startswith("http") and u not in out: out.append(u)
    return out

def pdf_text(content, pages=4):
    from pypdf import PdfReader
    r = PdfReader(io.BytesIO(content))
    return "\n".join((p.extract_text() or "") for p in r.pages[:pages])

def crawl(f, spec, max_pages=80, keep=None):
    follow, doc = re.compile(spec["follow"]), re.compile(spec["doc"])
    save = re.compile(spec["save_pages"]) if spec.get("save_pages") else None
    max_depth = spec.get("max_depth", 6)       # archives are paginated, so listing pages can be several clicks deep
    seen, queue, docs, log = set(), [(u, 0) for u in spec["seeds"]], [], []
    while queue and len(seen) < max_pages:
        url, depth = queue.pop(0)
        if url in seen: continue
        seen.add(url)
        if doc.search(url):
            docs.append(url); log.append((url, "document", None)); continue
        status, content, note = f.get(url)
        log.append((url, "page", status if not note else note))
        if status == 200 and content[:4] == b"%PDF":      # a redirect link (e.g. /link/<guid>.aspx) that serves a PDF
            docs.append(url); continue
        if status != 200 or depth >= max_depth: continue
        html = content.decode("utf-8", errors="replace")
        if save and keep is not None and save.search(url):
            keep.append((url, html_text(html), [u for u in links(html, url) if re.search(r"\.pdf(\?|$)|download|/link/[0-9a-f]{32}", u, re.I)]))
        for u in links(html, url):
            if doc.search(u) and u not in docs: docs.append(u)
            elif follow.search(u) and u not in seen: queue.append((u, depth + 1))
    return docs, log

def html_text(html):
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

def expand(template, period, days=None):
    """Candidate URLs for a month. Placeholders: {yyyy} {yy} {mm} {Month} {month} {Mon} {mon}, the NEXT month's {yyyy_n} {mm_n}
    (publishers often file a release under the following month's upload folder), and {yyyymmdd} which scans the weekdays
    in `days` (default 6 to 21) because release dates move around."""
    y, m = int(period[:4]), int(period[5:7])
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    base = dict(yyyy=y, yy=f"{y % 100:02d}", mm=f"{m:02d}", Month=MONTHS[m - 1], month=MONTHS[m - 1].lower(), Mon=MONTHS[m - 1][:3], mon=MONTHS[m - 1][:3].lower(),
                yyyy_n=ny, mm_n=f"{nm:02d}")
    if "{yyyymmdd}" not in template:
        return [template.format(**base)]
    lo, hi = days or (6, 21)
    return [template.format(yyyymmdd=f"{y}{m:02d}{d:02d}", **base) for d in range(lo, hi + 1) if dt.date(y, m, d).weekday() < 5]

def doc_text(content):
    return pdf_text(content) if content[:4] == b"%PDF" else html_text(content.decode("utf-8", errors="replace"))

def probe(f, sid, spec, outdir, keep=2):
    """Tries each URL pattern for a spread of months and reports which patterns really exist, and whether the downloaded text
    names the month it should (a hit whose text names another month is not counted as verified)."""
    rep = []
    for p in spec.get("probes", []):
        rep.append(f"   probe {p['name']}: {p['template']}")
        found = verified = saved = requests_made = 0
        for period in spec["probe_periods"]:
            hit, why = None, {}
            for url in expand(p["template"], period, p.get("days")):
                requests_made += 1
                status, content, note = f.get(url)
                if status == 200 and content: hit = (url, content); break
                k = f"HTTP {status}" if status else (note or "no response"); why[k] = why.get(k, 0) + 1
            if not hit:
                rep.append(f"      {period}: not found ({', '.join(f'{k} x{n}' for k, n in sorted(why.items()))})"); continue
            url, content = hit; found += 1
            try:
                text = doc_text(content)
            except Exception as e:
                rep.append(f"      {period}: FOUND {url} but text extraction failed ({str(e)[:80]})"); continue
            mon, yr = MONTHS[int(period[5:7]) - 1], period[:4]
            ok = mon.lower() in text.lower() and yr in text; verified += ok
            rep.append(f"      {period}: FOUND {url} ({len(content):,} bytes, {len(text):,} chars, month-verified: {'yes' if ok else 'NO'})")
            if saved < keep:
                saved += 1
                (outdir / "text" / f"{sid}__{p['name']}__{period}.txt").write_text(text[:15000])
                rep += [f"           > {x}" for x in snippets(text, spec["keywords"], limit=5)]
        rep.append(f"   probe {p['name']} summary: {found} of {len(spec['probe_periods'])} months found, {verified} month-verified, {requests_made} requests")
    return rep

def sample(docs, n):
    """A spread across the list (first, last and evenly between) so old and new layouts are both seen."""
    docs = sorted(set(docs))
    if len(docs) <= n: return docs
    step = (len(docs) - 1) / (n - 1)
    return [docs[round(i * step)] for i in range(n)]

def snippets(text, keywords, width=160, limit=12):
    out, low = [], text.lower()
    for k in keywords:
        for m in re.finditer(re.escape(k.lower()), low):
            a, b = max(0, m.start() - width // 2), min(len(text), m.end() + width)
            s = " ".join(text[a:b].split())
            if s not in out: out.append(s)
            if len(out) >= limit: return out
    return out

def run(cfg, f=None, n_docs=8, outdir=OUT):
    f = f or Fetcher()
    outdir = pathlib.Path(outdir); (outdir / "text").mkdir(parents=True, exist_ok=True)
    rep = ["SURVEY DISCOVERY (internal use only; do not commit or publish)", ""]
    for sid, spec in cfg["surveys"].items():
        rep += [f"== {sid}: {spec['name']}", f"   terms: {spec['terms_note']}  [{spec['terms_url']}]"]
        if spec.get("skip"):
            rep += [f"   SKIPPED: {spec['skip']}", ""]; continue
        kept = []
        docs, log = crawl(f, spec, keep=kept)
        rep.append(f"   pages visited: {sum(1 for _, k, _ in log if k == 'page')}, documents found: {len(docs)}")
        for u, k, st in log:
            if k == "page": rep.append(f"     page {st}: {u}")
        for i, u in enumerate(sorted(docs)[:6]): rep.append(f"     doc  {u}")
        for u, text, pdfs in kept[:6]:
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", u.split("//", 1)[-1])[-110:]
            (outdir / "text" / f"{sid}__page__{name}.txt").write_text(text[:20000])
            rep.append(f"   [saved page text, {len(text):,} chars] {u}")
            rep += [f"        > {x}" for x in snippets(text, spec["keywords"], limit=4)]
            rep += [f"        pdf/download link: {x}" for x in pdfs[:10]]
        if len(docs) > 6: rep.append(f"     ... and {len(docs) - 6} more (first/last above are alphabetical, not by date)")
        for u in sample(docs, n_docs):
            status, content, note = f.get(u)
            if status != 200:
                rep.append(f"   [download failed] {u} ({status or note})"); continue
            try:
                text = pdf_text(content) if (content[:4] == b"%PDF") else re.sub(r"<[^>]+>", " ", content.decode("utf-8", errors="replace"))
            except Exception as e:
                rep.append(f"   [text extraction failed] {u} ({str(e)[:100]})"); continue
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", u.split("//", 1)[-1])[-110:]
            (outdir / "text" / f"{sid}__{name}.txt").write_text(text[:12000])
            rep.append(f"   [{len(content):,} bytes, {len(text):,} chars of text] {u}")
            rep += [f"        > {s}" for s in snippets(text, spec["keywords"], limit=6)]
        rep += probe(f, sid, spec, outdir)
        rep.append("")
    (outdir / "report.txt").write_text("\n".join(rep))
    return "\n".join(rep)

def main():
    cfg = yaml.safe_load(open("config/surveys.yaml"))
    print(run(cfg))

if __name__ == "__main__":
    main()
