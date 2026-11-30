"""Discovery for survey sources. Crawls each publisher's pages a few levels deep, lists the documents it finds, and saves the
extracted text of a spread of them so parsers can be written against REAL text instead of guessed layouts.

INTERNAL USE ONLY. Output goes to survey_discovery/ and is uploaded as a private workflow artifact. It is never committed.
The crawler identifies itself, obeys robots.txt, waits between requests and stays inside each survey's own allowed pages."""
import io, pathlib, re, sys, time, urllib.parse, urllib.robotparser
import requests, yaml

UA = {"User-Agent": "SnowgumMacro/1.0 (internal research; contact@snowgumfs.com)"}
OUT = pathlib.Path("survey_discovery")
PAUSE = 1.0

class Fetcher:
    def __init__(self, pause=PAUSE, session=None):
        self.s = session or requests.Session(); self.pause = pause; self.robots = {}; self.last = 0.0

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
        wait = self.pause - (time.time() - self.last)
        if wait > 0: time.sleep(wait)
        self.last = time.time()
        try:
            r = self.s.get(url, headers=UA, timeout=60)
            return r.status_code, (r.content if r.status_code == 200 else b""), ""
        except requests.RequestException as e:
            return None, b"", str(e)[:120]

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

def crawl(f, spec, max_pages=80):
    follow, doc = re.compile(spec["follow"]), re.compile(spec["doc"])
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
        if status != 200 or depth >= max_depth: continue
        html = content.decode("utf-8", errors="replace")
        for u in links(html, url):
            if doc.search(u) and u not in docs: docs.append(u)
            elif follow.search(u) and u not in seen: queue.append((u, depth + 1))
    return docs, log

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
        docs, log = crawl(f, spec)
        rep.append(f"   pages visited: {sum(1 for _, k, _ in log if k == 'page')}, documents found: {len(docs)}")
        for u, k, st in log:
            if k == "page": rep.append(f"     page {st}: {u}")
        for i, u in enumerate(sorted(docs)[:6]): rep.append(f"     doc  {u}")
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
        rep.append("")
    (outdir / "report.txt").write_text("\n".join(rep))
    return "\n".join(rep)

def main():
    cfg = yaml.safe_load(open("config/surveys.yaml"))
    print(run(cfg))

if __name__ == "__main__":
    main()
