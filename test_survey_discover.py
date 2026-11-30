"""Offline tests for the survey crawler: link handling, robots.txt, crawl limits, sampling and report output."""
import yaml
from pipeline import survey_discover as sd

class FakeSession:
    def __init__(self, pages): self.pages, self.calls = pages, []
    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        class R: pass
        r = R(); body = self.pages.get(url)
        if body is None: r.status_code, r.content, r.text = 404, b"", ""
        else:
            b = body if isinstance(body, bytes) else body.encode(); r.status_code, r.content, r.text = 200, b, b.decode("utf-8", "replace")
        return r

SPEC = {"name": "t", "terms_url": "x", "terms_note": "n", "keywords": ["conditions"],
        "seeds": ["https://ex.test/start"], "follow": r"ex\.test/(list|page)", "doc": r"survey-\d+\.pdf"}

def fetcher(pages): return sd.Fetcher(pause=0, session=FakeSession(pages))

def test_links_resolves_relative_and_dedupes():
    out = sd.links('<a href="/a">x</a><a href="/a">y</a><a href="b.pdf">z</a><a href="mailto:q@x">m</a>', "https://ex.test/dir/p")
    assert out == ["https://ex.test/a", "https://ex.test/dir/b.pdf"]

def test_crawl_finds_documents_across_pages_and_respects_depth():
    pages = {"https://ex.test/robots.txt": "",
             "https://ex.test/start": '<a href="/list/1">1</a><a href="/files/survey-1.pdf">d</a>',
             "https://ex.test/list/1": '<a href="/files/survey-2.pdf">d</a><a href="/list/2">n</a>',
             "https://ex.test/list/2": '<a href="/files/survey-3.pdf">d</a><a href="/list/3">n</a>',
             "https://ex.test/list/3": '<a href="/files/survey-4.pdf">d</a>'}
    d = lambda n: f"https://ex.test/files/survey-{n}.pdf"
    docs, _ = sd.crawl(fetcher(pages), {**SPEC, "max_depth": 2})
    assert sorted(docs) == [d(1), d(2)]              # list/2 is visited but its links are not read at depth 2
    docs, _ = sd.crawl(fetcher(pages), SPEC)          # default depth follows pagination all the way
    assert sorted(docs) == [d(1), d(2), d(3), d(4)]

def test_robots_disallow_is_obeyed():
    pages = {"https://ex.test/robots.txt": "User-agent: *\nDisallow: /list/",
             "https://ex.test/start": '<a href="/list/1">1</a>', "https://ex.test/list/1": '<a href="/files/survey-9.pdf">d</a>'}
    f = fetcher(pages); docs, _ = sd.crawl(f, SPEC)
    assert docs == [] and "https://ex.test/list/1" not in f.s.calls

def test_failed_page_is_logged_not_raised():
    f = fetcher({"https://ex.test/robots.txt": ""}); docs, log = sd.crawl(f, SPEC)
    assert docs == [] and log[0][2] == 404

def test_sample_spreads_first_and_last():
    docs = [f"d{i:02d}" for i in range(30)]
    s = sd.sample(docs, 5)
    assert s[0] == "d00" and s[-1] == "d29" and len(s) == 5 and sd.sample(docs[:3], 5) == docs[:3]

def test_snippets_find_keywords_with_context():
    t = "Intro text. Business conditions rose 3 points in June. Other."
    s = sd.snippets(t, ["business conditions"])
    assert s and "rose 3 points" in s[0]

def test_run_writes_private_report_and_text(tmp_path):
    from pypdf import PdfWriter
    pages = {"https://ex.test/robots.txt": "", "https://ex.test/start": '<a href="/files/survey-1.pdf">d</a>',
             "https://ex.test/files/survey-1.pdf": b"%PDF-1.4 not really a pdf"}
    cfg = {"surveys": {"t": SPEC}}
    rep = sd.run(cfg, f=fetcher(pages), n_docs=2, outdir=tmp_path / "out")
    assert "documents found: 1" in rep and "text extraction failed" in rep          # a broken PDF is reported, not fatal
    assert (tmp_path / "out" / "report.txt").exists()

def test_config_file_is_well_formed():
    cfg = yaml.safe_load(open("config/surveys.yaml"))
    assert cfg["use"] == "internal_only"
    for sid, s in cfg["surveys"].items():
        assert {"name", "terms_url", "terms_note", "seeds", "follow", "doc", "keywords"} <= set(s), sid
        import re; re.compile(s["follow"]); re.compile(s["doc"])


# ---- URL-pattern probing, saved pages, skip and retry ----
def test_expand_handles_month_names_next_month_and_year_rollover():
    t = "https://x/{yyyy_n}/{mm_n}/N-{Month}-{yyyy}-{month}-{Mon}-{yy}-{mm}.pdf"
    assert sd.expand(t, "2025-09") == ["https://x/2025/10/N-September-2025-september-Sep-25-09.pdf"]
    assert sd.expand(t, "2025-12")[0].startswith("https://x/2026/01/")

def test_expand_date_scan_uses_weekdays_only():
    urls = sd.expand("https://x/er{yyyymmdd}.pdf", "2024-01", days=(6, 21))
    days = [u[-6:-4] for u in urls]
    assert days == ["08", "09", "10", "11", "12", "15", "16", "17", "18", "19"]       # 1 Jan 2024 was a Monday: weekends (6,7,13,14,20,21) skipped

def test_probe_reports_found_and_verifies_the_month_in_the_text():
    pages = {"https://ex.test/robots.txt": "",
             "https://ex.test/2025/N-September-2025.html": "<p>Survey for September 2025. Business conditions rose.</p>",
             "https://ex.test/2024/N-March-2024.html": "<p>Survey for February 2024 only.</p>"}      # exists, but names the wrong month
    spec = {**SPEC, "probe_periods": ["2025-09", "2024-03", "2023-01"], "probes": [{"name": "p", "template": "https://ex.test/{yyyy}/N-{Month}-{yyyy}.html"}]}
    import pathlib, tempfile
    out = pathlib.Path(tempfile.mkdtemp()); (out / "text").mkdir()
    rep = "\n".join(sd.probe(fetcher(pages), "t", spec, out))
    assert "2025-09: FOUND" in rep and "month-verified: yes" in rep
    assert "2024-03: FOUND" in rep and "month-verified: NO" in rep
    assert "2023-01: not found" in rep and "2 of 3 months found, 1 month-verified" in rep

def test_probe_date_scan_stops_at_first_hit():
    pages = {"https://ex.test/robots.txt": "", "https://ex.test/er20240116.html": "January 2024 sentiment"}
    spec = {**SPEC, "probe_periods": ["2024-01"], "probes": [{"name": "p", "template": "https://ex.test/er{yyyymmdd}.html", "days": [6, 21]}]}
    import pathlib, tempfile
    out = pathlib.Path(tempfile.mkdtemp()); (out / "text").mkdir()
    f = fetcher(pages); rep = "\n".join(sd.probe(f, "t", spec, out))
    assert "FOUND https://ex.test/er20240116.html" in rep and not any(u.endswith("er20240117.html") for u in f.s.calls)

def test_busy_server_is_retried_once():
    class Busy:
        def __init__(self): self.n = 0
        def get(self, url, headers=None, timeout=None):
            class R: pass
            r = R()
            if url.endswith("robots.txt"): r.status_code, r.content, r.text = 200, b"", ""
            else:
                self.n += 1; r.status_code = 503 if self.n == 1 else 200; r.content, r.text = b"ok", "ok"
            return r
    f = sd.Fetcher(pause=0, session=Busy(), retry_wait=0)
    assert f.get("https://ex.test/a")[0] == 200

def test_skipped_survey_is_reported_and_not_fetched(tmp_path):
    cfg = {"surveys": {"s": {**SPEC, "skip": "blocked"}}}
    f = fetcher({"https://ex.test/robots.txt": ""})
    rep = sd.run(cfg, f=f, outdir=tmp_path / "o")
    assert "SKIPPED: blocked" in rep and f.s.calls == []

def test_save_pages_keeps_text_of_matching_pages(tmp_path):
    pages = {"https://ex.test/robots.txt": "", "https://ex.test/start": '<a href="/list/key-indicators-nov">k</a>',
             "https://ex.test/list/key-indicators-nov": "<html><script>x=1</script><p>Index 49.6 points</p></html>"}
    spec = {**SPEC, "save_pages": "key-indicators", "follow": r"ex\.test/list"}
    rep = sd.run({"surveys": {"t": spec}}, f=fetcher(pages), outdir=tmp_path / "o")
    assert "saved page text" in rep and any("Index 49.6 points" in p.read_text() for p in (tmp_path / "o" / "text").iterdir())
