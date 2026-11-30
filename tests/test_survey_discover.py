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
