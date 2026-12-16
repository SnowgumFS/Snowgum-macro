from pipeline import render_page as R

def test_render_inlines_the_logo(tmp_path):
    t = tmp_path / "t.html"; l = tmp_path / "l.txt"; o = tmp_path / "o.html"
    t.write_text('<img src="__LOGO__">'); l.write_text("data:image/png;base64,AAAA\n")
    R.render(t, l, o)
    assert o.read_text() == '<img src="data:image/png;base64,AAAA">'

def test_the_real_template_renders(tmp_path):
    out = R.render(out=tmp_path / "d.html")
    html = out.read_text()
    assert "__LOGO__" not in html and "<img" not in html and "snowgumHeight" in html     # no logo: the website header carries it
    assert "where would a rule-based central bank set interest rates, what is underlying inflation doing" in html

def _page(): return R.TEMPLATE.read_text()

def test_every_card_has_a_plain_answer_and_closed_technical_notes():
    import re
    t = _page()
    for k in ("gdp", "tay", "mct", "sah"):
        c = t[t.index(f'id="c-{k}"'):]; c = c[:c.index("</article>")]
        assert c.index(f'id="w-{k}"') < c.index('<details class="tn">') < c.index("<summary>Technical notes")       # native element: works by keyboard, closed unless opened
    assert not re.search(r"<details[^>]*\bopen\b", t)

def test_technical_content_is_still_there_inside_the_notes():
    t = _page(); inside = {"gdp": "h1 h3 m1 m2 m3 gsub ctab cnote bm bt by bfc bch bst bnote", "tay": "ts ctl say unv hm", "mct": "ms mtiles mch mtr", "sah": "ss2 ss sf sch wintro wsay wt wnote calsay tt tnote"}
    for k, ids in inside.items():
        c = t[t.index(f'id="c-{k}"'):]; c = c[:c.index("</article>")]; c = c[c.index("<details"):]
        for i in ids.split(): assert f'id="{i}"' in c, (k, i)

def test_the_sector_trend_is_off_the_page_but_its_code_stays():
    t = _page(); assert "sector by sector" not in t.lower() and "multivariate trend" not in t.lower()
    from pipeline import inflation_mct; assert callable(inflation_mct.build)

def test_gdp_notes_are_split_into_closed_drop_downs():
    t = _page(); c = t[t.index('id="c-gdp"'):]; c = c[:c.index("</article>")]
    where = {"n-est": "h1 h3 m1 m2 m3 d1 d2 d3 rrec gsub", "sbwrap": "sbn sbt sbx", "cwrap": "cnote ctab", "n-bt": "bm bt by bfc bch bst bnote", "n-meth": "inote"}
    ids = list(where); pos = [c.index(f'<details class="tn sub" id="{i}"') for i in ids] + [len(c)]; assert pos == sorted(pos)
    for i, a, b in zip(ids, pos, pos[1:]):
        for x in where[i].split(): assert f'id="{x}"' in c[a:b], (i, x)

def test_the_page_does_not_describe_a_model_by_hand():
    t = _page(); assert "moves as each month" not in t and "has the quarter’s hard data" not in t and "with the widest range" not in t and "until the models pass" not in t
    assert "G.describe" in t and "parts_used" in t                       # the words come from the model in use (pipeline/describe.py)
