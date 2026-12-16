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
