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
