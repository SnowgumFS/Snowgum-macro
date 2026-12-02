"""Writes docs/dashboard.html: the dashboard template with the Snowgum logo inlined, ready to embed (see web/embed.js and
docs/INSTALL_SQUARESPACE.md). Run by the daily build and by any change to the template."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE, LOGO, OUT = ROOT / "web/dashboard.template.html", ROOT / "web/logo.datauri.txt", pathlib.Path("docs/dashboard.html")

def render(template=TEMPLATE, logo=LOGO, out=OUT):
    html = template.read_text()
    if "__LOGO__" not in html:
        raise RuntimeError("template has no __LOGO__ placeholder")
    html = html.replace("__LOGO__", logo.read_text().strip())
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(html)
    return out

if __name__ == "__main__":
    print(render())
