"""Release gate for the printout: it must fit on one A4 page, today and in the longest case (three estimates and a change-of-method notice).
Needs playwright and pypdf.    python tools/check_print.py [--out DIR]"""
import argparse, io, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_page as C

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args(); bad = []
    import pypdf
    from playwright.sync_api import sync_playwright
    html = (C.ROOT / "docs/dashboard.html").read_text(); cases = C.cases(json.loads((C.ROOT / "docs/data/dashboard.json").read_text()))
    with sync_playwright() as p:
        b = p.chromium.launch()
        for name in ("today", "below zero, range includes growth", "three estimates"):
            for w in (1200, 942, 375):                      # the charts are drawn for the screen the visitor prints from
                pg = b.new_page(viewport={"width": w, "height": 900})
                pg.route("**/*", lambda r: r.fulfill(body=json.dumps(cases[name]), content_type="application/json", headers={"access-control-allow-origin": "*"}) if r.request.url.startswith(C.URL) else r.abort() if "fonts" in r.request.url else r.fulfill(body=html, content_type="text/html"))
                pg.goto("https://page.test/"); pg.wait_for_timeout(400); f = pg.pdf(prefer_css_page_size=True); n = len(pypdf.PdfReader(io.BytesIO(f)).pages)
                if a.out: (pathlib.Path(a.out) / f"print_{name.replace(' ', '_').replace(',', '')}_{w}.pdf").write_bytes(f)
                print("ok  " if n == 1 else "FAIL", f"{name}, printed from {w}px: {n} page(s)"); bad += [name] * (n != 1); pg.close()
        b.close()
    if bad: sys.exit("FAILED: the printout does not fit on one page")

if __name__ == "__main__": main()
