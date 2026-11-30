"""ONE-OFF back-fill helper. Run this on your own computer (not on GitHub), because business.nab.com.au refuses the GitHub runner (HTTP 503).

It downloads NAB Monthly Business Survey PDFs for a range of months into a local folder. You then drag that folder's PDFs into the
private repo's `inbox/` folder; the ingest workflow parses them, checks them and stores the values. Nothing here touches the public repo.

    python tools/fetch_nab_archive.py --from 2014-01 --to 2025-12 --out nab_pdfs [--every 3]

Each report's table carries three consecutive months, so every 3rd report covers the whole series, but later reports also restate earlier
months; by default every month is attempted and `--every 3` is the minimum needed. File names at NAB are irregular, so several
patterns are tried for each month, in the month's own upload folder and the next month's. A file is kept only if its text names the
month and year asked for (verified), otherwise it is discarded and the month is listed as missing. Needs: pip install requests pypdf
"""
import argparse, io, os, re, sys, time
import requests
from pypdf import PdfReader

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
HOST = "https://business.nab.com.au/wp-content/uploads"
# Name patterns seen in search results for this host (irregular; extend as new ones are found). {M}=Month {m}=month {y}=year {mm}=2-digit
NAMES = ["NAB-Monthly-Business-Survey-{M}-{y}.pdf", "nab-monthly-business-survey-{m}-{y}.pdf", "{y}m{mm}-NAB-Monthly-Business-Survey.pdf",
         "{y}m{mm}-NAB-Monthly-Business-Survey-Final.pdf", "{y}m{mm}%20NAB%20Monthly%20Business%20Survey.pdf", "NAB-Monthly-Business-Survey-{M}.pdf",
         "NAB-Business-Survey.pdf", "NAB-Monthly-Business-Survey.pdf"]

def candidates(y, m):
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    fmt = dict(M=MONTHS[m - 1], m=MONTHS[m - 1].lower(), y=y, mm=f"{m:02d}")
    for fy, fm in ((ny, nm), (y, m)):                        # reports are usually filed under the NEXT month's upload folder
        for n in NAMES:
            yield f"{HOST}/{fy}/{fm:02d}/" + n.format(**fmt)

def names_the_month(text, y, m):
    t = " ".join(text.split()).lower()
    return MONTHS[m - 1].lower() in t and str(y) in t and ("business conditions" in t or "business confidence" in t)

def months(a, b):
    y, m = int(a[:4]), int(a[5:7]); ey, em = int(b[:4]), int(b[5:7])
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="a", default="2014-01"); ap.add_argument("--to", dest="b", required=True)
    ap.add_argument("--out", default="nab_pdfs"); ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0 (Snowgum Financial Services internal research)"
    got, missing = [], []
    for i, (y, m) in enumerate(months(a.a, a.b)):
        if i % a.every: continue
        dest = os.path.join(a.out, f"nab_{y}-{m:02d}.pdf")
        if os.path.exists(dest): got.append((y, m)); continue
        ok = False
        for url in candidates(y, m):
            try: r = s.get(url, timeout=30)
            except requests.RequestException: continue
            if r.status_code != 200 or r.content[:4] != b"%PDF": continue
            try: text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(r.content)).pages[:3])
            except Exception: continue
            if names_the_month(text, y, m):
                open(dest, "wb").write(r.content); got.append((y, m)); ok = True; print(f"{y}-{m:02d}  OK   {url}"); break
            time.sleep(0.2)
        if not ok: missing.append((y, m)); print(f"{y}-{m:02d}  MISSING")
    print(f"\nsaved {len(got)} PDFs to {a.out}; missing {len(missing)}: " + ", ".join(f"{y}-{m:02d}" for y, m in missing))
    print("Send me this printout. Then move the PDFs into the private repo's inbox/ folder.")

if __name__ == "__main__":
    sys.exit(main())
