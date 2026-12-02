"""Fetching with retries, provenance and a change-only vintage archive."""
import datetime as dt, gzip, hashlib, pathlib, time
import requests

UA = {"User-Agent": "SnowgumMacro/1.0 (contact@snowgumfs.com)"}

def get(url, headers=None, retries=4, timeout=180):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers={**UA, **(headers or {})}, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (400, 404):          # a missing series or bad key will not appear on retry: fail at once
                break
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 ** (i + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url} ({last})")

def provenance(url, content: bytes):
    return {"url": url, "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}

def archive(name, content: bytes, root="archive"):
    """Save a dated copy only when the content changed. This builds the real-time vintage record."""
    d = pathlib.Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(content).hexdigest()
    last = d / "last.sha"
    if last.exists() and last.read_text().strip() == sha:
        return False
    (d / f"{dt.date.today().isoformat()}.csv.gz").write_bytes(gzip.compress(content))
    last.write_text(sha)
    return True
