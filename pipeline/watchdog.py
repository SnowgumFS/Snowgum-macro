"""Watches the dashboard and raises one alert listing everything that needs attention. Runs in the PRIVATE repository (workflow: watchdog).

It looks for: a scheduled run that failed, was cut off or did not happen; figures on the page that are too old; an official release that is out but
not in our data; the blended estimate missing; failed integrity checks; a missing official pre-release GDP estimate; ABS dates that differ
from our calendar; the approved page design not loading; and PUBLIC_REPO_TOKEN close to expiry.

The alert is one GitHub issue in the private repository, assigned to the owner, which GitHub emails. The same issue is updated when the list
changes and closed when it is clear. No survey value is read here, so none can appear in an alert."""
import argparse, json, os, pathlib, re
import pandas as pd, yaml
from . import official

TZ = "Australia/Sydney"
PUBLIC, PRIVATE = "SnowgumFS/Snowgum-macro", "SnowgumFS/snowgum-macro-private"
# workflow file -> longest acceptable gap between successful scheduled runs, in hours (a day or a week, plus room for GitHub starting late)
SCHEDULES = {PUBLIC: {"daily.yml": 28, "nowcast-backtest.yml": 8 * 24, "tests.yml": 8 * 24, "release-watch.yml": 4 * 24},
             PRIVATE: {"gdp-blended.yml": 28, "collect-surveys.yml": 28, "nowcast-private.yml": 8 * 24, "release-watch.yml": 4 * 24}}
FIRST = {"tests.yml": "2026-12-22", "release-watch.yml": "2026-12-19"}      # schedules added on 17 December 2026: no 'never ran' alert before their first turn has passed
BAD = {"failure", "timed_out", "startup_failure", "action_required"}
RECENT = 26                     # hours looked back for failures (the watchdog runs at least once a day)
TOKEN_DAYS = (30, 14, 7, 3, 1)
TITLE, LABEL = "Dashboard alert: action needed", "dashboard-alert"

def P(key, text): return {"key": key, "text": text}

def check_runs(runs, now):
    """runs: {(repo, workflow): [run, ...]} newest first, scheduled runs only, as returned by the GitHub API."""
    out = []
    for repo, wf in ((r, w) for r, d in SCHEDULES.items() for w in d):
        name = f"{wf} in {repo.split('/')[1]}"; rs = runs.get((repo, wf))
        if rs is None: out.append(P(f"runs-unread:{wf}", f"The run history of {name} could not be read.")); continue
        t = lambda r: pd.Timestamp(r["created_at"]); good = [r for r in rs if r.get("conclusion") == "success"]
        for r in rs:
            if r.get("conclusion") in BAD and (now - t(r)).total_seconds() / 3600 <= RECENT:
                later = any(t(x) > t(r) for x in good)
                out.append(P(f"run:{r['id']}", f"A scheduled run of {name} failed at {t(r).tz_convert(TZ):%-d %b %H:%M}" + (" (a later run succeeded)" if later else "") + f": {r['html_url']}"))
        age = (now - t(good[0])).total_seconds() / 3600 if good else None
        if not good and now < pd.Timestamp(FIRST.get(wf, "2026-01-01"), tz=TZ): continue
        if age is None or age > SCHEDULES[repo][wf]: out.append(P(f"late:{wf}", f"{name} has had no successful scheduled run " + ("on record." if age is None else f"for {age / 24:.1f} days.")))
    return out

def check_data(d, blended, cal, now):
    """The published files: how old they are, and whether a release that is out has reached them."""
    out = []; local = now.tz_convert(TZ); today = local.tz_localize(None).normalize()
    made = pd.Timestamp(d["generated_at"]); made = made.tz_localize("UTC") if made.tzinfo is None else made
    if made.tz_convert(TZ).date() < local.date(): out.append(P("stale:page", f"The dashboard has not been refreshed today. Last refresh: {made.tz_convert(TZ):%-d %b %H:%M}."))
    if pd.Timestamp(blended["as_of"]).date() < local.date(): out.append(P("stale:blended", f"The blended GDP estimate is from {blended['as_of']}. After two days the page falls back to public data only."))
    if (d.get("gdp") or {}).get("status") != "ok": out.append(P("gdp", f"The GDP estimate is not available: {(d.get('gdp') or {}).get('reason', 'no reason given')}"))
    for c in d.get("checks", []):
        if not c["ok"]: out.append(P("check:" + c["check"], f"Integrity check failed: {c['check']}. {c['detail']}"))
    L = d["latest"]
    for kind, key, f, name in (("labour_force", "unemployment_rate", "M", "jobs"), ("cpi", "trimmed_mean_annual", "M", "inflation"), ("gdp", "gdp_qoq", "Q", "GDP")):
        due = [(pd.Period(str(p), f), pd.Timestamp(x)) for p, x in (cal.get(kind) or {}).items() if re.match(r"\d{4}", str(p))]
        late = [p for p, x in due if p > pd.Period(L[key]["period"], f) and (x + official.AT + pd.Timedelta(hours=5)).tz_localize(TZ) < now]
        if late: out.append(P(f"missing:{kind}:{max(late)}", f"The ABS {name} figures for {max(late)} are out, but the dashboard still shows {L[key]['period']}."))
    return out

def check_official(records, cal, now):
    """records: {quarter: record}. From 5 pm on the day before a GDP release until the release, the official estimate must be on file."""
    out = []
    for q in (cal.get("gdp") or {}):
        rel = official.release(cal, q); r = records.get(str(q))
        if rel.normalize() - pd.Timedelta(hours=7) <= now < rel and (r is None or r["made"] != "final"):
            out.append(P(f"official:{q}", f"GDP for {q} is released at 11:30 am on {rel:%-d %B} and no official estimate made after the previous day’s releases is saved. Run gdp-blended by hand now."))
    return out

def check_token(expiry, now, works=True):
    if not works: return [P("token:dead", "PUBLIC_REPO_TOKEN no longer works, so the blended estimate cannot be published. Renew it (steps in docs/INSTALL_SQUARESPACE.md).")]
    if expiry is None: return []
    days = (pd.Timestamp(expiry) - now).total_seconds() / 86400
    near = [t for t in TOKEN_DAYS if days <= t]
    return [P(f"token:{min(near)}", f"PUBLIC_REPO_TOKEN expires on {pd.Timestamp(expiry).tz_convert(TZ):%-d %B %Y} ({max(int(days), 0)} days away). Renew it (steps in docs/INSTALL_SQUARESPACE.md).")] if near else []

def plan(problems, issue):
    """What to do with the alert issue. issue: the open alert ({number, body}) or None. A new message goes out only when something new appears."""
    keys = sorted({p["key"] for p in problems}); mark = "<!-- keys " + json.dumps(keys) + " -->"
    body = "\n".join(["These need attention:", ""] + [f"- {p['text']}" for p in problems] + ["", "This list updates itself and closes when everything is clear.", "", mark])
    if issue is None: return {"do": "open", "body": body} if problems else {"do": "nothing"}
    if not problems: return {"do": "close", "comment": "Everything is clear again."}
    m = re.search(r"<!-- keys (\[.*?\]) -->", issue.get("body") or "", re.S); old = set(json.loads(m.group(1))) if m else set()
    new = [p for p in problems if p["key"] not in old]
    return {"do": "update", "body": body, "comment": "New since the last check:\n\n" + "\n".join(f"- {p['text']}" for p in new) if new else None}

# ---------- reading and writing (network) ----------
def api(path, token, method="GET", **kw):
    import requests
    return requests.request(method, "https://api.github.com/" + path, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, timeout=60, **kw)

def read_runs(token, other=""):
    out = {}
    for repo, d in SCHEDULES.items():
        for wf in d:
            r = api(f"repos/{repo}/actions/workflows/{wf}/runs?event=schedule&status=completed&per_page=15", token)
            if not r.ok and other and repo == PUBLIC: r = api(f"repos/{repo}/actions/workflows/{wf}/runs?event=schedule&status=completed&per_page=15", other)
            out[(repo, wf)] = r.json()["workflow_runs"] if r.ok else None
    return out

def read_token(token):
    """(expiry or None, works). GitHub states a fine-grained token's expiry in a response header."""
    r = api(f"repos/{PUBLIC}", token); h = r.headers.get("github-authentication-token-expiration")
    if not h: return None, r.status_code != 401
    t = pd.Timestamp(h.replace(" UTC", "+00:00")); return (t if t.tzinfo else t.tz_localize("UTC")), r.status_code != 401

def check_design(root):
    """The approved page design must be loadable from the release tag named in web/embed.js."""
    import requests
    tag = re.search(r'RELEASE\s*=\s*"([^"]+)"', (root / "web/embed.js").read_text()).group(1)
    try: ok = requests.get(f"https://raw.githubusercontent.com/{PUBLIC}/{tag}/docs/dashboard.html", timeout=60).ok
    except requests.RequestException: ok = False
    return [] if ok else [P("design", f"The approved page design ({tag}) could not be loaded from GitHub.")]

def act(p, issue, token, owner):
    base = f"repos/{PRIVATE}/issues"
    if p["do"] == "open":
        api(f"repos/{PRIVATE}/labels", token, "POST", json={"name": LABEL, "color": "b60205"})          # fails harmlessly if it exists
        api(base, token, "POST", json={"title": TITLE, "body": p["body"], "labels": [LABEL], "assignees": [owner]}).raise_for_status()
    elif p["do"] in ("update", "close"):
        n = f"{base}/{issue['number']}"
        if p.get("comment"): api(n + "/comments", token, "POST", json={"body": p["comment"]}).raise_for_status()
        api(n, token, "PATCH", json={"state": "closed"} if p["do"] == "close" else {"body": p["body"]}).raise_for_status()

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args(argv)
    root = pathlib.Path("."); now = pd.Timestamp.now(tz="UTC"); cal = yaml.safe_load((root / "config/release_calendar.yaml").read_text()); out = []
    gh, pub = os.environ.get("GITHUB_TOKEN", ""), os.environ.get("PUBLIC_REPO_TOKEN", "")
    def part(name, f):                        # one broken check is reported and never hides the others
        try: return f()
        except Exception as e: return [P("watchdog:" + name, f"The watchdog could not check {name}: {type(e).__name__}")]
    out += part("the published data", lambda: check_data(json.loads((root / "docs/data/dashboard.json").read_text()), json.loads((root / "docs/data/gdp_blended.json").read_text()), cal, now))
    out += part("the pre-release record", lambda: check_official({f.stem: json.loads(f.read_text()) for f in official.DIR.glob("*.json")}, cal, now))
    out += part("the scheduled runs", lambda: check_runs(read_runs(gh, pub), now))
    out += part("the token", lambda: check_token(*(lambda e, w: (e, now, w))(*read_token(pub))))
    out += part("the page design", lambda: check_design(root))
    def dates():
        from . import release_dates as D
        got = D.fetch(now.tz_convert(TZ).date())
        return [P("date:" + t, t) for t in D.differences(cal, got, now.tz_convert(TZ).date())] if got else [P("calendar", "The ABS release calendar could not be read.")]
    out += part("the ABS calendar", dates)
    for p in out: print("ALERT", p["text"])
    if not out: print("All clear.")
    if a.dry_run: return out
    r = api(f"repos/{PRIVATE}/issues?state=open&labels={LABEL}", gh); r.raise_for_status(); issue = next(iter(r.json()), None)
    act(plan(out, issue), issue, gh, PRIVATE.split("/")[0]); return out

if __name__ == "__main__":
    main()
