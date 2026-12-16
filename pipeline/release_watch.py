"""On a release day, waits for the official figure and says the moment it is out, so the refresh can start within a minute or two instead of
whenever GitHub gets round to a scheduled run (38 to 130 minutes late in December 2026).

A scheduled job is started well before the release. It sleeps until a minute after the official time, then asks the publisher once a minute
whether the new period has appeared: the ABS Data API for jobs, inflation and GDP, and the RBA's table of decisions for the cash rate. It stops after
LIMIT minutes. It changes nothing itself: the workflow starts the ordinary refresh when it reports found=true. The ordinary schedules stay as the backup.
    python -m pipeline.release_watch --kinds labour_force,cpi,gdp"""
import argparse, os, time
import pandas as pd, yaml
from . import abs_api, plain, rba

TZ, LIMIT, EVERY = "Australia/Sydney", 45, 60
CLOCK = {"labour_force": (11, 30), "cpi": (11, 30), "gdp": (11, 30), "rba_decisions": (14, 30)}
SERIES = {"labour_force": "unemployment_rate", "cpi": "trimmed_mean_annual", "gdp": "gdp_qoq"}

def due(cal, day, kinds):
    """[(kind, what to wait for, official time)] for one date."""
    day = pd.Timestamp(day).tz_localize(None).normalize(); out = []
    for k in kinds:
        h, m = CLOCK[k]; at = (day + pd.Timedelta(hours=h, minutes=m)).tz_localize(TZ)
        if k == "rba_decisions": out += [(k, str((day + pd.Timedelta(days=1)).date()), at) for d in cal.get(k) or [] if pd.Timestamp(d) == day]
        else: out += [(k, str(p), at) for p, d in (cal.get(k) or {}).items() if pd.Timestamp(d) == day]
    return out

def is_out(kind, want, cfg):
    """Has the publisher released it? One small request. Any error counts as 'not yet' and is tried again a minute later."""
    try:
        if kind == "rba_decisions":
            rows = rba.decisions(rba.get(rba.CASH_PAGE, retries=1, timeout=30).text); return bool(rows) and rows[0][0] >= pd.Timestamp(want)
        s = cfg["abs"][SERIES[kind]]; start = str(pd.Timestamp.now().year - 1)
        raw = abs_api.get(f"{abs_api.BASE}/data/{s['dataflow_id']}/{s.get('key') or 'all'}?startPeriod={start}", {"Accept": "application/vnd.sdmx.data+csv;labels=both"}, retries=1, timeout=45).content
        x, _ = abs_api.select_series(raw, s["match"], s["exclude"], s["freq"]); return x.index[-1] >= pd.Period(want, s["freq"])
    except Exception as e:
        print("  not readable yet:", type(e).__name__, str(e)[:120]); return False

def watch(todo, cfg, now=lambda: pd.Timestamp.now(tz=TZ), sleep=time.sleep, check=is_out, limit=LIMIT):
    """Waits for each release in todo. Returns [(kind, period, time it was first seen or None)]."""
    if not todo: return []
    at = max(t for _, _, t in todo); start = at + pd.Timedelta(minutes=1); end = at + pd.Timedelta(minutes=limit)
    wait = (start - now()).total_seconds()
    if wait > 0: print(f"waiting {wait / 60:.0f} minutes, until {start:%H:%M}", flush=True); sleep(wait)
    seen, n = {}, 0
    while True:
        n += 1
        for k, p, _ in todo:
            if k not in seen and check(k, p, cfg): seen[k] = now(); print(f"{k} {p} seen at {seen[k]:%H:%M:%S} (check {n})", flush=True)
        if len(seen) == len(todo) or now() >= end: break
        sleep(EVERY)
    return [(k, p, seen.get(k)) for k, p, _ in todo]

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--kinds", required=True); ap.add_argument("--now", action="store_true", help="check once without waiting, for a test"); a = ap.parse_args(argv)
    cal, cfg = yaml.safe_load(open(plain.CALENDAR)), yaml.safe_load(open("config/series.yaml")); t = pd.Timestamp.now(tz=TZ); todo = due(cal, t, a.kinds.split(","))
    print("due today:", [(k, p, f"{at:%H:%M}") for k, p, at in todo] or "nothing")
    got = [(k, p, t if is_out(k, p, cfg) else None) for k, p, _ in todo] if a.now else watch(todo, cfg)
    found = any(s is not None for _, _, s in got)
    for k, p, s in got:
        if s is None and not a.now: print(f"::warning::{k} {p} had not appeared when the watch ended; the ordinary schedule will pick it up")
    if os.environ.get("GITHUB_OUTPUT"): open(os.environ["GITHUB_OUTPUT"], "a").write(f"found={'true' if found else 'false'}\n")
    return got

if __name__ == "__main__": main()
