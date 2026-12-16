"""Decides whether a scheduled run of the private blended estimate is needed. Standard library only, so it runs before anything is installed.

  morning run and manual runs                  always
  weekdays 11:45 am (after the ABS releases)   always
  weekdays 2:45 pm                             only on the day before a GDP release, as a second chance to catch that day's figures
  after a survey collection                    only if it changed the survey store, or on the day before a GDP release
All times are Sydney times. GitHub starts scheduled runs late (45 to 130 minutes has been usual), never early.
    python pipeline/when.py --event E --schedule S --calendar config/release_calendar.yaml [--store-changed yes|no]"""
import argparse, datetime as dt, re, sys
from zoneinfo import ZoneInfo

SYDNEY = ZoneInfo("Australia/Sydney")
AFTERNOON = "45 14 * * 1-5"

def gdp_dates(text):
    """Release dates in the gdp: block of config/release_calendar.yaml."""
    out, on = [], False
    for line in text.splitlines():
        if re.match(r"\S", line) and not line.startswith("#"): on = line.startswith("gdp:")
        m = re.match(r'\s+"?\d{4}Q[1-4]"?:\s*(\d{4}-\d\d-\d\d)', line)
        if on and m: out.append(dt.date.fromisoformat(m.group(1)))
    return out

def day_before_gdp(today, text): return today + dt.timedelta(days=1) in gdp_dates(text)

def needed(event, schedule, today, text, store_changed=False):
    eve = day_before_gdp(today, text)
    if event == "workflow_run":
        return (True, "day before a GDP release") if eve else (True, "the survey store changed") if store_changed else (False, "no new survey figures")
    if event == "schedule" and schedule == AFTERNOON:
        return (True, "day before a GDP release") if eve else (False, "no GDP release tomorrow")
    return True, "regular run"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--event", required=True); ap.add_argument("--schedule", default=""); ap.add_argument("--calendar", required=True); ap.add_argument("--store-changed", default="no")
    a = ap.parse_args(); go, why = needed(a.event, a.schedule, dt.datetime.now(SYDNEY).date(), open(a.calendar).read(), a.store_changed == "yes")
    print("run=" + ("true" if go else "false")); print(why, file=sys.stderr)
