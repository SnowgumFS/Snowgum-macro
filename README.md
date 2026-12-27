# Snowgum macro dashboard

The code, public data and page behind the Snowgum macro dashboard at https://www.snowgumfs.com/macro-dashboard (a public page). Scheduled
jobs pull official ABS and RBA data, check it, run the models and write `docs/data/dashboard.json`, which the page reads.

**Anything merged to `main` runs in the next refresh.** Data and wording reach the live page within minutes. The page DESIGN does not: the site
shows the approved version named in `web/embed.js` (see `docs/INSTALL_SQUARESPACE.md`).

## What the page shows
| Card | Model | Code |
|---|---|---|
| GDP nowcast | Previous (until the ABS publishes it), current and next quarter. The model for each is the one with the lowest past error (a quarter that has ended keeps its model unless another is clearly better), shown beside a simple trend | `gdp_live.py`, `nowcast.py`, `nowcast_run.py`, `adjustment.py` |
| Chance of a fall in GDP | Logistic odds from the survey index, re-scored at every run and withdrawn if they stop beating the long-run average | `risk.py` |
| GDP by part of spending | A bridge for each part of spending, inside the GDP technical notes | `component_model.py`, `components.py` |
| Taylor Rule rate | Rule of thumb over the RBA's range for the neutral rate, with a full grid of assumptions | `models.py`, `plain.py` |
| Core inflation trend | Trend in the quarterly trimmed mean, with 3- and 6-month momentum | `inflation_trend.py` |
| Australian Sahm rule | Standard reading, and a threshold calibrated on Australian history | `models.py` |

The plain-English sentences are written by rule from the same numbers (`plain.py`). `inflation_mct.py` (sector-by-sector trend) is built but not shown.

## When it runs (Sydney time)
| Job | Repository | When |
|---|---|---|
| `gdp-blended` | private | 7:43 am (6:43 am in winter); weekdays 11:45 am; after a survey collection that brought in something new; and 2:45 pm on the day before a GDP release |
| `daily-macro-refresh` | public | 8:30 am (7:30 am in winter); weekdays 11:45 am and 2:45 pm; and whenever `gdp-blended` publishes |
| `release-watch` | both | On jobs, inflation, GDP and Reserve Bank days only: starts about two hours early, waits for the figure, then starts the refresh within a minute or two |
| `tests` | public | Full suite on every pull request, every change to code or settings, and Monday morning |
| `collect-surveys` | private | 1:40 pm (12:40 pm in winter) |
| `nowcast-backtest`, `nowcast-private` | public, private | Monday morning |
| `watchdog` | private | 10:30 am daily and 5:15 pm on weekdays |

**GitHub starts scheduled jobs late.** Over 30 Nov to 16 Dec 2026 the delay was 38 to 130 minutes, typically a little over an hour. An
11:45 am refresh will therefore usually land between 12:30 and 2 pm. That is why `release-watch` exists; the fixed times are its backup.

## Safeguards
1. Every series must match its pinned identity (`config/pinned.json`) and pass checks for gaps, duplicates, ranges, freshness and revisions
   (`verify.py`). The Sahm code is checked against the Fed's published US series. If that US site cannot be read, the last
   comparison that passed stands while the Sahm code is unchanged, and is flagged after 30 days. If a critical check fails, nothing is published and the last good file stays.
2. Tests run before every refresh: the short set (`tests/conftest.py` lists it and says why it is safe) if the full suite has already passed on the
   same code, otherwise the full suite. Library versions are fixed in `constraints.txt`.
3. A dated copy of each raw file is kept whenever it changes (`archive/`).
4. `watchdog.py` raises an alert for failed or missing runs, stale data, a release we missed, wrong calendar dates and an expiring token.
5. The odds of a fall must keep passing their own test (Brier score better than the benchmark in real time and with five-year blocks held out, area under the curve
   of at least 0.70 held out). If they fail, the page drops them by itself.
6. Survey values stay in the private repository. Only an allow-list of results can be published (`gdp_live.sanitize`). Never put a survey
   value, or anything it could be worked out from, in this repository, including tests, commit messages and logs.

## Track record
- `archive/gdp_official/`: the official estimate before each GDP release, one file per quarter. It is the last one made on the day before the
  release, after that day's 11:30 am figures, and is settled against the first ABS figure and never changed (`official.py`).
- September quarter 2026 is listed for the record (estimate 0.35, ABS 0.3). It came from an earlier method and was picked after the release from
  nine test estimates, so it is not counted in the averages.
- `docs/data/estimate_history.json`: the last estimate the page showed each day (`history.py`).
- `docs/data/nowcast_backtest.json`: weekly out-of-sample test of every model against trend.

## Second GDP method (trial, not shown on the page)
`gdp_method2.py`, `gdp_trial.py`, `gdp_realtime.py` and `official_contrib.py` test a larger survey weight and building GDP from its parts. The trial
runs each day and records privately. It will be judged at the GDP release of 3 March 2027 and does not replace the headline without approval.

## Methods page and downloads
`docs/METHODS.md` and `docs/data/csv/` are rewritten at every refresh from the published file (`downloads.py`). Do not edit them.

## Which model estimates a quarter that has ended
`CONTINUITY` in `gdp_live.py` is on (owner's decision, 27 December 2026). The model that tracked a quarter stays until the ABS publishes it, unless another
is better by more than luck (Diebold-Mariano p below 0.10, re-tested at every run). Without it the December 2026 quarter would have moved from 0.22% to 0.39% on
1 January 2027 with no news (rehearsal of 22 December). To go back, set it to `False`.

## Files kept by hand
| File | When to update |
|---|---|
| `config/rba_statements.yaml` | Optional. Without an entry the card links to the Bank's own statement, found automatically; an entry adds a few of our words |
| `config/release_calendar.yaml` | ABS dates update themselves at each refresh (`release_dates.update`). By hand only: Reserve Bank dates for 2028 |
| `config/comparisons.yaml` | When another forecaster publishes; expired entries disappear by themselves (RBA: 9 February 2027) |
| `config/assumptions.yaml` | When a better source is found. Each entry has a source and a verified flag; the Okun coefficient is not yet verified for Australia |
| Flash PMI row in the private `inbox/` | Monthly |

## Commands
    pip install -r requirements.txt
    pytest -q                              # tests (no network needed)
    python -m pipeline.build               # full refresh
    python -m pipeline.build --discover    # lists candidate series when an ABS label changes
    python tools/check_page.py             # page check at desktop, website and phone width before a design release (needs playwright)
    python tools/check_print.py            # the printout must fit on one page (needs playwright and pypdf)
    python -m pipeline.watchdog --dry-run  # prints alerts without raising them (the run checks need GITHUB_TOKEN and PUBLIC_REPO_TOKEN)
