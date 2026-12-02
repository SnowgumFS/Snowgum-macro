# Snowgum macro pipeline (Phase 1)

Daily job that pulls official ABS and RBA data, verifies it, runs the models and writes
`docs/data/dashboard.json`, which the dashboard page reads.

## What it does
1. Fetches ABS (Data API, free, no key) and RBA (statistical-table CSV) series, selected by label terms in `config/series.yaml`.
2. Archives a dated copy of each raw file whenever it changes (`archive/`). This builds a genuine real-time vintage record.
3. Runs integrity checks (`pipeline/verify.py`): series identity pinned, no gaps or duplicates, value ranges, freshness,
   revision size against the previous snapshot, and the Sahm code reproduced against the Fed's published US series (FRED).
4. Runs the Taylor Rule inputs, the Australian Sahm rule, trigger levels and the threshold calibration (`pipeline/models.py`).
5. Writes the JSON only if every critical check passes. Otherwise the job fails and the last good file stays live.

## Commands
    pip install -r requirements.txt
    pytest -q                              # model verification tests (no network needed)
    python -m pipeline.build --discover    # FIRST RUN: lists candidate ABS flows and series so label terms can be tightened
    python -m pipeline.build               # full daily build

## First run
Series are matched by label terms, not by guessed codes, so the first live run may stop with a message such as
"matched 3 series (need exactly 1)". The message lists the candidates. Tighten `match` / `exclude` in `config/series.yaml`
(or set `dataflow_id`) and rerun. After a successful run, resolved identities are pinned in `config/pinned.json`.

## Assumptions
`config/assumptions.yaml` holds judgements (NAIRU, r*, Okun coefficient, inflation target) with a source and a verified flag.
Entries marked `verified: false` must be replaced with a cited primary source.

## GDP nowcast
- Weekly (`nowcast-backtest`, Sunday night UTC): full out-of-sample backtest of every model and benchmark; writes
  `docs/data/nowcast_backtest.json` (per-quarter results and scores against the trend benchmark) and the report.
- Daily (`daily-macro-refresh`, inside `pipeline.build`): `pipeline/gdp_live.py` picks the headline model per horizon by a fixed rule
  (lowest out-of-sample RMSE, pandemic quarters excluded), runs it on data published by today for the calendar's previous (until the
  ABS publishes it), current and next quarters, shows the trend benchmark beside it, and records the day's estimates in
  `archive/gdp_daily/` so the last estimate before each GDP release can be scored. A failure here never blocks the other indicators.
- Public inputs only. Survey values (NAB, Westpac-MI, Flash PMI) live in the private repository; its `nowcast-private` workflow
  produces an internal report.
- Diagnostics: `regime-test` (do indicators help at turning points), `check-components` (expenditure components add to GDP).

## Not yet included
Component (expenditure-side) GDP model, and the core inflation trend model.
