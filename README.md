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

## Not yet included
GDP nowcast models, Flash PMI / NAB / Westpac ingestion, and the core inflation trend model (later phases).
