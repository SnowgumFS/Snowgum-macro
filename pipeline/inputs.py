"""Loads and validates the pre-specified nowcast inputs. Writes a human-readable report. Feeds no model by itself."""
import calendar, io, pathlib, sys
import numpy as np, pandas as pd, yaml
from . import abs_api, rba

MIN_Q_HISTORY = 40   # quarters of transformed history needed before a series can enter a backtest (unless it sets its own min_quarters)

def transform(s, how):
    """Growth and change are computed on the full period range, so a missing period gives NaN for itself and the next
    period instead of a change that silently spans the gap."""
    s = s.reindex(pd.period_range(s.index[0], s.index[-1], freq=s.index.freq)) if hasattr(s.index, "freq") else s
    if how in ("dlog", "dlog_neg"):
        x = -s if how == "dlog_neg" else s
        if (x.dropna() <= 0).any():
            raise ValueError(f"{how} needs {'strictly negative' if how == 'dlog_neg' else 'strictly positive'} values")
        return (100 * np.log(x).diff()).dropna()
    if how == "diff":
        return s.diff().dropna()
    n = {"M": 12, "Q": 4}.get(getattr(s.index, "freqstr", "M")[0], 12)
    if how == "yoy":                     # year-ended growth: slow cyclical signal, and removes seasonality from unadjusted series
        if (s.dropna() <= 0).any(): raise ValueError("yoy needs strictly positive values")
        return (100 * (np.log(s) - np.log(s.shift(n)))).dropna()
    if how == "diff_yoy":                # change over the year (e.g. in the unemployment rate)
        return (s - s.shift(n)).dropna()
    if how == "level":
        return s.dropna()
    raise ValueError(f"unknown transform {how}")

def monthly_mean(s, today=None):
    """Monthly average of a daily series. The latest month is dropped unless it is finished (when `today` is given) and the
    series reaches its last days. A month still in progress is never treated as complete."""
    s = s.copy(); s.index = pd.to_datetime(s.index)
    m = s.groupby(s.index.to_period("M")).mean()
    last = s.index[-1]
    in_progress = today is not None and pd.Timestamp(today).to_period("M") <= last.to_period("M")
    if in_progress or last.day < calendar.monthrange(last.year, last.month)[1] - 4:
        m = m.iloc[:-1]
    return m

def fetch_rba(spec, today=None):
    parts = []
    for sid, title in spec["series"]:
        _, s, ident = rba.fetch_series(spec["url"], sid, title)
        parts.append((s, ident))
    if spec["op"] == "single":
        s = parts[0][0]
    elif spec["op"] == "diff_of_series":
        a, b = parts[0][0], parts[1][0]
        s = (a - b).dropna()
    else:
        raise ValueError(spec["op"])
    s = monthly_mean(s, today) if spec.get("freq", "D") != "M" else s.set_axis(pd.PeriodIndex(pd.to_datetime(s.index), freq="M"))
    return s, " MINUS ".join(i for _, i in parts)

def load(cfg, today=None):
    today = today or pd.Timestamp.today().normalize()
    panel, specs, rows, cache = {}, {}, [], {}
    for name, spec in cfg["abs"].items():
        try:
            # 'key' narrows the download with an SDMX key; very large flows (building approvals: 62,000 series) must use one
            ck = (spec["dataflow_id"], spec.get("key", "all"))
            if ck not in cache:
                cache[ck] = abs_api.fetch_csv(spec["dataflow_id"], ck[1], start="1970")[1]
            d = spec.get("deflate")
            raw, ident = abs_api.select_series(cache[ck], spec["match"], spec.get("exclude", []), d.get("source_freq", spec["freq"]) if d else spec["freq"])
            if d:
                dk = (d["dataflow_id"], d.get("key", "all"))
                if dk not in cache:
                    cache[dk] = abs_api.fetch_csv(d["dataflow_id"], dk[1], start="1970")[1]
                price = None; errs = []
                for m in [d["match"]] + d.get("fallback_matches", []):     # alternatives are tried in order; each must match exactly one series
                    try:
                        price, pid = abs_api.select_series(cache[dk], m, d.get("exclude", []), d["freq"]); break
                    except RuntimeError as e:
                        errs.append(str(e)[:1200])
                if price is None:
                    raise RuntimeError("deflator not found: " + " || ".join(errs))
                raw = deflate(raw, price, d.get("source_freq", spec["freq"]), d["freq"])
                ident = f"{ident} DEFLATED BY {pid}"
            s = raw
            panel[name] = transform(s, spec["transform"]); specs[name] = spec
            rows.append((name, ident, s, panel[name], spec, None))
        except Exception as e:
            rows.append((name, None, None, None, spec, str(e)[:2500]))
    for name, spec in cfg["rba"].items():
        try:
            s, ident = fetch_rba(spec, today)
            sp = {**spec, "freq": "M"}
            t = transform(s, spec["transform"])
            if not spec.get("validate_only"):          # validate_only inputs are checked and reported but never reach a model
                panel[name] = t; specs[name] = sp
            rows.append((name, ident, s, t, sp, None))
        except Exception as e:
            rows.append((name, None, None, None, spec, str(e)[:2500]))
    return panel, specs, rows, today

def deflate(nominal, price, nominal_freq, price_freq):
    """Volume proxy: a nominal series divided by a price index (index/100). A monthly nominal series deflated by a QUARTERLY index is
    first summed to whole quarters (a quarter appears only when all three months are published), so the result is quarterly."""
    if nominal_freq == "M" and price_freq == "Q":
        q = nominal.groupby(nominal.index.asfreq("Q"))
        nominal = q.sum()[q.count() == 3]
    p = price.reindex(nominal.index)
    out = (nominal / (p / 100.0)).dropna()
    if out.empty:
        raise RuntimeError("deflated series is empty: nominal and price index do not overlap")
    return out

MAX_AGE = {"M": 100, "Q": 160}      # days since the end of the latest period; beyond this a series is not live

def gap_periods(raw, freq):
    full = pd.period_range(raw.index[0], raw.index[-1], freq=freq)
    return [str(p) for p in full.difference(raw.index)]

def assess(raw, s, spec, today):
    """(usable, reasons, age_days) for one loaded input. Used by the report and by the nowcast run."""
    last = raw.index[-1]; age = (today - last.to_timestamp(how="end")).days
    qh = len(s) / (3 if spec["freq"] == "M" else 1)
    need = spec.get("min_quarters", MIN_Q_HISTORY)
    why = []
    if qh < need: why.append(f"history under {need} quarters")
    if age > MAX_AGE[spec["freq"]]: why.append(f"STALE: latest observation is {age} days old (limit {MAX_AGE[spec['freq']]}); series appears discontinued or not updating")
    if not spec.get("allow_gaps") and any(g >= str(last - 8) for g in gap_periods(raw, spec["freq"])): why.append("gap in the last 8 periods")
    return not why, why, age

def live_alternatives(rows, start, data, hint, limit=15):
    """Series in the same table that are still updating and whose title or description mentions `hint`."""
    meta = {r[0].strip(): r for r in rows[:start] if r and r[0].strip()}
    titles, descs, units, ids = meta.get("Title", []), meta.get("Description", []), meta.get("Units", []), meta.get("Series ID", [])
    out = []
    for j in range(1, len(ids)):
        txt = ((titles[j] if j < len(titles) else "") + " " + (descs[j] if j < len(descs) else "")).lower()
        if hint.lower() not in txt: continue
        live = [r[0] for r in data if len(r) > j and r[j].strip() not in ("", "n/a")]
        if live and live[-1] == data[-1][0]:
            out.append(f"{ids[j].strip()} = {titles[j].strip()} [{units[j].strip() if j < len(units) else ''}] last {live[-1]}")
    return out[:limit]

def rba_diagnostic(url, series_id, hint="credit"):
    """For a stale RBA series: what the table itself says about its last dates (helps tell 'discontinued' from 'parse problem')."""
    import csv as _csv
    from .http import get
    rows = list(_csv.reader(io.StringIO(get(url).content.decode("utf-8-sig", errors="replace"))))
    ids = next(r for r in rows if r and r[0].strip() == "Series ID"); j = [c.strip() for c in ids].index(series_id)
    start = rows.index(ids) + 1
    data = [r for r in rows[start:] if r and r[0].strip()]
    nonempty = [r for r in data if len(r) > j and r[j].strip() not in ("", "n/a")]
    meta = {r[0].strip(): r[j].strip() for r in rows[:start] if r and len(r) > j and r[0].strip() in ("Title", "Description", "Frequency", "Units", "Source", "Publication date", "Series ID")}
    alt = live_alternatives(rows, start, data, hint)
    return (f"   TABLE DIAGNOSTIC for {series_id}: table's last row date {data[-1][0]}; this series' last non-empty value {nonempty[-1][0]} = {nonempty[-1][j]}; "
            f"table has {len(data)} rows; column metadata {meta}\n"
            f"   STILL-UPDATING series in this table mentioning '{hint}' ({len(alt)} shown): " + "; ".join(alt))

def extreme_latest(s, z=3.0):
    """A note when the newest value is the largest or smallest in the whole history, or beyond z standard deviations.
    It does not exclude anything: it tells a human to check for a partial period, revision or genuine shock."""
    if len(s) < 20 or not s.std(): return ""
    v, zz = s.iloc[-1], (s.iloc[-1] - s.mean()) / s.std()
    if v == s.max() and len(s) > 1: return f"latest value {v:.2f} is the HIGHEST in the whole history ({zz:+.1f} sd); check it is a complete, unrevised period before relying on it"
    if v == s.min(): return f"latest value {v:.2f} is the LOWEST in the whole history ({zz:+.1f} sd); check it is a complete, unrevised period before relying on it"
    if abs(zz) > z: return f"latest value {v:.2f} is {zz:+.1f} sd from the mean; check it before relying on it"
    return ""

def report(rows, today):
    L = ["NOWCAST INPUT VALIDATION (discovery and data-quality report; nothing here feeds a model yet)", f"generated {today.date()}", ""]
    ok = 0
    for name, ident, raw, s, spec, err in rows:
        L.append(f"== {name}")
        if err:
            L.append(f"   FAILED: {err}"); L.append(""); continue
        gaps = gap_periods(raw, spec["freq"])
        usable, why, age = assess(raw, s, spec, today)
        qh = len(s) / (3 if spec["freq"] == "M" else 1)
        ok += usable
        L += [f"   identity: {ident}", f"   source frequency {spec['freq']}, transform {spec['transform']}, publication lag {spec['lag_days']} days (lag_verified: false)",
              f"   raw history {raw.index[0]} to {raw.index[-1]}; transformed {len(s)} obs (~{qh:.0f} quarters); latest is {age} days old",
              f"   missing periods in the raw series: {len(gaps)}" + (f" ({', '.join(gaps[:12])}{' ...' if len(gaps) > 12 else ''})" if gaps else ""),
              f"   transformed range {s.min():.2f} to {s.max():.2f}, mean {s.mean():.2f}, sd {s.std():.2f}",
              f"   latest values: " + ", ".join(f"{p} {v:.2f}" for p, v in s.tail(4).items()),
              f"   {'USABLE in a backtest and live' if usable else 'NOT USABLE: ' + '; '.join(why)}", ""]
        edge = extreme_latest(s)
        if edge: L.insert(len(L) - 1, f"   WATCH: {edge}")
        if spec.get("note"): L.insert(len(L) - 1, f"   NOTE: {spec['note']}")
        if not usable and spec.get("url") and any("STALE" in w for w in why):
            try:
                L.insert(len(L) - 1, rba_diagnostic(spec["url"], spec["series"][0][0]))
            except Exception as e:
                L.insert(len(L) - 1, f"   (table diagnostic failed: {str(e)[:120]})")
    L.insert(2, f"{ok} of {len(rows)} inputs usable")
    return "\n".join(L)

def main(path="docs/data/nowcast_inputs_report.txt", cfg_path="config/nowcast_inputs.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    panel, specs, rows, today = load(cfg)
    text = report(rows, today)
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); print(text)

if __name__ == "__main__":
    main()
