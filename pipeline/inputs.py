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
    if how == "level":
        return s.dropna()
    raise ValueError(f"unknown transform {how}")

def monthly_mean(s):
    """Monthly average of a daily series. The latest month is dropped unless the series reaches its last days."""
    s = s.copy(); s.index = pd.to_datetime(s.index)
    m = s.groupby(s.index.to_period("M")).mean()
    last = s.index[-1]
    if last.day < calendar.monthrange(last.year, last.month)[1] - 4:
        m = m.iloc[:-1]
    return m

def fetch_rba(spec):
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
    s = monthly_mean(s) if spec.get("freq", "D") != "M" else s.set_axis(pd.PeriodIndex(pd.to_datetime(s.index), freq="M"))
    return s, " MINUS ".join(i for _, i in parts)

def load(cfg, today=None):
    today = today or pd.Timestamp.today().normalize()
    panel, specs, rows, cache = {}, {}, [], {}
    for name, spec in cfg["abs"].items():
        try:
            if spec["dataflow_id"] not in cache:
                cache[spec["dataflow_id"]] = abs_api.fetch_csv(spec["dataflow_id"], "all", start="1970")[1]
            raw, ident = abs_api.select_series(cache[spec["dataflow_id"]], spec["match"], spec.get("exclude", []), spec["freq"])
            s = raw
            panel[name] = transform(s, spec["transform"]); specs[name] = spec
            rows.append((name, ident, s, panel[name], spec, None))
        except Exception as e:
            rows.append((name, None, None, None, spec, str(e)[:300]))
    for name, spec in cfg["rba"].items():
        try:
            s, ident = fetch_rba(spec)
            sp = {**spec, "freq": "M"}
            panel[name] = transform(s, spec["transform"]); specs[name] = sp
            rows.append((name, ident, s, panel[name], sp, None))
        except Exception as e:
            rows.append((name, None, None, None, spec, str(e)[:300]))
    return panel, specs, rows, today

MAX_AGE = {"M": 100, "Q": 160}      # days since the end of the latest period; beyond this a series is not live

def gap_periods(raw, freq):
    full = pd.period_range(raw.index[0], raw.index[-1], freq=freq)
    return [str(p) for p in full.difference(raw.index)]

def report(rows, today):
    L = ["NOWCAST INPUT VALIDATION (discovery and data-quality report; nothing here feeds a model yet)", f"generated {today.date()}", ""]
    ok = 0
    for name, ident, raw, s, spec, err in rows:
        L.append(f"== {name}")
        if err:
            L.append(f"   FAILED: {err}"); L.append(""); continue
        gaps = gap_periods(raw, spec["freq"])
        last = raw.index[-1]; age = (today - last.to_timestamp(how="end")).days
        qh = len(s) / (3 if spec["freq"] == "M" else 1)
        why = []
        if qh < MIN_Q_HISTORY: why.append(f"history under {MIN_Q_HISTORY} quarters" if "min_quarters" not in spec else None)
        if "min_quarters" in spec and qh < spec["min_quarters"]: why.append(f"history under its minimum of {spec['min_quarters']} quarters")
        if age > MAX_AGE[spec["freq"]]: why.append(f"STALE: latest observation is {age} days old (limit {MAX_AGE[spec['freq']]}); series appears discontinued or not updating")
        if any(g >= str(last - 8) for g in gaps): why.append("gap in the last 8 periods")
        why = [w for w in why if w]
        usable = not why
        ok += usable
        L += [f"   identity: {ident}", f"   source frequency {spec['freq']}, transform {spec['transform']}, publication lag {spec['lag_days']} days (lag_verified: false)",
              f"   raw history {raw.index[0]} to {raw.index[-1]}; transformed {len(s)} obs (~{qh:.0f} quarters); latest is {age} days old",
              f"   missing periods in the raw series: {len(gaps)}" + (f" ({', '.join(gaps[:12])}{' ...' if len(gaps) > 12 else ''})" if gaps else ""),
              f"   transformed range {s.min():.2f} to {s.max():.2f}, mean {s.mean():.2f}, sd {s.std():.2f}",
              f"   latest values: " + ", ".join(f"{p} {v:.2f}" for p, v in s.tail(4).items()),
              f"   {'USABLE in a backtest and live' if usable else 'NOT USABLE: ' + '; '.join(why)}", ""]
    L.insert(2, f"{ok} of {len(rows)} inputs usable")
    return "\n".join(L)

def main(path="docs/data/nowcast_inputs_report.txt", cfg_path="config/nowcast_inputs.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    panel, specs, rows, today = load(cfg)
    text = report(rows, today)
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); print(text)

if __name__ == "__main__":
    main()
