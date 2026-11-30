"""Loads and validates the pre-specified nowcast inputs. Writes a human-readable report. Feeds no model by itself."""
import calendar, io, pathlib, sys
import numpy as np, pandas as pd, yaml
from . import abs_api, rba

MIN_Q_HISTORY = 40   # quarters of transformed history needed before a series can enter a backtest

def transform(s, how):
    if how == "dlog":
        if (s <= 0).any():
            raise ValueError("dlog needs strictly positive values")
        return (100 * np.log(s).diff()).dropna()
    if how == "diff":
        return s.diff().dropna()
    if how == "level":
        return s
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
            s, ident = raw, ident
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

def report(rows, today):
    L = ["NOWCAST INPUT VALIDATION (discovery and data-quality report; nothing here feeds a model yet)", f"generated {today.date()}", ""]
    ok = 0
    for name, ident, raw, s, spec, err in rows:
        L.append(f"== {name}")
        if err:
            L.append(f"   FAILED: {err}"); L.append(""); continue
        full = pd.period_range(s.index[0], s.index[-1], freq=spec["freq"])
        gaps = len(full) - len(s)
        last = s.index[-1]; age = (today - last.to_timestamp(how="end")).days
        qh = len(s) / (3 if spec["freq"] == "M" else 1) / (1 if spec["freq"] == "Q" else 1)
        usable = qh >= MIN_Q_HISTORY and gaps == 0
        ok += usable
        L += [f"   identity: {ident}", f"   source frequency {spec['freq']}, transform {spec['transform']}, publication lag {spec['lag_days']} days (lag_verified: false)",
              f"   transformed history {s.index[0]} to {s.index[-1]}: {len(s)} obs (~{qh:.0f} quarters), gaps {gaps}, latest is {age} days old",
              f"   transformed range {s.min():.2f} to {s.max():.2f}, mean {s.mean():.2f}, sd {s.std():.2f}",
              f"   latest values: " + ", ".join(f"{p} {v:.2f}" for p, v in s.tail(4).items()),
              f"   {'USABLE in a backtest' if usable else 'NOT USABLE YET: ' + ('history under %d quarters' % MIN_Q_HISTORY if qh < MIN_Q_HISTORY else '') + (' gaps' if gaps else '')}", ""]
    L.insert(2, f"{ok} of {len(rows)} inputs usable in a backtest")
    return "\n".join(L)

def main(path="docs/data/nowcast_inputs_report.txt", cfg_path="config/nowcast_inputs.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    panel, specs, rows, today = load(cfg)
    text = report(rows, today)
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); print(text)

if __name__ == "__main__":
    main()
