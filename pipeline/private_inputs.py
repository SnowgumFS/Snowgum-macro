"""Nowcast inputs that come from the PRIVATE survey store (S&P Global Flash PMI, NAB confidence and forward orders). The public repository holds only this
loader and config/private_inputs.yaml (names, lags, groups, history rules: no values). The values live in the private repository, and a run that
uses them must write its outputs to the private repository too (see private_repo_template/.github/workflows/nowcast-private.yml)."""
import pandas as pd, yaml
from . import inputs, surveys as S

def load(cfg_path, store_path, today=None):
    """-> (panel, specs, rows) in the same shapes inputs.load returns. A series is the FIRST PRINT of each month (what a forecaster actually had)."""
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))["store_inputs"]
    df = S.load(store_path)
    panel, specs, rows = {}, {}, []
    for name, spec in cfg.items():
        try:
            s = S.series(df, spec["survey"], spec["field"], basis="first")
            ident = f"{spec['survey']}:{spec['field']}"
            fb = spec.get("fallback_field")
            if fb:        # a FINAL value stands in only for a month with no flash value; the report says how many were used
                f = S.series(df, spec["survey"], fb, basis="first")
                add = f[~f.index.isin(s.index)]
                if len(add): ident += f" (+{len(add)} months from {fb})"
                s = pd.concat([s, add]).sort_index()
            if spec.get("fill_from_best"):   # diffusion-only inputs: a month with no first print takes the value printed in a later report
                b = S.series(df, spec["survey"], spec["field"], basis="best")
                add = b[~b.index.isin(s.index)]
                if len(add): ident += f" (+{len(add)} months from later reports)"
                s = pd.concat([s, add]).sort_index()
            if s.empty: raise ValueError("no values in the store for this input")
            s.index = pd.PeriodIndex(s.index, freq="M")
            sp = {**spec, "freq": "M"}
            t = inputs.transform(s, spec["transform"])
            panel[name], specs[name] = t, sp
            rows.append((name, ident, s, t, sp, None))
        except Exception as e:
            rows.append((name, None, None, None, spec, str(e)[:500]))
    return panel, specs, rows
