import numpy as np, pandas as pd
from pipeline import adjust_contrib as AC, adjustment as AJ

def test_contributions_sum_to_production_adjustment():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1995Q1", "2026Q4", freq="Q")
    X = pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=["a", "b", "c", "d"])
    X.loc[idx[-1], "d"] = np.nan                                   # an input not reporting this quarter
    cfg = {"indicators": {"a": {"sign": 1, "group": "g1"}, "b": {"sign": -1, "group": "g1"}, "c": {"sign": 1, "group": "g2"},
                          "d": {"sign": 1, "group": "g3"}}, "cap": 5.0, "shrink_k": 10, "min_past": 12, "min_fit": 16, "min_groups": 2}
    D, _ = AJ.diffusion(X, cfg, (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q")))
    err = pd.Series(0.3 * D.values + rng.normal(scale=0.2, size=len(idx)), index=idx).iloc[:-1]
    t = idx[-1]
    c = AC.contributions(X, t, err, cfg)
    prod = AJ.live(None, 0.0, X, err, t, cfg, (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q")))
    assert abs(sum(r["contribution"] for r in c["inputs"]) - prod["adj"]) < 1e-3
    assert c["not_reporting"] == ["d"] and c["groups_reporting"] == 2
    assert AC.source("nab_trading") == "NAB" and AC.source("hours_worked") == "ABS/RBA hard data"
