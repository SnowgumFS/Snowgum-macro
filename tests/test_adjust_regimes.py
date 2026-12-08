import numpy as np, pandas as pd
from pipeline import adjust_regimes as AR, adjustment as AJ

def _q(n, start="2000Q1"):
    return pd.period_range(start, periods=n, freq="Q")

def test_linear_rule_matches_production_beta():
    rng = np.random.default_rng(0)
    idx = _q(60)
    D = pd.Series(rng.normal(size=60), index=idx)
    err = pd.Series(0.2 * D.values + rng.normal(scale=0.3, size=60), index=idx)
    past = list(idx[:40])
    c = AR.fit(AR.features(D), err, past, ("D",))
    assert abs(c["D"] - AJ.beta_at(D, err, past)) < 1e-12

def test_no_look_ahead():
    rng = np.random.default_rng(1)
    idx = _q(60)
    D = pd.Series(rng.normal(size=60), index=idx)
    err = pd.Series(rng.normal(size=60), index=idx)
    F = AR.features(D)
    past = list(idx[:30])
    c1 = AR.fit(F, err, past, ("D", "tail10"))
    err2 = err.copy(); err2.iloc[30:] = 99.0
    assert AR.fit(F, err2, past, ("D", "tail10")) == c1

def test_imposed_rule_is_linear_inside_knot_and_continuous():
    idx = _q(3)
    F = AR.features(pd.Series([0.5, 1.0, 1.5], index=idx))
    coef = {"D": 0.2}
    r = AR.RULES["imposed_x2"]
    assert abs(AR.adjust(F.iloc[0], coef, r) - 0.1) < 1e-12
    assert abs(AR.adjust(F.iloc[1], coef, r) - 0.2) < 1e-12           # at the knot: no jump
    assert abs(AR.adjust(F.iloc[2], coef, r) - (0.3 + 0.1)) < 1e-12    # beyond it: slope doubles

def test_tail_slope_never_negative():
    idx = _q(40)
    D = pd.Series(np.linspace(-3, 3, 40), index=idx)
    err = pd.Series(np.where(D.abs() > 1, 0.0, 0.3 * D), index=idx)    # tails carry no information
    c = AR.fit(AR.features(D), err, list(idx), ("D", "tail10"))
    assert c["D"] >= 0 and c["D"] + c["tail10"] >= -1e-12

def test_cap_applies():
    F = AR.features(pd.Series([3.0], index=_q(1)))
    assert AR.adjust(F.iloc[0], {"D": 1.0}, AR.RULES["linear_cap03"]) == 0.3
