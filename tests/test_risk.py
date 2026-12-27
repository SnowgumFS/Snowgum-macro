"""Odds of a fall in GDP: the arithmetic, the self-check that withdraws them, and what may leave the private repository."""
import numpy as np, pandas as pd, pytest
from pipeline import risk as K, gdp_live as L, plain

def world(link=1.2, n=167, seed=3):
    """Quarters from 1985 in which a low index makes a fall more likely (link > 0) or tells nothing (link = 0)."""
    r = np.random.default_rng(seed); q = pd.period_range("1985Q1", periods=n, freq="Q"); D = pd.Series(r.normal(0, 0.8, n), index=q)
    p = 1 / (1 + np.exp(-(-3 - 2 * link * D))); return D, pd.Series(np.where(r.random(n) < p, -0.4, 0.6), index=q)

def test_a_useful_index_passes_and_a_useless_one_is_withdrawn():
    D, g = world(); r = K.record(D, g); assert r["ok"] and r["brier_skill"] > 0 and r["held_out"]["auc"] >= 0.7
    D, g = world(link=0); assert not K.record(D, g)["ok"]
    D, g = world(); assert not K.record(-D, g)["ok"]                       # an index that points the wrong way never earns odds

def test_the_replay_never_looks_ahead():
    D, g = world(); t = pd.Period("2008Q4", "Q"); a = {x[0]: x[1] for x in K.replay(K.joined(D, g), "now")}
    g2 = g.copy(); g2[g2.index >= t] = 0.6 - g2[g2.index >= t]; D2 = D.copy(); D2[D2.index > t] = 5.0
    b = {x[0]: x[1] for x in K.replay(K.joined(D2, g2), "now")}; assert a[t] == b[t]

def test_the_pandemic_is_left_out():
    D, g = world(); r = K.record(D, g); assert not [q for q, _, _ in r["rows"] if "2020Q1" <= q <= "2021Q4"]
    g2 = g.copy(); g2["2020Q2"] = -6.8; assert K.live_odds(D, g2[:-1], D.index[-1]) == K.live_odds(D, g[:-1], D.index[-1])

def test_odds_rise_as_the_index_falls_and_are_rounded_to_five():
    D, g = world(); t = D.index[-1]; got = []
    for d in (1.0, 0.0, -1.0, -2.0):
        x = D.copy(); x[t] = d; got.append(K.live_odds(x, g[:-1], t)["pct"])
    assert got == sorted(got) and got[0] < got[-1] and all(p % 5 == 0 and 5 <= p <= 95 for p in got)
    x = D.copy(); x[t] = np.nan; assert K.live_odds(x, g[:-1], t) is None

def test_the_groups_add_up():
    D, g = world(); r = K.record(D, g); assert sum(b["n"] for b in r["bins"]) == r["n"] == len(r["rows"]) and sum(b["falls"] for b in r["bins"]) == r["falls"]

def test_highest_since_needs_two_years():
    rows = [["2009Q1", 35, 0], ["2024Q1", 15, 0]]
    assert K.last_as_high(rows, 25, "2026Q4") == "2009Q1" and K.last_as_high(rows, 15, "2024Q4") is None and K.last_as_high(rows, 50, "2026Q4") is None

def test_neither_the_index_nor_a_survey_group_is_published():
    D, g = world(); x = {"target": "2026Q4", "point": 0.2, "fall_odds": {"pct": 25, "usual": 6, "since": None}, "drivers": {"trend": 0.45, "official": -0.05, "surveys": -0.18}, "adjustment": {"D": -1.234, "adj": -0.23, "beta": 0.17, "groups": {"pmi": -2.4, "business": -1.9}}}
    s = str(L.sanitize({"status": "ok", "horizons": {"now": x}, "turning": K.record(D, g), "vintage": {"fall_odds": 0.2461}}))
    for bad in ("1.234", "groups", "beta", "0.2461", "vintage", "-2.4"): assert bad not in s
    assert "fall_odds" in s and "'surveys': -0.18" in s and "brier_skill" in s

def test_drivers_add_up_and_never_isolate_one_publisher():
    a = {"D": -1.2, "beta": 0.18, "adj": -0.216, "groups": {"labour": -0.4, "housing_credit": -0.8, "business": -1.8, "pmi": -2.0, "consumer": -1.0}}
    d = L.drivers(0.45, a); assert round(sum(d.values()), 2) == round(0.45 - 0.216, 2) and d["surveys"] < d["official"] < 0
    assert L.drivers(0.45, {**a, "groups": {"labour": -0.4, "pmi": -2.0}}) is None                       # one survey group alone: nothing is split
    assert L.drivers(0.45, None) is None and L.drivers(None, a) is None
    z = L.drivers(0.45, {"D": 0.0, "beta": 0.2, "adj": 0.0, "groups": {"labour": 1.0, "business": -0.5, "pmi": -0.5}}); assert abs(sum(z.values()) - 0.45) < 1e-9 and abs(z["official"]) < 0.1

def blob():
    r = np.random.default_rng(0); Q = [str(q) for q in pd.period_range("2000Q1", "2019Q4", freq="Q")]; e = r.normal(0, 0.4, len(Q))
    row = lambda k, s: [[q, 0.5 + x, 0.5 + x - k * x - s * z] for q, x, z in zip(Q, e, r.normal(0, 1, len(Q)))]
    v = {"trend_adj": {"prev": row(1, 0), "now": row(1, 0)}, "combo_anchored_ex": {"prev": row(0.98, 0.1), "now": row(1.1, 0)}}
    return {"variants": v, "scores": {m: {h: {"n": 80, "rmse": 0.4 if m == "trend_adj" else (0.39 if h == "prev" else 0.45)} for h in ("prev", "now")} for m in v}}

def test_a_quarter_that_has_ended_keeps_its_model_unless_another_is_clearly_better(monkeypatch):
    b = blob(); best = L.headline(b, "prev", list(b["scores"])); assert best[0] == "combo_anchored_ex"
    assert L.CONTINUITY is True                                             # owner's decision, 27 December 2026
    assert L.steady(b, best, "prev") == ("trend_adj", b["scores"]["trend_adj"]["prev"]) and L.steady(b, best, "now") == best
    assert L.steady(b, best, "prev", ["combo_anchored_ex"]) == best         # a model that cannot run today is never kept
    monkeypatch.setattr(L, "CONTINUITY", False); assert L.steady(b, best, "prev") == best; monkeypatch.setattr(L, "CONTINUITY", True)
    b["variants"]["combo_anchored_ex"]["prev"] = [[q, a, a - 0.1 * (a - m)] for q, a, m in b["variants"]["trend_adj"]["prev"]]
    assert L.steady(b, best, "prev")[0] == "combo_anchored_ex"             # a newcomer that is clearly better still takes over

def test_the_change_of_method_is_stated():
    G = {"horizons": {"prev": {"target": "2026Q4", "point": 0.39, "handover": {"model": "trend_adj", "point": 0.22}}}}
    s = plain.handover(G); assert "0.39%" in s and "0.22%" in s and "not news" in s
    G["horizons"]["prev"]["handover"]["point"] = 0.37; assert plain.handover(G) is None and plain.handover({"horizons": {}}) is None and plain.handover(None) is None
