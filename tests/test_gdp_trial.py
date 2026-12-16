"""Official contribution reader, real-time test and live trial, on invented text and figures."""
import json
import numpy as np, pandas as pd, pytest
from pipeline import official_contrib as O, gdp_realtime as T, gdp_trial as L, gdp_method2 as M, adjustment as AJ, nowcast_run as R

GFS = ("Total public demand is expected to contribute 0.4ppt to the quarterly change in GDP. Unless indicated, figures are original. General government final consumption expenditure "
       "rose $900m (up 0.5%) and is expected to contribute 0.6 percentage points to the change in GDP in March quarter 2030 total public gross fixed capital formation decreased by $80m or 0.3% "
       "and is expected to detract 0.2 percentage points from the change in GDP in March quarter 2030")

def test_reader_takes_each_figure_from_its_own_sentence_with_its_sign():
    assert [O.read(GFS, i) for i in ("public_demand", "gov_consumption", "public_investment")] == [0.4, 0.6, -0.2]
    assert O.read("The balance on goods and services in seasonally adjusted chain volume terms is expected to detract 0.9 percentage points from the March quarter 2030 GDP quarterly movement", "net_exports") == -0.9

def test_reader_never_guesses():
    assert O.read("Public demand rose strongly.", "public_demand") is None and O.read("", "net_exports") is None
    assert O.read("Public demand is expected to contribute 0.1 ppt to GDP. Public demand is expected to contribute 0.3 ppt to GDP.", "public_demand") is None       # two figures: refuse
    assert O.read("Public demand was flat and general government final consumption expenditure is expected to contribute 0.6 percentage points", "public_demand") is None

def test_a_page_for_another_quarter_is_not_used(monkeypatch):
    class P: text = "<p>December 2029</p>" + GFS.replace("March quarter 2030", "December quarter 2029")
    monkeypatch.setattr(O, "get", lambda *a, **k: P()); assert set(O.fetch("2030Q1").values()) == {None}
    def gone(*a, **k): raise RuntimeError("404")
    monkeypatch.setattr(O, "get", gone); assert set(O.fetch("2030Q1").values()) == {None}

def levels(n=200, seed=0):
    r = np.random.default_rng(seed); q = pd.period_range("1976Q1", periods=n, freq="Q")
    L_ = pd.DataFrame({k: b * np.cumprod(1 + r.normal(0.005, 0.005, n)) for k, b in dict(household=500, gov_consumption=200, private_investment=180, public_investment=50, exports=220, imports=200).items()}, index=q)
    L_["inventories"], L_["discrepancy"] = r.normal(0, 2, n), r.normal(0, 1, n)
    L_["gdp"] = L_[["household", "gov_consumption", "private_investment", "public_investment", "exports", "inventories", "discrepancy"]].sum(axis=1) - L_["imports"]; return L_

def test_real_time_contributions_add_up_and_history_comes_from_the_previous_release():
    V = levels(); c = T.contributions(V).dropna(); assert (c.drop(columns="growth").sum(axis=1) - c["growth"]).abs().max() < 1e-9
    t = V.index[-1]; a = T.one(V, V.iloc[:-1], t); W = V.copy(); W.iloc[:-2] *= 1.07                          # a revision of the past in t's own release must not matter
    b = T.one(W, V.iloc[:-1], t); assert a == pytest.approx(b)
    with pytest.raises(ValueError): T.one(V, V.iloc[:-3], t)

def test_reliability_weights_mute_short_histories():
    q = pd.period_range("1990Q1", periods=100, freq="Q"); r = np.random.default_rng(1); X = pd.DataFrame({"a": r.normal(size=100), "b": r.normal(size=100), "c": r.normal(size=100)}, index=q)
    X.loc[q[:75], "b"] = np.nan; X.loc[q[-1], ["a", "b", "c"]] = [0, -9, 0]
    cfg = {"indicators": {"a": {"sign": 1, "group": "x"}, "b": {"sign": 1, "group": "x"}, "c": {"sign": 1, "group": "y"}}, "min_past": 12, "min_groups": 2}
    plain, rel = AJ.diffusion(X, cfg, M.COVID)[0].iloc[-1], L.reliability_index(X, cfg).iloc[-1]; assert plain < rel < 0

def test_next_quarter_keeps_the_current_rule(monkeypatch):
    q = pd.period_range("1985Q1", "2026Q3", freq="Q"); r = np.random.default_rng(2); err = pd.Series(r.normal(0, .4, len(q)), index=q); D = pd.DataFrame({"i": r.normal(size=len(q) + 2)}, index=pd.period_range("1985Q1", periods=len(q) + 2, freq="Q"))
    monkeypatch.setattr(R, "_model_panel", lambda p, s: p); monkeypatch.setattr(L.nowcast, "live_nowcast", lambda *a, **k: {"point": 0.5}); monkeypatch.setattr(L, "trend_errors", lambda *a: (err + .5, pd.Series(.5, index=q)))
    monkeypatch.setattr(L.nowcast, "quarter_features_live", lambda *a: D); cfg = {"indicators": {"i": {"sign": 1, "group": "x"}}, "min_groups": 1, "cap": 0.3}
    e = L.estimates(pd.Series(.5, index=q), {"i": 1}, {"i": {}}, pd.Timestamp("2026-12-16"), cfg); t = pd.Period("2027Q1", "Q")
    want = AJ.live(None, 0.5, D, err[err.index >= R.START], t, cfg, M.COVID)["point"]; assert e["next"]["rule"] == pytest.approx(want, abs=1e-3) and "rule_rel" not in e["next"]
    assert abs(e["now"]["rule"] - 0.5) <= 0.6

def test_trial_record_is_append_only(tmp_path):
    f = tmp_path / "t" / "e.jsonl"; L.record(f, {"a": 1}); L.record(f, {"a": 2}); assert [json.loads(x)["a"] for x in f.read_text().splitlines()] == [1, 2]
