"""Second GDP method, on invented data."""
import numpy as np, pandas as pd, pytest
from pipeline import gdp_method2 as M, adjustment as AJ

Q = pd.period_range("1985Q1", "2025Q4", freq="Q")
def made(seed=0):
    r = np.random.default_rng(seed); D = pd.Series(r.normal(0, 0.8, len(Q)), index=Q); return D, pd.Series(r.normal(0, 0.4, len(Q)), index=Q) + 0.3 * D

def test_switch_mutes_mild_signals_and_passes_strong_ones():
    assert abs(M.switch(np.array(0.3))) < 0.01 and M.switch(np.array(1.0)) == pytest.approx(0.5) and M.switch(np.array(-2.0)) == pytest.approx(-2.0, abs=0.01)

def test_without_the_switch_it_is_the_current_production_rule():
    D, err = made(); a, _ = M.survey_adj(D, err, 1, cap=0.3, shrink=10, transform=False)
    for t in Q[::9]:
        b = AJ.beta_at(D, err, [q for q in Q if q <= t - 1 and M.calm(q)])
        assert a[t] == pytest.approx(0.0 if b is None else np.clip(b * D[t], -0.3, 0.3))

def test_rule_is_capped_never_negative_and_silent_without_history():
    D, err = made(); a, b = M.survey_adj(D * 5, err); assert a.abs().max() <= 0.6 and (a.iloc[:16] == 0).all() and (b.dropna() >= 0).all()
    assert (M.survey_adj(D, -D)[0].abs() < 1e-12).all()                     # a perverse sign in the past gives no adjustment

def frames(seed=1):
    r = np.random.default_rng(seed); cols = list(M.PROXY61 + M.OFFICIAL)
    N = pd.DataFrame(r.normal(0, 0.4, (len(Q), len(cols))), index=Q, columns=cols); tr = pd.Series(0.5, index=Q); return N, tr, r

def test_official_figures_pass_one_for_one_and_are_exact_when_nothing_else_moves():
    N, tr, _ = frames(); g = tr + N[list(M.OFFICIAL)].sum(axis=1); z = pd.Series(0.0, index=Q)
    m = M.stage_backtest(g, tr, z, z, N, M.PROXY61, M.OFFICIAL); assert (m["model"] - g.reindex(m.index)).abs().max() < 1e-9

def test_joint_remainder_learns_an_offset():
    N, tr, r = frames(); g = tr + N["net_exports"] * 0.2 + N["gov_consumption"] + N["public_investment"] + r.normal(0, 0.05, len(Q)); z = pd.Series(0.0, index=Q)
    e = lambda joint: M.rmse((lambda m: (m["model"] - g.reindex(m.index))["2010Q1":])(M.stage_backtest(g, tr, z, z, N, M.PROXY61, M.OFFICIAL, joint=joint)))
    assert e(True) < 0.1 < e(False)

def test_survey_fades_with_the_share_known():
    N, tr, _ = frames(); a = pd.Series(-0.5, index=Q); s = pd.Series(0.8, index=Q)
    assert M.stage_backtest(tr, tr, a, s, N, (), ())["survey"].iloc[-1] == pytest.approx(-0.1)

def test_no_estimate_uses_later_data():
    N, tr, r = frames(); g = tr + N.sum(axis=1) * 0.5; D, err = made(); a, _ = M.survey_adj(D, err); s = pd.Series(0.5, index=Q); cut = pd.Period("2015Q4")
    f = M.stage_backtest(g, tr, a, s, N, M.PROXY61, M.OFFICIAL)["model"]
    c = M.stage_backtest(g[:cut - 1], tr[:cut], M.survey_adj(D[:cut], err[:cut - 1])[0], s, N[:cut], M.PROXY61, M.OFFICIAL)["model"]
    assert (f.reindex(c.index) - c).abs().max() < 1e-12 and c.index[-1] == cut

def test_news_is_centred_on_the_past_only_and_leaves_the_pandemic_out():
    x = pd.Series(1.0, index=Q); x["2020Q1":"2021Q4"] = 50.0; n = M.news(pd.DataFrame({"a": x}))["a"]
    assert n[pd.Period("2025Q4")] == 0 and n[pd.Period("2020Q2")] == 49 and np.isnan(n.iloc[5])

def test_share_known_rises_with_the_stages():
    c = ["household", "private_investment", "gov_consumption", "public_investment", "exports", "imports"]
    nom = pd.DataFrame(1.0, index=Q, columns=c); cov = pd.DataFrame(0.5, index=Q, columns=["household", "private_investment", "exports", "imports"])
    s = [M.share_known(nom, cov, k).iloc[-1] for k in M.STAGES]; assert s == sorted(s) and s[:3] == [0, 0, 0] and s[-1] == pytest.approx(5 / 6)

def test_scores_keep_the_pandemic_apart():
    g = pd.Series(0.5, index=Q); g["2020Q2"] = -7; D = pd.Series(0.0, index=Q); D["2008Q4"] = -2
    s = M.scores(g, {"trend": pd.Series(0.5, index=Q), "m": pd.Series(0.4, index=Q)}, D)
    assert s["all"]["trend"] == 0 and s["strong"]["n"] == 1 and s["pandemic"]["n"] == 8 and s["pandemic"]["trend"] > 2
