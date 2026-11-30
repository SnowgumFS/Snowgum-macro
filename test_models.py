import numpy as np, pandas as pd, pytest
from pipeline import models as m

def test_taylor_known_answers():
    kw = dict(rstar=1.0, nairu=4.75, pi=3.8, u=4.9)
    assert m.taylor(rule="taylor", **kw) == pytest.approx(5.30)
    assert m.taylor(rule="balanced", **kw) == pytest.approx(5.15)
    assert m.taylor(rule="inertial", cash=4.85, **kw) == pytest.approx(4.895)

def test_taylor_at_target_and_full_employment_equals_neutral_nominal():
    assert m.taylor(1.0, 4.5, 2.5, 4.5) == pytest.approx(3.5)

def mk(vals, start="2025-01"):
    return pd.Series(vals, index=pd.period_range(start, periods=len(vals), freq="M"))

def test_sahm_flat_is_zero_and_step_is_exact():
    assert m.sahm(mk([4.0] * 20))["sahm"].abs().max() == 0
    s = m.sahm(mk([4.0] * 14 + [5.0, 5.0, 5.0]))
    assert s["sahm"].iloc[-1] == pytest.approx(1.0)

def test_trigger_level_matches_hand_calculation():
    # 12-month low 4.08; Sep 4.7, Oct 4.9 -> November print needed for a 0.75 reading is 3*(4.08+.75)-4.7-4.9 = 4.89
    u = mk([4.08] * 6 + [4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.68, 4.7, 4.9], "2025-08")  # ends Oct-26
    assert u.index[-1] == pd.Period("2026-10", "M")
    assert m.trigger_level(u, 0.75, h=1) == pytest.approx(3 * (4.08 + .75) - 4.7 - 4.9, abs=1e-6)
    assert m.trigger_level(u, 0.75, h=2) == pytest.approx((3 * (4.08 + .75) - 4.9) / 2, abs=1e-6)

def synthetic(seed=1):
    r = np.random.default_rng(seed); v = 4 + r.normal(0, .05, 480)
    ons = [120, 240, 360]
    for o in ons:
        v[o:o + 8] += np.linspace(.25, 2.0, 8); v[o + 8:o + 40] += np.linspace(2.0, 0, 32)
    u = pd.Series(v, index=pd.period_range("1980-01", periods=480, freq="M"))
    return u, [u.index[o] for o in ons]

def test_calibration_recovers_planted_episodes():
    u, ons = synthetic()
    c = m.calibrate(u, ons)
    assert c["best"]["misses"] == 0 and c["best"]["false"] <= 1
    assert c["loeo_detected"] >= 2
    assert 0.3 <= c["thr_range"][0] <= c["thr_range"][1] <= 1.2

def test_onsets_from_gdp_finds_two_negative_quarters():
    g = pd.Series([.5, -.2, -.3, .4, .5], index=pd.period_range("2019Q1", periods=5, freq="Q"))
    assert m.onsets_from_gdp(g) == [pd.Period("2019-04", "M")]

P = lambda s: pd.Period(s, "M")

def test_late_alarm_is_a_catch_and_not_also_a_false_alarm():
    # Regression for the live-data review of 30 Nov 2026: an alarm 5 months after onset was scored as both.
    assert m.score([P("1982-03")], [P("1981-10")]) == (1, 0, 0)

def test_alarm_far_from_any_episode_is_false_and_unexplained_episode_is_missed():
    assert m.score([P("2001-04")], [P("2020-01")]) == (0, 1, 1)

def test_recent_alarm_is_pending_not_false():
    # The 0.5 alarm of Oct 2026 cannot be judged yet; an old unexplained alarm can.
    end = P("2026-10")
    assert m.score([P("2026-10")], [], end=end) == (0, 0, 0)
    assert m.score([P("2026-01")], [], end=end) == (0, 0, 1)            # 9 months old: now judged
    assert m.score([P("2026-02")], [], end=end) == (0, 0, 0)            # 8 months old: still pending
    assert m.score([], [P("2026-08")], end=end) == (0, 0, 0)            # episode too recent to call missed
    assert m.score([], [P("2025-01")], end=end) == (0, 1, 0)

def test_threshold_table_lists_pending_alarms():
    u, ons = synthetic()
    tab = m.threshold_table(u, ons)
    assert all("pending" in r and r["caught"] <= len(ons) for r in tab)

def test_alarm_window_edges():
    o = P("2020-01")
    assert m.score([P("2019-10")], [o])[0] == 1 and m.score([P("2019-09")], [o])[0] == 0   # 3 months early ok, 4 not
    assert m.score([P("2020-10")], [o])[0] == 1 and m.score([P("2020-11")], [o])[0] == 0   # 9 months late ok, 10 not

def test_merge_episodes_collapses_one_downturn_seen_two_ways():
    # Onsets from the live ABS data: GDP recessions and unemployment surges, combined.
    live = [P("1981-10"), P("1982-07"), P("1989-12"), P("1991-01"), P("2008-08"), P("2020-01"), P("2020-02")]
    assert m.merge_episodes(live) == [P("1981-10"), P("1989-12"), P("2008-08"), P("2020-01")]

def test_onsets_from_unemployment_flags_surge():
    u, ons = synthetic()
    found = m.onsets_from_unemployment(u)
    assert len(found) == 3 and all(abs((f - o).n) <= 12 for f, o in zip(found, ons))
