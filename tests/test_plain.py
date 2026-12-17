"""Every wording rule, tested on invented figures: the words must follow the numbers, on both sides of each boundary."""
import copy, json, pathlib
import numpy as np, pandas as pd, pytest, yaml
from pipeline import plain as P, models

CAL = {"checked": "2026-12-16", "labour_force": {"2030-03": "2030-04-18", "2030-04": "2030-05-16"}, "cpi": {"2030-03": "2030-04-24"},
       "gdp": {"2030Q1": "2030-06-05"}, "rba_decisions": ["2030-04-02", "2030-05-07", "2030-06-18"]}
ST = {"2030-04-02": {"says": "says it is watching closely", "source": "https://x.test/a"}}
TODAY = pd.Timestamp("2030-04-10")

def cash(*steps):
    """Daily cash rate: (from date, value) pairs."""
    s = pd.Series({pd.Timestamp(d): v for d, v in steps}); return s.reindex(pd.date_range(s.index[0], TODAY)).ffill()

def G(point, trend=0.5, direction="neutral", adj=0.0):
    return {"status": "ok", "horizons": {"now": {"target": "2030Q1", "point": point, "trend": trend, "adjustment": {"direction": direction, "adj": adj}},
                                          "next": {"target": "2030Q2", "point": 0.4, "trend": trend}}}

@pytest.mark.parametrize("point,words", [(0.40, "weaker than usual"), (0.41, "about as usual"), (0.59, "about as usual"), (0.60, "stronger than usual"), (0.04, "close to zero")])
def test_gdp_level_words_follow_the_gap_to_trend(point, words):
    assert words in P.gdp(G(point), None, CAL, TODAY)

@pytest.mark.parametrize("move,words", [("dropped sharply", "dropped sharply, and that has sometimes come before a slowdown"), ("weakened", "have weakened"), ("improved", "have improved over"), ("improved sharply", "improved sharply")])
def test_gdp_mentions_business_conditions_only_when_they_moved(move, words):
    assert words in P.gdp(G(0.5), {"move": move}, CAL, TODAY)
    assert "onditions" not in P.gdp(G(0.5), {"move": "steady"}, CAL, TODAY) and "onditions" not in P.gdp(G(0.5), None, CAL, TODAY)

def test_gdp_falls_back_to_the_published_direction_and_dates_the_release():
    t = P.gdp(G(0.3, direction="leaning weaker", adj=-0.2), None, CAL, TODAY)
    assert "softer than normal" in t and t.endswith("The official March quarter figure is due on 5 June.")
    assert "firmer" in P.gdp(G(0.7, direction="leaning stronger", adj=0.2), None, CAL, TODAY)
    assert P.gdp({"status": "error"}, None, CAL, TODAY) is None
    assert "not yet published" in P.gdp(G(0.5), None, {**CAL, "gdp": {}}, TODAY)

def series(last6, sd=1.0, n=160):
    r = np.random.default_rng(0); s = pd.Series(r.normal(0, sd, n), index=pd.period_range("2012-01", periods=n, freq="M"))
    s.iloc[-1] = s.iloc[-7] + last6; return s

@pytest.mark.parametrize("change,word", [(-6, "dropped sharply"), (-2.0, "weakened"), (0, "steady"), (2.0, "improved"), (6, "improved sharply")])
def test_business_move_is_measured_against_its_own_usual_size(change, word):
    x = P.business_move(series(change)); assert x["move"] == word and x["period"] == "2025-04" and set(x) == {"period", "move", "source"}   # no values published
    assert P.business_move(series(-6, n=30)) is None                                         # too little history: say nothing

def test_rba_action_is_read_from_the_cash_rate_and_statement_expires():
    held = cash(("2029-06-01", 4.0)); up = cash(("2029-06-01", 4.0), ("2030-04-03", 4.25)); down = cash(("2029-06-01", 4.0), ("2030-04-03", 3.75))
    for s, a in ((held, "held"), (up, "raised"), (down, "cut")):
        d = P.rba_decision(s, TODAY, CAL, ST); assert (d["action"], d["date"], d["says"]) == (a, "2030-04-02", "says it is watching closely")
    later = held.reindex(pd.date_range(held.index[0], "2030-05-09")).ffill()
    d = P.rba_decision(later, pd.Timestamp("2030-05-09"), CAL, ST); assert d["date"] == "2030-05-07" and d["action"] == "held" and d["says"] is None
    assert not P.checks(d, CAL, pd.Timestamp("2030-05-09"))[1]["ok"]                         # and the missing statement is flagged
    d = P.rba_decision(held[held.index <= "2030-04-02"], pd.Timestamp("2030-04-02"), CAL, ST)
    assert d["action"] is None and d["says"] is None                                          # decision day, before the data show the outcome
    d = P.rba_decision(cash(("2029-06-01", 4.0), ("2030-04-09", 3.0)), TODAY, CAL, ST)
    assert d["action"] == "cut" and d["date"] == "2030-04-08" and d["says"] is None           # an unscheduled move overrides the schedule

@pytest.mark.parametrize("c,words", [(4.85, "above today’s 4.85%"), (5.0, "a range that includes today’s 5.00%"), (5.5, "a range that includes today’s 5.50%"), (6.1, "below today’s 6.10%")])
def test_taylor_compares_the_printed_range_with_the_cash_rate(c, words):
    r = {"low": 5.0, "high": 6.0}; dec = {"cash": c, "date": "2030-04-02", "action": "held", "says": "says it is watching closely"}
    t = P.taylor(r, dec, CAL, TODAY)
    assert f"about 5% to 6%, {words}." in t and "held on 2 April and says it is watching closely." in t and t.endswith("Its next decision is on 7 May.")

def test_taylor_wording_without_a_decision_or_statement():
    r = {"low": 5.1, "high": 6.1}
    assert "raised the rate to 4.25% on 2 April." in P.taylor(r, {"cash": 4.25, "date": "2030-04-02", "action": "raised", "says": None}, CAL, TODAY)
    t = P.taylor(r, {"cash": 4.25, "date": None, "action": None, "says": None}, CAL, pd.Timestamp("2030-05-07"))
    assert "Reserve Bank" not in t and "due today" in t and "5.1% to 6.1%" in t

def test_taylor_range_is_the_balanced_rule_at_both_ends():
    i = dict(nairu=4.9, pi=3.8, u=4.86483265, pit=2.5, okun=2.0); r = P.taylor_range(i, {"low": 0.5, "high": 1.5})
    assert (r["low"], r["high"]) == (5.0, 6.0) and r["high"] - r["low"] == pytest.approx(1.0)
    assert r["low"] == round(models.taylor(0.5, **i), 1)

@pytest.mark.parametrize("t,words", [(3.04, "inside the"), (3.06, "above the"), (2.5, "inside the"), (1.96, "inside the"), (1.94, "below the")])
def test_inflation_position_uses_the_printed_figure(t, words):
    s = P.inflation({"status": "ok", "trend": t}, CAL, TODAY, "2030-02"); assert f"near {t:.1f}%, {words} 2% to 3% target." in s
    assert s.endswith("March inflation figures are due on 24 April.")

@pytest.mark.parametrize("m3,words", [(3.3, "faster"), (3.2, "similar pace"), (2.8, "similar pace"), (2.7, "slower")])
def test_inflation_pace(m3, words):
    assert words in P.inflation({"status": "ok", "trend": 3.0, "momentum": {"m3": m3}}, CAL, TODAY, "2030-02")
    assert P.inflation({"status": "error"}, CAL, TODAY, "2030-02") is None

def H(x, thr=1.0, need=5.1):
    return {"watch": {"av": 4.0 + x, "la": 4.0, "last": "2030-02", "uo": 4.9}, "calibrated": {"thr": thr}, "trigger_levels": {f"{k}": {"h1": need} for k in (0.5, 0.75, thr)}, "series": [[0, 4.5, 4, x]] * 4}

@pytest.mark.parametrize("x,yes,no", [(0.1, ["not rising fast enough"], ["Snowgum"]), (0.3, ["has risen, but not fast enough to pass the US"], []), (0.49, ["not fast enough"], []),
                                      (0.5, ["pass the US warning level, but not the higher level RBA"], ["Snowgum"]), (0.74, ["but not the higher level RBA"], []),
                                      (0.75, ["but not Snowgum’s own"], []), (0.99, ["but not Snowgum’s own"], []), (1.0, ["and Snowgum’s own"], ["but not"])])
def test_sahm_names_exactly_the_levels_passed(x, yes, no):
    t = P.sahm(H(x), CAL, TODAY); assert all(w in t for w in yes) and not any(w in t for w in no)

def test_sahm_says_what_it_would_take_only_when_that_is_within_reach():
    assert "a March jobless rate of about 5.1%, up from 4.9%, to reach the next level; that figure is due on 18 April." in P.sahm(H(0.6), CAL, TODAY)
    assert "It would take" not in P.sahm(H(0.6, need=8.0), CAL, TODAY) and "March jobs figures are due" in P.sahm(H(0.6, need=None), CAL, TODAY)

def OUT(**k):
    o = {"generated_at": "2030-04-09T22:00+00:00", "gdp": G(0.3), "inflation_trend": {"status": "ok", "trend": 3.4, "quarter": "2029Q4", "momentum": {"m3": 3.4}}, "sahm": H(0.6), "checks": [],
         "taylor": {"inputs": dict(nairu=4.9, pi=3.4, u=4.9, pit=2.5, okun=2.0)}, "banner": {"gdp_annual": {"period": "2029Q4", "value": 1.9}},
         "latest": {"unemployment_rate": {"period": "2030-02", "value": 4.9}, "cash_rate_target": {"period": "2030-04-09", "value": 4.0}, "gdp_qoq": {"period": "2029Q4", "value": 0.3}, "trimmed_mean_annual": {"period": "2030-02", "value": 3.4}}}
    o.update(k); return o

def GR(point, lo=None, hi=None, trend=0.5, share=0.75):
    g = G(point, trend); g["horizons"]["now"].update(lo=lo, hi=hi); g["range_record"] = {"now": {"share": share, "n": 59}}; return g

@pytest.mark.parametrize("point,lo,hi,words,no", [
    (-0.30, -0.6, -0.1, "The economy looks to be shrinking this quarter.", "still includes"), (-0.10, -0.4, 0.3, "below zero this quarter" , "shrinking"), (-0.10, -0.4, 0.03, "top of the likely range is about zero", "shrinking"),
    (-0.04, -0.3, 0.3, "close to zero", "shrinking"), (0.04, -0.3, 0.4, "close to zero", "weaker"), (-0.2, None, None, "Our estimate for this quarter is below zero.", "shrinking"), (0.2, -0.04, 0.6, "weaker than usual", "below zero")])
def test_a_negative_estimate_is_called_shrinking_only_when_the_whole_range_is(point, lo, hi, words, no):
    t = P.gdp(GR(point, lo, hi), None, CAL, TODAY); words = words if words != "below zero this quarter" else "Our estimate for this quarter is below zero, but the likely range still includes growth."
    assert words in t and no not in t
    s = P.build(OUT(gdp=GR(point, lo, hi)), cash(("2029-06-01", 4.0)), {"low": 0.5, "high": 1.5}, TODAY, None, None, CAL, ST, NONE)["plain"]["summary"][0]
    assert ("shrinking" in s) == ("shrinking" in t) and ("below zero" in s) == ("below zero" in t) and ("close to zero" in s) == ("close to zero" in t)

def test_likely_is_said_only_when_past_ranges_earned_it():
    x = {"point": 0.22, "lo": -0.04, "hi": 0.61}
    assert P.gdp_shown(x, {"share": 0.75, "n": 59}) == {"about": "about 0.2%", "range": "0.0% to 0.6%", "word": "likely range"}
    assert P.gdp_shown(x, {"share": 0.60, "n": 59})["word"] == "range" and P.gdp_shown(x, None)["word"] == "range" and P.gdp_shown({"point": -0.35}, None) == {"about": "about -0.4%", "range": None, "word": "range"}
    assert P.gdp_shown({"point": -0.04}, None)["about"] == "about zero"
    assert "likely" not in P.gdp(GR(-0.1, -0.4, 0.3, share=0.5), None, CAL, TODAY)

def test_rounding_is_the_same_as_on_the_page():
    assert [P.rnd(x, 1) for x in (0.35, 0.25, -0.25, 1.95, -0.04, 4.865)] == [0.4, 0.3, -0.3, 2.0, 0.0, 4.9] and str(P.rnd(-0.04, 1)) == "0.0" and P.rnd(4.865, 2) == 4.87

NONE = "/nonexistent/none.json"
R0 = {"low": 0.5, "high": 1.5}
def day_out(gen, period="2030-02", u=4.9, g=0.3, **k):
    o = OUT(generated_at=gen, gdp=G(g), **k); o["latest"] = {**o["latest"], "unemployment_rate": {"period": period, "value": u}}; return o
def go(o, prev, path, today, c=None): return json.loads(json.dumps(P.build(o, c if c is not None else cash(("2029-06-01", 4.0)), R0, pd.Timestamp(today), prev, None, CAL, ST, path)))

def test_summary_with_nothing_to_compare_leaves_the_sentence_out(tmp_path):
    s = go(OUT(), None, tmp_path / "b.json", TODAY)["plain"]["summary"]
    assert s == ["The economy grew 1.9% over the year to December, and growth looks weaker than usual this quarter; underlying inflation, near 3.4%, is above the target band; unemployment is 4.9%.", "Watch next: March jobs figures, due on 18 April."]
    assert not any("first update" in x for x in s)

def test_summary_compares_with_the_figures_before_the_last_major_release(tmp_path):
    f = tmp_path / "b.json"; a = go(day_out("2030-04-17T22:00+00:00", g=0.42), None, f, "2030-04-18")                             # the morning of the release
    b = go(day_out("2030-04-18T02:00+00:00", "2030-03", 5.1, 0.42), a, f, "2030-04-18")
    assert b["plain"]["summary"][1] == "Compared with just before the March jobs figures on 18 April, unemployment is 5.1%, up from 4.9%."
    for d, g in (("2030-04-18", 0.31), ("2030-04-19", 0.31), ("2030-04-22", 0.31)):                                              # later refreshes keep the same comparison, not yesterday's
        b = go(day_out(f"{d}T05:00+00:00", "2030-03", 5.1, g), b, f, d)
        assert b["plain"]["summary"][1] == "Compared with just before the March jobs figures on 18 April, unemployment is 5.1%, up from 4.9% and our March quarter growth estimate has moved from about 0.4% to about 0.3%."
    assert len(json.loads(f.read_text())) == 1
    c = day_out("2030-04-24T02:00+00:00", "2030-03", 5.1, 0.31); c["latest"]["trimmed_mean_annual"] = {"period": "2030-03", "value": 3.4}
    s = go(c, b, f, "2030-04-24")["plain"]["summary"][1]; assert s == "Compared with just before the March inflation figures on 24 April, trimmed mean inflation over the year is unchanged at 3.4%."

def test_a_source_that_steps_back_for_a_day_does_not_restart_the_comparison(tmp_path):
    f = tmp_path / "b.json"; a = go(day_out("2030-04-17T22:00+00:00"), None, f, "2030-04-18"); b = go(day_out("2030-04-18T02:00+00:00", "2030-03", 5.1), a, f, "2030-04-18")
    c = go(day_out("2030-04-18T04:00+00:00"), b, f, "2030-04-18"); d = go(day_out("2030-04-18T05:00+00:00", "2030-03", 5.1), c, f, "2030-04-18")
    assert len(json.loads(f.read_text())) == 1 and d["plain"]["summary"][1] == b["plain"]["summary"][1]

def test_two_releases_on_one_day_are_both_named(tmp_path):
    f = tmp_path / "b.json"; a = go(OUT(), None, f, "2030-04-18"); o = day_out("2030-04-18T02:00+00:00", "2030-03", 5.1); o["latest"]["trimmed_mean_annual"] = {"period": "2030-03", "value": 3.2}
    cal = {**CAL, "cpi": {"2030-03": "2030-04-18"}}; s = P.build(o, cash(("2029-06-01", 4.0)), R0, pd.Timestamp("2030-04-18"), a, None, cal, ST, f)["plain"]["summary"][1]
    assert s == "Compared with just before the March jobs figures and the March inflation figures on 18 April, unemployment is 5.1%, up from 4.9% and trimmed mean inflation over the year is 3.2%, down from 3.4%."

@pytest.mark.parametrize("v,words", [(0.3, "grew 0.3%"), (-0.2, "shrank 0.2%"), (0.0, "was flat"), (-0.04, "was flat")])
def test_a_gdp_release_is_described_by_its_printed_figure(tmp_path, v, words):
    f = tmp_path / "b.json"; a = go(OUT(), None, f, "2030-06-05"); o = OUT(); o["latest"] = {**o["latest"], "gdp_qoq": {"period": "2030Q1", "value": v}}
    s = go(o, a, f, "2030-06-05")["plain"]["summary"][1]; assert s.startswith("Compared with just before the March quarter GDP figures on 5 June, the ABS has reported that the economy " + words) and " in the March quarter" in s

def test_an_interest_rate_decision_is_a_major_release_too(tmp_path):
    f = tmp_path / "b.json"; before = cash(("2029-06-01", 4.0)); before = before[before.index <= "2030-04-02"]; a = go(OUT(), None, f, "2030-04-02", before)
    assert a["taylor"]["decision"]["date"] is None
    s = go(OUT(), a, f, "2030-04-03")["plain"]["summary"][1]; assert s == "Compared with just before the Reserve Bank’s decision on 2 April, the cash rate is unchanged at 4.00%."

def test_a_change_of_method_or_inputs_is_never_reported_as_news():
    a = P.headlines(OUT()); b = copy.deepcopy(a); b["gdp_now"] = [a["gdp_now"][0], 0.9, "another/blended"]; assert P.changes(b, a) == []
    b["gdp_now"] = [a["gdp_now"][0], 0.9, a["gdp_now"][2]]; assert len(P.changes(b, a)) == 1

def test_changes_report_new_data_rolls_and_ignore_tiny_moves():
    a = P.headlines(OUT()); b = copy.deepcopy(a); m = a["gdp_now"][2]
    assert P.changes(b, a) == []
    b["gdp_now"][1] = a["gdp_now"][1] + 0.04; assert P.changes(b, a) == []
    b["unemployment"] = ["2030-03", 5.1]; b["cash"] = ["", 4.25]; b["gdp_official"] = ["2030Q1", -0.2]
    b["gdp_now"], b["gdp_next"] = ["2030Q2", 0.1, m], ["2030Q3", 0.4, m]                      # quarters rolled on: compare like with like
    assert P.changes(b, a) == ["the ABS has reported that the economy shrank 0.2% in the March quarter", "the cash rate has gone from 4.00% to 4.25%", "unemployment is 5.1%, up from 4.9%",
                               "our June quarter growth estimate has moved from about 0.4% to about 0.1%"]

def test_the_recovered_baseline_matches_what_was_published():
    b = json.loads(pathlib.Path("archive/baselines.json").read_text())
    assert b[0]["events"][0]["date"] == "2026-12-08" and b[0]["values"]["gdp_now"][1] == 0.25 and all(x["events"] and x["values"]["unemployment"] for x in b)

def test_calendar_running_out_is_flagged_and_dates_are_then_left_out():
    late = pd.Timestamp("2031-01-10"); d = {"cash": 4.0, "date": "2030-06-18", "action": "held", "says": "x"}
    assert not P.checks(d, CAL, late)[0]["ok"]
    assert "due" not in P.inflation({"status": "ok", "trend": 2.5}, CAL, late, "2030-12") and "next decision" not in P.taylor({"low": 3, "high": 4}, d, CAL, late)

def test_real_files_are_well_formed_and_sourced():
    cal, st = yaml.safe_load(open(P.CALENDAR)), yaml.safe_load(open(P.STATEMENTS)); ds = [pd.Timestamp(x) for x in cal["rba_decisions"]]
    assert ds == sorted(ds) and all(d.dayofweek == 1 for d in ds)                             # RBA decisions fall on Tuesdays
    for k, fr in (("labour_force", "M"), ("cpi", "M"), ("gdp", "Q")):
        for p, d in cal[k].items(): assert 0 < (pd.Timestamp(d) - pd.Period(p, fr).end_time).days < 70, (k, p)
    for d, x in st.items(): assert pd.Timestamp(d) in ds and x["source"].startswith("https://www.rba.gov.au/") and x["says"] and x["evidence"]
    a = yaml.safe_load(open("config/assumptions.yaml")); assert a["rstar"]["verified"] and (a["rstar"]["low"], a["rstar"]["high"]) == (0.5, 1.5) and "sp-so-2026-11-25" in a["rstar"]["source"]
    assert [k for k, v in a.items() if not v["verified"]] == ["okun"]

def weak(point=0.22, flag=True, **k):
    g = GR(point, -0.04, 0.61, 0.45); g["horizons"]["now"]["weak_surveys"] = flag; return g

def test_unusually_weak_surveys_give_a_warning_and_drop_the_word_likely():
    t = P.gdp(weak(), {"move": "weakened"}, CAL, TODAY)
    assert "Surveys and other early data are unusually weak, so the risk of a fall is higher than normal. Growth fell in 2 of the 7 past quarters when they were this weak, and in 8 of the other 152." in t and "onditions" not in t
    assert P.gdp_shown(weak()["horizons"]["now"], {"share": 0.75, "n": 59})["word"] == "range"
    s = P.build(OUT(gdp=weak()), cash(("2029-06-01", 4.0)), R0, TODAY, None, None, CAL, ST, NONE)["plain"]["summary"][0]; assert "growth looks weaker than usual this quarter, with a higher than normal risk of a fall;" in s

@pytest.mark.parametrize("flag", [False, None])
def test_no_warning_without_the_flag(flag):
    t = P.gdp(weak(flag=flag), {"move": "weakened"}, CAL, TODAY); assert "unusually weak" not in t and "Business conditions have weakened" in t and P.gdp_shown(weak(flag=flag)["horizons"]["now"], {"share": 0.75, "n": 59})["word"] == "likely range"

def test_the_warning_survives_a_missing_record_and_a_negative_estimate(monkeypatch):
    s = P.build(OUT(gdp=weak(-0.2)), cash(("2029-06-01", 4.0)), R0, TODAY, None, None, CAL, ST, NONE)["plain"]["summary"][0]; assert "risk of a fall" not in s and "below zero" in s
    monkeypatch.setattr(P, "WEAK_RECORD", NONE); t = P.gdp(weak(), None, CAL, TODAY); assert "higher than normal." in t and "past quarters" not in t

@pytest.mark.parametrize("avg,u,now,words", [
    ((4.5, 4.6, 4.7, 4.8), (4.86, 4.83), 4.83, "unemployment is 4.8%, though its three-month average is still rising."), ((4.5, 4.6, 4.7, 4.8), (4.83, 4.86), 4.86, "unemployment is 4.9% and rising."),
    ((4.5, 4.6, 4.7, 4.8), (4.81, 4.79), 4.79, "unemployment is 4.8% and rising."), ((4.8, 4.7, 4.6, 4.5), (4.4, 4.52), 4.52, "unemployment is 4.5%, though its three-month average is still falling."),
    ((4.8, 4.8, 4.8, 4.8), (4.9, 4.8), 4.8, "unemployment is 4.8%."), ((4.5, 4.6, 4.7, 4.8), None, 4.8, "unemployment is 4.8% and rising.")])
def test_the_jobless_direction_never_contradicts_the_latest_month(avg, u, now, words):
    o = OUT(); o["sahm"] = {**o["sahm"], "series": [[2030 + i / 12, a, 4.0, a - 4.0] for i, a in enumerate(avg)]}; o["latest"]["unemployment_rate"]["value"] = now
    if u: o["sahm"]["u"] = [[2030.1, u[0]], [2030.2, u[1]]]
    else: o["sahm"].pop("u", None)
    assert P.build(o, cash(("2029-06-01", 4.0)), R0, TODAY, None, None, CAL, ST, NONE)["plain"]["summary"][0].endswith(words)

@pytest.mark.parametrize("gap", [0.3, 0.6, 0.8, 1.2])
def test_the_sahm_card_says_has_risen_so_a_small_monthly_dip_does_not_contradict_it(gap):
    t = P.sahm(H(gap), CAL, TODAY); assert t.startswith("Unemployment has risen") and "is rising" not in t
