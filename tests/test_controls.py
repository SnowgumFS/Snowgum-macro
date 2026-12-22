"""Part D: refresh timing, the official pre-release estimate, the scoreboard, the watchdog and the frozen page design. Invented figures."""
import datetime as dt, json, pathlib, re
import pandas as pd, pytest, yaml
from pipeline import when, official as O, watchdog as W, release_dates as D, gdp_live as G, contract

CAL = {"gdp": {"2026Q4": dt.date(2027, 3, 3)}, "labour_force": {"2027-01": dt.date(2027, 2, 18)}, "cpi": {}, "rba_decisions": []}
TXT = 'labour_force:\n  "2027-01": 2027-02-18\ngdp:\n  "2026Q4": 2027-03-03\nrba_decisions: [2027-03-23]\n'
utc = lambda s: pd.Timestamp(s, tz="UTC")
syd = lambda s: pd.Timestamp(s, tz="Australia/Sydney")

# ---------- D1: timing ----------
def test_afternoon_run_works_only_on_the_day_before_gdp():
    assert when.gdp_dates(TXT) == [dt.date(2027, 3, 3)]
    f = lambda d, s=when.AFTERNOON: when.needed("schedule", s, d, TXT)[0]
    assert f(dt.date(2027, 3, 2)) and not f(dt.date(2027, 3, 1)) and not f(dt.date(2027, 2, 17)) and f(dt.date(2027, 3, 1), "45 11 * * 1-5")
    assert not when.needed("workflow_run", "", dt.date(2027, 1, 5), TXT, False)[0] and when.needed("workflow_run", "", dt.date(2027, 1, 5), TXT, True)[0]
    assert when.needed("workflow_run", "", dt.date(2027, 3, 2), TXT, False)[0] and when.needed("workflow_dispatch", "", dt.date(2027, 1, 5), TXT)[0]

def test_the_gate_reads_the_real_calendar():
    assert when.gdp_dates(O.pathlib.Path("config/release_calendar.yaml").read_text()) == list(yaml.safe_load(open("config/release_calendar.yaml"))["gdp"].values())

def test_weekday_refreshes_are_set_in_sydney_time():
    s = yaml.safe_load(open(".github/workflows/daily.yml"))[True]["schedule"]
    assert [(x["cron"], x.get("timezone")) for x in s[1:]] == [("45 11 * * 1-5", "Australia/Sydney"), ("45 14 * * 1-5", "Australia/Sydney")]

# ---------- D2: the official estimate ----------
def est(run_at, point=0.2, q="2026Q4"): return {"run_at": run_at, "source": "blended", "horizons": {"prev": {"target": q, "point": point, "trend": 0.45, "model": "m"}}}

@pytest.mark.parametrize("made,kind", [("2027-03-02T11:29+11:00", None), ("2027-03-02T11:30+11:00", "final"), ("2027-03-02T23:50+11:00", "final"), ("2027-03-03T08:00+11:00", "morning"),
                                       ("2027-03-03T11:30+11:00", None), ("2027-03-01T15:00+11:00", None), ("2027-03-02T00:45+00:00", "final"), ("2027-03-02T13:30+00:00", "morning")])
def test_window_is_the_day_before_after_the_releases(made, kind): assert O.window(made, O.release(CAL, "2026Q4")) == kind

def test_the_window_is_right_in_standard_time_too():
    r = O.release({"gdp": {"2027Q1": dt.date(2027, 6, 2)}}, "2027Q1"); assert r == utc("2027-06-02 01:30") and O.window("2027-06-01T01:30Z", r) == "final" and O.window("2027-06-01T01:29Z", r) is None

def test_last_run_of_the_day_wins_and_the_morning_run_never_replaces_it(tmp_path):
    read = lambda: json.loads((tmp_path / "2026Q4.json").read_text())
    O.save(est("2027-03-02T09:00+11:00", 9), CAL, tmp_path); assert not list(tmp_path.glob("*"))
    O.save(est("2027-03-02T12:50+11:00", 0.21), CAL, tmp_path); O.save(est("2027-03-02T16:10+11:00", 0.23), CAL, tmp_path); O.save(est("2027-03-03T08:40+11:00", 9), CAL, tmp_path); O.save(est("2027-03-03T12:00+11:00", 9), CAL, tmp_path)
    assert read()["estimate"] == 0.23 and read()["made"] == "final"
    O.save(est("2027-03-02T12:50+11:00", 9), CAL, tmp_path); assert read()["estimate"] == 0.23                # an older file read again changes nothing

def test_the_release_morning_is_the_fallback_and_an_unknown_date_saves_nothing(tmp_path):
    assert O.save(est("2027-03-03T08:40+11:00", 0.3), CAL, tmp_path)["made"] == "morning" and O.save(est("2027-06-01T12:00+10:00", 0.3, "2027Q1"), CAL, tmp_path) is None

# ---------- D5: the scoreboard ----------
def test_first_published_figure_is_kept_for_good(tmp_path):
    O.save(est("2027-03-02T12:50+11:00", 0.21), CAL, tmp_path); g = pd.Series([0.3, 0.4], index=pd.period_range("2026Q3", periods=2, freq="Q"))
    assert O.settle(g.iloc[:1], tmp_path) == [] and O.settle(g, tmp_path) == ["2026Q4"]; g.iloc[-1] = 0.9
    assert O.settle(g, tmp_path) == [] and O.scoreboard(tmp_path)["rows"][0] == {"quarter": "2026Q4", "estimate": 0.21, "trend": 0.45, "published": 0.4, "published_exact": None, "miss": 0.19, "trend_miss": 0.05, "counts": True, "closer": "trend", "made": "2027-03-02", "timing": "final", "note": None}
    assert O.save(est("2027-03-02T18:00+11:00", 0.4), CAL, tmp_path) is None                                   # nothing can be rewritten after the fact

def test_september_2026_is_shown_but_not_counted():
    s = O.scoreboard("archive/gdp_official"); r = s["rows"][-1]; e = json.load(open("archive/nowcast_vintages/2026-12-01.json"))["live"]
    assert (r["quarter"], r["estimate"], r["published"], r["trend"]) == ("2026Q3", 0.35, 0.3, 0.47) and "not today’s" in r["note"] and not r["counts"]
    assert round(e["combo_anchored_ex"]["prev"]["point"], 2) == 0.35 and round(e["trend_only"]["prev"]["point"], 2) == 0.47

def test_misses_are_measured_before_the_abs_rounds(tmp_path):
    g = pd.Series([0.3, 0.4], index=pd.period_range("2026Q3", periods=2, freq="Q")); L = pd.Series([100000.0, 100438.0], index=g.index)
    O.save(est("2027-03-02T12:50+11:00", 0.42), CAL, tmp_path); O.settle(g, tmp_path, L); r = O.scoreboard(tmp_path)["rows"][0]
    assert (r["published"], r["published_exact"], r["miss"], r["trend_miss"], r["closer"]) == (0.4, 0.44, 0.02, 0.01, "trend")
    assert O.exact({"published": 0.4, "published_unrounded": 0.46}) is None and O.exact({"published": 0.4}) is None and O.exact({"published": None, "published_unrounded": 0.4}) is None      # a figure that cannot round to the published one is not used

def test_september_2026_shows_both_figures():
    r = O.scoreboard("archive/gdp_official")["rows"][-1]; assert (r["published"], r["published_exact"], r["miss"], r["trend_miss"]) == (0.3, 0.34, 0.01, 0.13)

def test_a_published_quarter_is_never_still_shown_as_a_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "DIR", tmp_path); g = pd.Series([0.3, 0.4], index=pd.period_range("2026Q3", periods=2, freq="Q")); b = {**est("2027-03-03T08:00+11:00", 0.21), "as_of": "2027-03-03"}
    assert "prev" in G.drop_published(json.loads(json.dumps(b)), g.iloc[:1])["horizons"]; x = G.drop_published(b, g); assert "prev" not in x["horizons"] and x["last_print"]["published"] == 0.4 and x["last_print"]["estimate"] == 0.21

def test_the_published_fields_are_exactly_these():
    """The allow-list, written out in full: adding a field is a decision made here, never a side effect. 'turning' (22 December 2026) holds odds rounded to 5 points and
    test scores; 'drivers' pools at least two survey publishers; neither holds the index, a weight or a survey value (tests/test_risk.py)."""
    assert G.SAFE_TOP == {"status", "as_of", "run_at", "backtest_date", "backtest_age_days", "backtest_stale", "rule", "horizons", "last_print", "component_view", "backtest", "turning"}
    assert G.SAFE_H == {"target", "model", "point", "lo", "hi", "range", "sd", "trend", "as_of_days", "score", "beats_trend", "yoy", "yoy_basis", "components", "component_sources", "adjustment", "weak_surveys",
                        "fall_odds", "drivers", "handover"}

# ---------- D3: the watchdog ----------
NOW = utc("2026-12-17 06:30")                                   # 5:30 pm in Sydney
def run(i, at, c="success"): return {"id": i, "created_at": at, "conclusion": c, "html_url": f"https://x.test/{i}"}
def all_good(): return {(r, w): [run(1, "2026-12-16T22:00:00Z")] for r, d in W.SCHEDULES.items() for w in d}
def page(**k): return {"generated_at": "2026-12-17T02:00+00:00", "gdp": {"status": "ok"}, "checks": [], "latest": {"unemployment_rate": {"period": "2026-11"}, "trimmed_mean_annual": {"period": "2026-10"}, "gdp_qoq": {"period": "2026Q3"}}, **k}

def test_nothing_is_said_when_all_is_well():
    assert W.check_runs(all_good(), NOW) == [] and W.check_data(page(), {"as_of": "2026-12-17"}, {"labour_force": {"2026-11": dt.date(2026, 12, 17)}}, NOW) == []

def test_failed_missing_and_unreadable_runs_are_reported():
    r = all_good(); k = [(W.PUBLIC, "daily.yml"), None, (W.PRIVATE, "gdp-blended.yml"), (W.PRIVATE, "collect-surveys.yml")]; r[k[0]] = [run(3, "2026-12-16T23:00:00Z"), run(2, "2026-12-16T22:00:00Z", "failure")]; r[k[2]] = [run(4, "2026-12-14T22:00:00Z")]; r[k[3]] = None
    t = [p["text"] for p in W.check_runs(r, NOW)]; assert len(t) == 3 and "later run succeeded" in t[0] and "2.4 days" in t[1] and "could not be read" in t[2]
    r = all_good(); r[k[0]] = [run(3, "2026-12-16T23:00:00Z"), run(2, "2026-12-16T22:00:00Z", "cancelled")]; assert W.check_runs(r, NOW) == []

def test_stale_figures_and_a_release_we_missed_are_reported():
    d = page(generated_at="2026-12-16T08:00+00:00", checks=[{"check": "c", "ok": False, "detail": "why"}]); d["latest"]["unemployment_rate"]["period"] = "2026-10"
    k = {p["key"] for p in W.check_data(d, {"as_of": "2026-12-15"}, {"labour_force": {"2026-11": dt.date(2026, 12, 17)}}, NOW)}
    assert k == {"stale:page", "stale:blended", "check:c", "missing:labour_force:2026-11"}
    assert "missing:labour_force:2026-11" not in {p["key"] for p in W.check_data(d, {"as_of": "2026-12-15"}, {"labour_force": {"2026-11": dt.date(2026, 12, 17)}}, utc("2026-12-17 03:00"))}      # five hours' grace

def test_a_missing_official_estimate_is_reported_the_evening_before():
    f = lambda rec, t: W.check_official(rec, CAL, syd(t)); fin, mor = {"2026Q4": {"made": "final"}}, {"2026Q4": {"made": "morning"}}
    assert f({}, "2027-03-02 17:20") and f(mor, "2027-03-03 09:00") and not f(fin, "2027-03-02 17:20") and not f({}, "2027-03-02 14:00") and not f({}, "2027-03-03 12:00")

def test_token_reminders():
    k = lambda days: [p["key"] for p in W.check_token(NOW + pd.Timedelta(days=days), NOW)]
    assert k(40) == [] and k(29) == ["token:30"] and k(10) == ["token:14"] and k(0.5) == ["token:1"] and W.check_token(None, NOW) == [] and W.check_token(None, NOW, False)[0]["key"] == "token:dead"

def test_one_alert_that_updates_and_closes_itself():
    a, b = W.P("a", "first"), W.P("b", "second"); p = W.plan([a], None); assert p["do"] == "open" and "first" in p["body"]
    i = {"number": 1, "body": p["body"]}; assert W.plan([a], i)["comment"] is None                               # no repeat message for the same problem
    u = W.plan([a, b], i); assert "second" in u["comment"] and "first" not in u["comment"]; assert W.plan([], i)["do"] == "close" and W.plan([], None)["do"] == "nothing"

def test_calendar_page_is_read_and_compared():
    h = lambda d, t, r: f"<li><p>{d} 11:30am AEDT</p><h3>{t}</h3><p>About</p><p>About</p><p>Reference period</p><p>{r}</p></li>"
    x = D.parse(h("Thursday 18 February 2027", "Labour Force, Australia", "January 2027") + h("Wednesday 03 March 2027", "Australian National Accounts: National Income, Expenditure and Product", "December 2026") + h("Thursday 25 March 2027", "Australian National Accounts: Finance and Wealth", "December 2026"))
    assert x == {"labour_force": {"2027-01": dt.date(2027, 2, 18)}, "gdp": {"2026Q4": dt.date(2027, 3, 3)}} and D.differences(CAL, x, "2027-01-01") == []
    assert "says 2027-02-19" in D.differences({**CAL, "labour_force": {"2027-01": dt.date(2027, 2, 19)}}, x, "2027-01-01")[0] and "has no date" in D.differences({**CAL, "gdp": {}}, x, "2027-01-01")[0]

# ---------- D4: the frozen design ----------
def test_the_page_design_comes_from_a_release_and_the_data_from_main():
    e = open("web/embed.js").read(); t = open("web/dashboard.template.html").read()
    assert re.search(r'RELEASE = "(v\d+\.\d+\.\d+|[0-9a-f]{40})"', e) and "main/docs/dashboard.html" not in e and "@main/docs" not in e and "from(RELEASE)" in e and "setTimeout(start, 2500)" in e
    assert "Snowgum-macro/main/docs/data/dashboard.json" in t

def test_a_dropped_field_is_noticed():
    d = json.load(open("docs/data/dashboard.json")) if pathlib.Path("docs/data/dashboard.json").exists() else pytest.skip("no data file"); d["sahm"].pop("watch"); assert "sahm.watch.av" in contract.missing(d)
