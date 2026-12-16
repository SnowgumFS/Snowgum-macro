"""Block C: the short test set, release-day watching and the rate decision on the day. Invented figures."""
import datetime as dt, pathlib, types
import pandas as pd, pytest, yaml
from pipeline import rba, release_watch as W, when, tested

TZ = "Australia/Sydney"; T = lambda s: pd.Timestamp(s, tz=TZ)
CAL = {"labour_force": {"2030-03": dt.date(2030, 4, 18)}, "cpi": {"2030-03": dt.date(2030, 4, 24)}, "gdp": {"2030Q1": dt.date(2030, 6, 5)}, "rba_decisions": [dt.date(2030, 5, 7)]}

# ---------- the short set ----------
def test_short_set_is_allowed_only_for_code_the_full_suite_has_passed():
    assert tested.decide(["a", "b"], lambda s: s == "b") == "b" and tested.decide(["a"], lambda s: False) is None and tested.decide([], lambda s: True) is None
    R = lambda code: types.SimpleNamespace(returncode=code)
    assert tested.same_code("x", lambda *a, **k: R(0)) and not tested.same_code("x", lambda *a, **k: R(1)) and not tested.same_code("x", lambda *a, **k: R(128))      # unknown commit: not tested
    assert {"pipeline", "tests", "config", "web", "requirements.txt", "constraints.txt"} <= set(tested.CODE)

def test_helper_scripts_run_the_way_the_workflows_run_them():
    """Run as separate programs, from the repository root, with no network: a fault in how they start would not show in an import."""
    import os, re, subprocess, sys
    env = {**os.environ, "HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9", "GITHUB_TOKEN": "x"}
    cmd = re.search(r"run: python3 (.*?) >> .* \|\| echo \"tested=false\"", open(".github/workflows/daily.yml").read()).group(1).split()
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, env=env); assert r.returncode == 0 and r.stdout.strip() == "tested=false", r.stderr[-500:]
    for args in (["--release-today", "labour_force,cpi,gdp"], ["--event", "schedule", "--schedule", when.AFTERNOON]):
        r = subprocess.run([sys.executable, "pipeline/when.py", "--calendar", "config/release_calendar.yaml", *args], capture_output=True, text=True, env=env); assert r.returncode == 0 and r.stdout.strip() in ("run=true", "run=false"), r.stderr[-500:]
    for mod in ("pipeline.release_watch", "pipeline.watchdog", "pipeline.gdp_live", "pipeline.gdp_trial", "pipeline.history"):
        assert subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True, env=env).returncode == 0, mod

def test_the_refresh_falls_back_to_the_full_suite():
    s = open(".github/workflows/daily.yml").read(); assert 'then pytest -q -m essential; else pytest -q; fi' in s and "constraints.txt" in s
    t = yaml.safe_load(open(".github/workflows/tests.yml")); assert "pull_request" in t[True] and "pytest -q --durations=10" in [x.get("run") for x in t["jobs"]["full"]["steps"]]

def test_everything_that_guards_publication_is_in_the_short_set():
    s = open("tests/conftest.py").read()
    for n in ("build_e2e", "gdp_live", "plain", "controls", "models", "rba", "sources"): assert f'"{n}"' in s and pathlib.Path(f"tests/test_{n}.py").exists()

# ---------- release days ----------
def test_release_days_are_read_from_the_calendar():
    text = open("config/release_calendar.yaml").read(); cal = yaml.safe_load(text)
    for k in ("labour_force", "cpi", "gdp"):
        for d in cal[k].values(): assert k in when.releases_on(d, text)
    assert all("rba_decisions" in when.releases_on(d, text) for d in cal["rba_decisions"]) and when.releases_on(dt.date(2026, 12, 25), text) == [] and when.releases_on(cal["checked"], text) == []

def test_what_is_due_and_when():
    assert W.due(CAL, "2030-04-18", ["labour_force", "cpi"]) == [("labour_force", "2030-03", T("2030-04-18 11:30"))]
    assert W.due(CAL, "2030-05-07", ["rba_decisions"]) == [("rba_decisions", "2030-05-08", T("2030-05-07 14:30"))] and W.due(CAL, "2030-04-19", list(W.CLOCK)) == []

class Clock:
    def __init__(s, t): s.t, s.naps = T(t), []
    def now(s): return s.t
    def sleep(s, n): s.naps.append(n); s.t += pd.Timedelta(seconds=n)

def test_it_waits_until_a_minute_after_the_release_then_checks_each_minute():
    c = Clock("2030-04-18 10:00"); out = T("2030-04-18 11:34:30"); r = W.watch(W.due(CAL, "2030-04-18", ["labour_force"]), {}, c.now, c.sleep, lambda *a: c.t >= out)
    assert c.naps[0] == 91 * 60 and set(c.naps[1:]) == {60} and r == [("labour_force", "2030-03", T("2030-04-18 11:35"))]

def test_a_late_start_checks_at_once_and_a_missing_figure_ends_the_watch():
    c = Clock("2030-04-18 11:50"); assert W.watch(W.due(CAL, "2030-04-18", ["labour_force"]), {}, c.now, c.sleep, lambda *a: True)[0][2] == T("2030-04-18 11:50") and c.naps == []
    c = Clock("2030-04-18 11:00"); r = W.watch(W.due(CAL, "2030-04-18", ["labour_force"]), {}, c.now, c.sleep, lambda *a: False); assert r[0][2] is None and T("2030-04-18 12:15") <= c.t <= T("2030-04-18 12:16")
    assert W.watch([], {}) == []

def test_an_unreadable_source_counts_as_not_yet(monkeypatch):
    monkeypatch.setattr(W.rba, "get", lambda *a, **k: 1 / 0); assert W.is_out("rba_decisions", "2030-05-08", {}) is False

def test_the_watch_only_starts_the_ordinary_refresh():
    s = open(".github/workflows/release-watch.yml").read(); y = yaml.safe_load(s)
    assert y["permissions"] == {"contents": "read", "actions": "write"} and "gh workflow run daily.yml" in s and all(x["timezone"] == TZ for x in y[True]["schedule"])      # it cannot write data, so it cannot collide

# ---------- the decision on the day ----------
ROW = "<tr><th scope='row'>{}</th><td>{}</td><td>{}</td><td>x</td></tr>"
def page(*rows): return "<table>" + "".join(ROW.format(*r) for r in rows) + "<!--" + ROW.format("1 Jan 2031", "+9.00", "9.99") + "--></table>"
def f1(*steps, end="2030-05-06"): s = pd.Series({pd.Timestamp(d): v for d, v in steps}); return s.reindex(pd.date_range(s.index[0], end)).ffill()
OLD = [("3 Apr 2030", "0.00", "4.00"), ("6 Mar 2030", "+0.25", "4.00")]

@pytest.mark.parametrize("change,target,action", [("+0.25", "4.25", "raised"), ("0.00", "4.00", "held"), ("−0.25", "3.75", "cut")])
def test_the_outcome_shows_on_decision_day(change, target, action):
    from pipeline import plain
    c, note = rba.with_announced(f1(("2030-03-06", 4.0)), rba.decisions(page(("8 May 2030", change, target), *OLD))); assert c.index[-1] == pd.Timestamp("2030-05-08") and c.iloc[-1] == float(target)
    d = plain.rba_decision(c, pd.Timestamp("2030-05-07"), CAL, {}); assert (d["action"], d["date"], d["cash"]) == (action, "2030-05-07", float(target))

def test_the_decision_table_is_ignored_unless_it_agrees_with_table_f1():
    s = f1(("2030-03-06", 4.0)); f = lambda *rows: rba.with_announced(s, rba.decisions(page(*rows)))
    assert f(*OLD)[0] is s and f(("8 May 2030", "+0.25", "4.50"), *OLD)[0] is s                                  # nothing new; arithmetic wrong
    assert f(("8 May 2030", "+0.25", "4.25"), ("3 Apr 2030", "0.00", "3.75"))[0] is s and rba.with_announced(s, [])[0] is s        # history disagrees; no table
    assert f(("19 Jun 2030", "0.00", "4.25"), ("8 May 2030", "+0.25", "4.25"), *OLD)[0] is s

def test_new_schedules_are_watched_after_their_first_turn():
    from pipeline import watchdog as D
    good = {(r, w): [{"id": 1, "created_at": "2026-12-16T22:00:00Z", "conclusion": "success", "html_url": "u"}] for r, d in D.SCHEDULES.items() for w in d if w not in D.FIRST}
    runs = {**good, **{(r, w): [] for r, d in D.SCHEDULES.items() for w in d if w in D.FIRST}}
    assert D.check_runs(runs, pd.Timestamp("2026-12-17 10:00", tz="UTC")) == []
    late = {k: [{**v[0], "created_at": "2026-12-28T22:00:00Z"}] if v else v for k, v in runs.items()}
    assert {p["key"] for p in D.check_runs(late, pd.Timestamp("2026-12-29 10:00", tz="UTC"))} == {"late:tests.yml", "late:release-watch.yml"}
