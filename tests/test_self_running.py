"""The parts that keep the dashboard running without a person: the ABS dates, the link to the Bank's statement, the verdict and the downloads."""
import csv, json, pathlib, shutil
import pandas as pd, pytest, yaml
from pipeline import release_dates as R, plain, downloads, build

CAL = pathlib.Path("config/release_calendar.yaml")
D = lambda s: pd.Timestamp(s).date()

def test_new_and_moved_dates_are_written_and_nothing_else_changes(tmp_path):
    f = tmp_path / "c.yaml"; f.write_text("# note\nchecked: 2026-12-16\nlabour_force:\n  \"2026-12\": 2027-01-21\ncpi:\n  \"2026-11\": 2027-01-06\ngdp:\n  \"2026Q4\": 2027-03-03\nrba_decisions: [2027-02-09]\n")
    done = R.update(f, "2026-12-22", {"gdp": {"2027Q1": D("2027-06-02"), "2026Q4": D("2027-03-04")}, "labour_force": {"2026-12": D("2027-01-21")}, "cpi": {"2026-12": D("2027-01-27")}})
    c = yaml.safe_load(f.read_text()); assert len(done) == 3 and c["gdp"] == {"2026Q4": D("2027-03-04"), "2027Q1": D("2027-06-02")} and c["cpi"]["2026-12"] == D("2027-01-27")
    assert c["labour_force"] == {"2026-12": D("2027-01-21")} and c["rba_decisions"] == [D("2027-02-09")] and f.read_text().startswith("# note") and c["checked"] == D("2026-12-22")
    assert R.update(f, "2026-12-22", {"gdp": {"2027Q1": D("2027-06-02")}}) == [] and R.update(f, "2026-12-22", {}) == []

def test_dates_that_cannot_be_right_are_refused(tmp_path):
    f = tmp_path / "c.yaml"; shutil.copy(CAL, f); before = f.read_text()
    assert R.update(f, "2026-12-22", {"gdp": {"2027Q1": D("2027-04-02")}, "cpi": {"2027-05": D("2027-06-27")}, "labour_force": {"2026-11": D("2026-12-18")}}) == []       # far too early, a Sunday, already released
    assert f.read_text() == before

def test_the_real_calendar_file_can_be_extended(tmp_path):
    f = tmp_path / "c.yaml"; shutil.copy(CAL, f); old = yaml.safe_load(CAL.read_text())
    R.update(f, "2026-12-22", {"gdp": {"2030Q1": D("2030-06-05")}}); new = yaml.safe_load(f.read_text()); assert new["gdp"].pop("2030Q1") == D("2030-06-05")
    assert {k: v for k, v in new.items() if k != "checked"} == {k: v for k, v in old.items() if k != "checked"}

PAGE = """<ul><li><a href="/media-releases/2027/mr-27-04.html">Payments System Board Update</a> <span>10 February 2027</span></li>
<li><a href="/media-releases/2027/mr-27-03.html"><span>Statement by the Monetary Policy Board: Monetary Policy Decision</span></a> <span class="date">9 February 2027</span></li>
<li><a href="/media-releases/2027/mr-27-02.html">Something else</a> <span>2 February 2027</span></li></ul>"""
def test_the_statement_is_found_by_title_and_its_own_date():
    pages = {"/media-releases/2027/": PAGE, "/media-releases/2027/mr-27-03.html": "<h1>Statement</h1><p>Date <time>9&nbsp;February 2027</time></p>"}; asked = []
    read = lambda u: asked.append(u) or pages[u.replace("https://www.rba.gov.au", "")]
    assert R.rba_statement("2027-02-09", read) == "https://www.rba.gov.au/media-releases/2027/mr-27-03.html" and len(asked) == 2      # other releases are never opened
    assert R.rba_statement("2027-02-10", read) is None and R.rba_statement("2027-03-23", read) is None

def test_a_decision_without_a_typed_statement_still_links_to_it():
    cash = pd.Series([4.85] * 40, index=pd.date_range("2027-01-20", periods=40)); cal = {"rba_decisions": [D("2027-02-09")], "labour_force": {"x": D("2027-03-01")}, "cpi": {"x": D("2027-03-01")}}
    d = plain.rba_decision(cash, "2027-02-12", cal, {}, lambda x: "https://www.rba.gov.au/" + x); assert d["says"] is None and d["source"].endswith("2027-02-09") and d["action"] == "held"
    assert all(c["ok"] for c in plain.checks(d, {**cal, "rba_decisions": [D("2027-02-09"), D("2027-03-23")]}, "2027-02-12"))
    d = plain.rba_decision(cash, "2027-02-12", cal, {}); assert not plain.checks(d, cal, "2027-02-12")[1]["ok"]          # nothing typed and nothing found: still flagged

def out(point=0.22, trend=0.45, infl=3.8, m3=4.5, av=4.81, la=4.16, cash=4.85, odds=25):
    return {"gdp": {"status": "ok", "horizons": {"now": {"target": "2026Q4", "point": point, "trend": trend, "fall_odds": {"pct": odds, "usual": 6}}}}, "inflation_trend": {"status": "ok", "trend": infl, "momentum": {"m3": m3}},
            "sahm": {"watch": {"av": av, "la": la}, "calibrated": {"thr": 1.0}}, "taylor": {"range": {"low": 5.1, "high": 6.1}}, "latest": {"cash_rate_target": {"value": cash}}}
def test_the_verdict_follows_the_figures():
    v = plain.verdict(out()); w = {k: t["word"] for k, t in v["tiles"].items()}
    assert v["headline"] == "Growth looks weak while inflation is too high." and w == {"growth": "Weak", "inflation": "Too high", "jobs": "Softening", "rates": "Below the rule"}
    assert plain.verdict(out(point=0.40))["tiles"]["growth"]["word"] == "At risk" and plain.verdict(out(point=0.40, odds=5))["tiles"]["growth"]["word"] == "Normal"
    assert plain.verdict(out(point=0.6, odds=5, infl=2.4))["headline"].startswith("Growth looks strong and inflation is inside") and plain.verdict(out(cash=5.5))["tiles"]["rates"]["word"] == "In line"
    assert [plain.verdict(out(av=4.16 + x))["tiles"]["jobs"]["word"] for x in (0.1, 0.5, 0.8, 1.0)] == ["Steady", "Softening", "Weakening", "Falling fast"]
def test_every_mix_has_words_and_missing_data_has_none():
    assert set(plain.SAY) == {(g, i) for g in ("weak", "steady", "strong") for i in ("above", "inside", "below")}
    x = out(); x["gdp"] = {"status": "error"}; v = plain.verdict(x); assert v["headline"] is None and "growth" not in v["tiles"] and "inflation" in v["tiles"]
    assert not any(b in " ".join(a + b for a, b in plain.SAY.values()).lower() for b in ("you should", "will cut", "will raise", "invest", "borrow"))        # general information, never advice or a forecast of decisions

def test_downloads_and_methods_come_from_the_published_file(tmp_path):
    d = json.load(open("docs/data/dashboard.json")); got = downloads.write(d, tmp_path / "csv", tmp_path / "M.md"); assert {"sahm_rule.csv", "gdp_backtest.csv", "core_inflation_trend.csv"} <= set(got)
    r = list(csv.DictReader(open(tmp_path / "csv/sahm_rule.csv"))); assert r[-1]["month"] == d["sahm"]["watch"]["last"]
    b = {x["quarter"]: x for x in csv.DictReader(open(tmp_path / "csv/gdp_backtest.csv"))}; q = d["latest"]["gdp_qoq"]; assert float(b[q["period"]]["published_qoq_pct"]) == round(q["value"], 2)
    m = (tmp_path / "M.md").read_text(); assert "None" not in m and "nan" not in m.lower().split() and "Diebold-Mariano" in m

def test_okun_range_is_worked_out_from_the_rule():
    i = dict(rstar=1.0, nairu=4.9, pi=3.8, u=4.83, pit=2.5, okun=2.0, cash=4.85); a = yaml.safe_load(open("config/assumptions.yaml")); o = build.okun_check(i, a)
    assert o["base"] == 5.59 and o["at_low"] == round(5.45 + 2.8 * 0.07, 2) and o["at_high"] == round(5.45 + 3.7 * 0.07, 2) and build.okun_check(i, {"okun": {"value": 2}}) is None
