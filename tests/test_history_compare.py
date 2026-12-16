"""Estimate history, the comparison table, printing and usage counts. Invented figures."""
import datetime as dt, json, pathlib
import pandas as pd, pytest, yaml
from pipeline import history as H, compare as C

CAL = {"labour_force": {"2030-03": dt.date(2030, 4, 18)}, "cpi": {"2030-03": dt.date(2030, 4, 18)}, "gdp": {"2029Q4": dt.date(2030, 3, 6)}, "rba_decisions": [dt.date(2030, 4, 2), dt.date(2030, 5, 7)]}
def G(p, q="2030Q1", m="a", src="blended", **k): return {"status": "ok", "source": src, "horizons": {"now": {"target": q, "point": p, "lo": p - .3, "hi": p + .3, "model": m, "yoy": 1.2, **k}}}

def test_each_day_keeps_its_last_published_estimate_and_old_days_never_change(tmp_path):
    f = tmp_path / "h.json"
    for d, p in (("2030-04-01", .4), ("2030-04-02", .35), ("2030-04-02", .31)): g = H.update(G(p), CAL, d, f)
    R = json.loads(f.read_text()); assert [(r["date"], r["point"]) for r in R] == [("2030-04-01", .4), ("2030-04-02", .31)]
    assert g["history"]["rows"][-1][:2] == ["2030-04-02", .31] and set(R[0]) == {"date", "quarter", "point", "lo", "hi", "model", "inputs"}      # nothing about inputs beyond public or blended
    before = f.read_text(); H.update({"status": "error"}, CAL, "2030-04-03", f); assert f.read_text() == before

def test_the_line_starts_after_a_change_of_method_and_says_so(tmp_path):
    f = tmp_path / "h.json"
    for d, p, m in (("2030-03-30", .9, "old"), ("2030-04-01", .4, "a"), ("2030-04-19", .3, "a")): g = H.update(G(p, m=m), CAL, d, f)
    h = g["history"]; assert [r[1] for r in h["rows"]] == [.4, .3] and h["before"] == {"date": "2030-03-30", "point": .9}
    assert h["releases"] == [{"date": "2030-04-02", "label": "RBA"}, {"date": "2030-04-18", "label": "Jobs and Inflation"}]           # only official releases inside the line, never a later one

def test_a_release_due_today_is_marked_only_once_it_is_in_the_data(tmp_path):
    f = tmp_path / "h.json"; H.update(G(.4), CAL, "2030-04-01", f); m = lambda day, **seen: [x["label"] for x in H.update(G(.4), CAL, day, f, seen)["history"]["releases"]]
    assert m("2030-04-18", labour_force="2030-02", cpi="2030-02") == ["RBA"] and m("2030-04-18", labour_force="2030-03", cpi="2030-02") == ["RBA", "Jobs"] and m("2030-04-18", labour_force="2030-03", cpi="2030-03") == ["RBA", "Jobs and Inflation"]
    assert m("2030-05-07", labour_force="2030-03", cpi="2030-03", rba="2030-04-02") == ["RBA", "Jobs and Inflation"] and m("2030-05-07", rba="2030-05-07")[-1] == "RBA" and len(m("2030-05-07", rba="2030-05-07")) == 3

def test_a_quarter_is_followed_from_forecast_to_nowcast(tmp_path):
    f = tmp_path / "h.json"; a = G(.4); a["horizons"]["next"] = {"target": "2030Q2", "point": .5, "model": "a"}; H.update(a, CAL, "2030-04-01", f)
    h = H.update(G(.45, "2030Q2", src="public"), CAL, "2030-04-03", f)["history"]; assert [r[1] for r in h["rows"]] == [.5, .45] and h["public_days"] == ["2030-04-03"]

def test_the_recovered_history_matches_the_published_figures():
    R = json.loads(H.FILE.read_text()); d = {(r["date"], r["quarter"]): r for r in R}
    assert d[("2026-12-02", "2026Q4")]["point"] == 0.41 and d[("2026-12-03", "2026Q4")]["point"] == 0.25 and d[("2026-12-16", "2026Q4")]["point"] == 0.22
    assert all(set(r) == {"date", "quarter", "point", "lo", "hi", "model", "inputs"} for r in R) and len(d) == len(R)

E = {"measure": "gdp", "basis": "annual", "period": "2030Q1", "value": 1.6, "publisher": "P", "edition": "E", "date": dt.date(2030, 2, 1), "link": "https://x.test", "expires": dt.date(2030, 5, 1)}
OUT = {"gdp": G(.3), "latest": {"gdp_qoq": {"period": "2029Q4", "value": .2}, "unemployment_rate": {"period": "2030-02", "value": 4.865}, "trimmed_mean_annual": {"period": "2030-02", "value": 3.1}}, "banner": {"gdp_annual": {"period": "2029Q4", "value": 1.9}}}

def test_like_is_compared_with_like():
    f = lambda **k: C.build(OUT, "2030-04-01", [{**E, **k}])
    assert f()[0]["ours"] == 1.2 and f()[0]["latest"] == {"value": 1.9, "period": "2029Q4"} and f(basis="quarterly")[0]["ours"] == .3 and f(basis="quarterly")[0]["latest"]["value"] == .2
    assert f(period="2030Q4")[0]["ours"] is None and f(measure="unemployment", basis="level")[0]["ours"] is None                       # another period, or something we do not forecast
    assert C.build({**OUT, "gdp": {"status": "error"}}, "2030-04-01", [E])[0]["ours"] is None

def test_expired_unfinished_or_mislabelled_entries_disappear():
    f = lambda today="2030-04-01", **k: len(C.build(OUT, today, [{**E, **k}]))
    assert f() == 1 and f("2030-04-30") == 1 and f("2030-05-01") == 0 and f("2030-01-01") == 0 and f(link="") == 0 and f(basis="level") == 0 and f(measure="wages") == 0

def test_the_real_comparisons_are_complete_and_dated():
    X = yaml.safe_load(open(C.FILE)); assert X and all(C.valid(e) for e in X)
    assert {(e["measure"], e["value"]) for e in X if e["publisher"] == "Reserve Bank of Australia" and str(e["date"]) == "2026-11-03"} <= {("gdp", 1.6), ("unemployment", 4.7), ("trimmed_mean", 3.6)}

def test_print_summary_holds_sources_date_and_advice_warning():
    t = open("web/dashboard.template.html").read(); p = t[t.index('<div class="po">'):t.index("</main>")]
    for x in ('id="pdate"', "Sources.", "General advice warning.", "objectives, financial situation or needs", "Corporate Authorised Representative (No. 001001581) of Peter Vickers Insurance Brokers Pty Ltd, AFSL 229302"): assert x in p
    assert "@media print" in t and "size:A4" in t and "details,.foot button" in t

def test_usage_counts_pass_only_fixed_names_and_store_nothing():
    e = open("web/embed.js").read(); assert 'card_open: ["gdp", "tay", "mct", "sah"], print: ["page"]' in e and "catch (err)" in e
    for x in ("document.cookie", "localStorage", "sessionStorage", "navigator.", "XMLHttpRequest", "sendBeacon", "fbq"): assert x not in e
