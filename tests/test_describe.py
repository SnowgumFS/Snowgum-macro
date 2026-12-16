"""The page describes the model really in use, whichever that is."""
from pipeline import describe as D, gdp_live as GL

def test_every_model_that_could_be_the_headline_has_a_description():
    for m in GL.CANDIDATES: assert D.model(m, "blended") and D.model(m, "public")
    assert D.model("something_new", "blended") is None

def test_surveys_are_named_only_when_they_are_in_the_index():
    cfg = {"cap": 0.3, "indicators": {"a": {"group": "pmi"}, "b": {"group": "labour"}, "c": {"group": "housing_credit"}}}
    assert D.model("trend_adj", "blended", cfg, {"b", "c"}) == "Starts from recent average growth (the simple trend) and moves it up or down with an index of purchasing managers’ surveys, jobs data, and housing and credit data, by no more than 0.3 points."
    assert "purchasing" not in D.model("trend_adj", "public", cfg, {"b", "c"}) and "purchasing" not in D.model("trend_adj", "public")

def test_the_parts_table_says_whether_it_feeds_the_estimate():
    g = lambda m: {"source": "blended", "horizons": {"now": {"model": m}, "next": {"model": "trend_adj"}}}
    a, b = D.build(g("trend_adj")), D.build(g("components")); assert not a["parts_used"] and "do not feed" in a["parts"] and "do not feed today" in a["inputs"]
    assert b["parts_used"] and "feed at least one" in b["parts"] and "each part of spending" in b["now"]

def test_range_record_uses_only_errors_known_at_the_time():
    import numpy as np
    xs = [1990 + i / 4 for i in range(110)]; r = np.random.default_rng(1); e = r.normal(0, .4, 110); e[60:] *= 5                 # errors suddenly five times larger
    f = lambda e: GL.range_record({"backtest": {"actual": [[x, 0.5 + v] for x, v in zip(xs, e)], "models": {"now": [[x, 0.5] for x in xs]}}}, pandemic=(0, 0))["now"]
    assert f(e)["n"] == 70 and f(e)["share"] < f(r.normal(0, .4, 110))["share"] and 0.55 < f(r.normal(0, .4, 110))["share"] < 0.85 and GL.range_record({}) == {}
