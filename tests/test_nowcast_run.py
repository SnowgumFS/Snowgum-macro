import numpy as np, pandas as pd, pytest
from pipeline import nowcast_run as r
from tests.test_nowcast import make

def test_run_models_end_to_end_on_synthetic_data():
    g, panel, specs = make(quarters=122)
    specs = {k: {**v, "group": "good" if k.startswith("good") else "noise"} for k, v in specs.items()}
    gp = g.iloc[:119]                       # GDP published to 2019Q3; on 20 Jan 2020 the Dec quarter has ended but is unpublished
    today = pd.Timestamp("2020-01-20")
    specs["good1"]["alias"] = None
    res = r.run_models(gp, panel, specs, today, start=pd.Period("2012Q1", "Q"), loo=("good1",), profile_offsets=(-107, -16, 60),
                       variants={**{k: v for k, v in r.VARIANTS.items() if k != "nab_only"}, "nab_only": dict(r.VARIANTS["nab_only"], only=("good1",))})
    t = r.text(res, "synthetic GDP")
    agg = [v for v in r.VARIANTS if not r.VARIANTS[v].get("components")]          # the component model needs ANA_EXP targets; tested separately
    assert set(res["horizons"]) == set(agg)
    for v in agg:
        for h in r.HORIZONS:
            info, bt = res["horizons"][v][h]
            assert info["n"] >= 20 and "all" in info["yoy"] and f"===== {h.upper()} / {v.upper()}" in t
        live = res["live"][v]
        assert set(live) == {"prev", "now", "next"} and live["prev"]["target"] == "2019Q4" and live["now"]["target"] == "2020Q1"
        for x in live.values():
            assert x["lo80"] < x["point"] < x["hi80"] and np.isfinite(x["yoy"])
    for v in r.PROFILE_VARIANTS:
        assert list(res["profile"][v].index) == [-107, -16, 60]
    assert "good1" in res["horizons"]["combo_trend"]["prev"][0]["without"] and "ACCURACY BY DATE" in t and "YEAR-ON-YEAR" in t
    assert "BENCHMARK LADDER" in t and res["horizons"]["combo_trend"]["prev"][0]["scores"]["all scored quarters"]["rel_rmse"] < 1

def test_pandemic_quarters_are_excluded_from_the_ex_pandemic_score():
    idx = pd.period_range("2015Q1", periods=40, freq="Q")
    rng = np.random.default_rng(0); a = 0.5 + rng.normal(0, 0.2, 40)
    bt = pd.DataFrame({"actual": a, "model": a + rng.normal(0, 0.1, 40), "bench": 0.5, "n_ind": 3, "weights": [{}] * 40}, index=idx)
    bt.loc[pd.Period("2020Q2", "Q"), "actual"] = -7.0
    s = r.score_windows(bt)
    assert s["excluding 2020Q1-2021Q4 (pandemic)"]["n"] == 40 - 8
    assert s["all scored quarters"]["rmse"] > s["excluding 2020Q1-2021Q4 (pandemic)"]["rmse"]
