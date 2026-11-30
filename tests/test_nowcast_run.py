import numpy as np, pandas as pd, pytest
from pipeline import nowcast_run as r
from tests.test_nowcast import make

def test_run_models_end_to_end_on_synthetic_data():
    g, panel, specs = make(quarters=122)
    gp = g.iloc[:120]
    today = pd.Timestamp("2020-03-05")
    res = r.run_models(gp, panel, specs, today, start=pd.Period("2010Q1", "Q"), loo=("good1",))
    t = r.text(res, "synthetic GDP")
    for h in r.HORIZONS:
        info, bt = res["horizons"][h]
        assert info["n"] >= 40 and np.isfinite(info["scores"]["all scored quarters"]["rel_rmse"])
        if h != "next":                                              # in this synthetic world only current information is informative
            assert info["scores"]["all scored quarters"]["rel_rmse"] < 1
        assert "good1" in info["without"] and f"===== {h.upper()}" in t
    live = res["live"]
    assert set(live) == {"prev", "now", "next"} and live["prev"]["target"] == "2020Q1"
    for v in live.values():
        assert v["lo80"] < v["point"] < v["hi80"] and abs(sum(v["weights"].values()) - 1) < 1e-2
    assert "LIVE ESTIMATES" in t and "WITHOUT good1" in t

def test_pandemic_quarters_are_excluded_from_the_ex_pandemic_score():
    idx = pd.period_range("2015Q1", periods=40, freq="Q")
    rng = np.random.default_rng(0); a = 0.5 + rng.normal(0, 0.2, 40)
    bt = pd.DataFrame({"actual": a, "model": a + rng.normal(0, 0.1, 40), "bench": 0.5, "n_ind": 3, "weights": [{}] * 40}, index=idx)
    bt.loc[pd.Period("2020Q2", "Q"), "actual"] = -7.0
    s = r.score_windows(bt)
    assert s["excluding 2020Q1-2021Q4 (pandemic)"]["n"] == 40 - 8
    assert s["all scored quarters"]["rmse"] > s["excluding 2020Q1-2021Q4 (pandemic)"]["rmse"]
