import io, numpy as np, pandas as pd
from pipeline import components as c

def fake(resid=0.0, drop=None):
    rng = np.random.default_rng(1); q = pd.period_range("2015Q1", periods=30, freq="Q")
    comps = {k: rng.normal(0.1, 0.3, 30) for _, k, _ in [("a", "FCE", "PHS")]}
    rows = []
    vals = {}
    for label, item, sec in c.COMPONENTS:
        vals[(item, sec)] = rng.normal(0.1, 0.3, 30)
    gdp = sum(vals.values()) + resid
    def add(measure, item, sec, v, unit):
        for t, x in zip(q, v):
            rows.append({"MEASURE: Measure": f"{measure}: m", "DATA_ITEM: Data Item": f"{item}: i", "SECTOR: Sector": f"{sec}: s",
                         "TSEST: Adjustment Type": "20: SA", "UNIT_MEASURE: Unit": unit, "TIME_PERIOD: Time Period": str(t).replace("Q", "-Q"), "OBS_VALUE: Value": x})
    for (item, sec), v in vals.items():
        if drop != item: add("TCH", item, sec, v, "IP: pts")
    add("PCT_VCH", "GPM", "SSS", gdp, "PCT: pct")
    return c.load(pd.DataFrame(rows).to_csv(index=False).encode())

def test_components_that_add_up_pass():
    res = c.identity(fake()); out = c.text(res)
    assert not res["missing"] and "PASS" in out and res["table"]["resid"].abs().max() < 1e-9

def test_components_that_do_not_add_up_fail_loudly():
    res = c.identity(fake(resid=0.5)); assert "FAIL" in c.text(res)

def test_a_missing_component_is_reported_not_skipped():
    res = c.identity(fake(drop="IST")); assert "change in inventories" in res["missing"] and "MISSING" in c.text(res)

def test_one_decimal_rounding_alone_does_not_fail_the_identity():
    df = fake()
    m = df["MEASURE: Measure"].str.startswith(("TCH", "PCT_VCH")); df.loc[m, "_v"] = df.loc[m, "_v"].round(1)
    res = c.identity(df); assert "PASS" in c.text(res), c.text(res)

def test_a_biased_component_fails_even_with_rounding():
    assert "FAIL" in c.text(c.identity(fake(resid=0.3)))
