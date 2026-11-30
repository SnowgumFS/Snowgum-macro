import numpy as np, pandas as pd, pytest
from pipeline import crosscheck as c

def test_parse_quarter():
    assert c.parse_quarter("2000 Q1") == pd.Period("2000Q1", "Q")

def test_gdp_yoy_compounds_four_quarters():
    g = pd.Series([1.0, 1.0, 1.0, 1.0, 0.5], index=pd.period_range("2020Q1", periods=5, freq="Q"))
    y = c.gdp_yoy(g)
    assert y.iloc[3] == pytest.approx((1.01 ** 4 - 1) * 100) and y.iloc[4] == pytest.approx((1.01 ** 3 * 1.005 - 1) * 100)

def test_hours_yoy_needs_full_quarters_and_compares_with_a_year_earlier():
    m = pd.Series(100.0, index=pd.period_range("2020-01", periods=19, freq="M"))   # 2021Q3 has only one month
    m.iloc[12:15] = 110.0                                         # 2021Q1 is 10% above 2020Q1
    y = c.hours_yoy(m)
    assert y[pd.Period("2021Q1", "Q")] == pytest.approx(10.0) and pd.Period("2021Q3", "Q") not in y.index   # the one-month quarter is left out

def test_compare_flags_big_gaps():
    idx = pd.period_range("2020Q1", periods=6, freq="Q")
    a = pd.Series([1, 2, 3, 4, 5, 6.0], index=idx); b = a.copy(); b.iloc[2] = 4.0
    text, d = c.compare(a, b, "x")
    assert "correlation" in text and "differing by more than 0.5 pts: 1" in text and d["diff"].abs().max() == pytest.approx(1.0)
