import numpy as np, pandas as pd, pytest
from pipeline import inflation_mct as M, inflation_trend as U

def synthetic(n=150, seed=1):
    """Groups with different persistence; headline = fixed-weight sum. The multivariate trend should track the true aggregate trend."""
    rng = np.random.default_rng(seed); idx = pd.period_range("1987Q1", periods=n, freq="Q")
    w = rng.dirichlet(np.ones(len(M.GROUPS)) * 3)
    series, true_tr = {}, 0
    for i, g in enumerate(M.GROUPS):
        noisy = i % 2 == 0
        tau = 2.5 + np.cumsum(rng.normal(0, 0.05 if noisy else 0.2, n))
        ann = tau + rng.normal(0, 3.0 if noisy else 0.5, n)
        series[g] = pd.Series(((1 + ann / 100) ** 0.25 - 1) * 100, index=idx)
        true_tr = true_tr + w[i] * tau
    series[M.HEADLINE] = sum(w[i] * series[g] for i, g in enumerate(M.GROUPS))
    return series, w, pd.Series(true_tr, index=idx)

def test_weights_are_recovered_from_the_aggregation():
    series, w, _ = synthetic()
    Y = pd.DataFrame({g: series[g] for g in M.GROUPS})
    est, fit = M.weights_at(Y, series[M.HEADLINE], Y.index[-1])
    assert np.allclose(est.values, w, atol=0.02) and fit < 1e-6

def test_multivariate_trend_beats_the_raw_headline_as_a_trend_estimate():
    series, w, true_tr = synthetic()
    out = M.build(series)
    mct = out["_series"]
    head = U.annualise(series[M.HEADLINE], 4).reindex(mct.index)
    e_m = np.sqrt(np.mean((mct - true_tr.reindex(mct.index)) ** 2)); e_h = np.sqrt(np.mean((head - true_tr.reindex(mct.index)) ** 2))
    assert e_m < 0.6 * e_h
    assert abs(sum(s["contribution"] for s in out["sectors"]) - out["trend"]) < 0.05 and len(out["sectors"]) == 11

def test_label_matching_is_exact():
    rows = []
    for name in ["Housing", "Housing excluding something", "All groups CPI"]:
        rows.append({"MEASURE: M": "2: Percentage change from previous period", "INDEX: I": f"1: {name}", "TSEST: T": "20: Seasonally Adjusted",
                     "REGION: R": "50: Weighted average", "FREQ: F": "Q: Quarterly", "TIME_PERIOD: t": "2026-Q3", "OBS_VALUE: v": 1.0})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    s, ident = M._pick(raw, "Housing")
    assert "Housing excluding" not in ident

def test_daily_attaches_a_comparison_or_an_error_without_failing(monkeypatch):
    series, w, _ = synthetic()
    monkeypatch.setattr(M, "fetch", lambda: (series, {g: g for g in series}, {g: "SA" for g in series}))
    tm = U.annualise(series[M.HEADLINE], 4) * 0 + series[M.HEADLINE]
    out = U.build(tm)
    m = U.multivariate(tm, out)
    assert m["status"] == "ok" and m["compare"]["n_quarters"] > 40
    assert m["compare"]["headline"]["multivariate"]["n"] == m["compare"]["headline"]["univariate"]["n"]
    monkeypatch.setattr(M, "fetch", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert U.multivariate(tm, out)["status"] == "error"

def test_real_time_seasonal_adjustment_removes_a_fixed_quarterly_pattern():
    idx = pd.period_range("2000Q1", periods=60, freq="Q"); rng = np.random.default_rng(3)
    pattern = np.array([1.5, -0.5, -0.5, -0.5])
    y = pd.Series(0.7 + pattern[(idx.quarter - 1)] + rng.normal(0, 0.05, 60), index=idx)
    sa = M.deseasonalise(y)
    assert sa.iloc[-20:].std() < 0.15 and abs(sa.iloc[-20:].mean() - 0.7) < 0.1
    y2 = y.copy(); y2.iloc[-1] = 9.0
    assert np.allclose(M.deseasonalise(y2).iloc[:-1], sa.iloc[:-1])          # real time: the last value changes nothing before it

def test_pick_prefers_the_original_series():
    rows = []
    for ts in ("10: Original", "20: Seasonally Adjusted"):
        rows.append({"MEASURE: M": "2: Percentage change from previous period", "INDEX: I": "20004: Housing", "TSEST: T": ts,
                     "REGION: R": "50: Weighted average of eight capital cities", "FREQ: F": "Q: Quarterly", "TIME_PERIOD: t": "2026-Q3", "OBS_VALUE: v": 1.0})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    s, ident = M._pick(raw, "Housing")
    assert "Original" in ident

def test_fetch_turns_index_numbers_into_quarterly_changes(monkeypatch):
    rows = []
    for name in M.GROUPS + [M.HEADLINE]:
        for t, v in (("2026-Q1", 100.0), ("2026-Q2", 101.0), ("2026-Q3", 102.01)):
            rows.append({"MEASURE: M": "1: Index Numbers", "INDEX: I": f"1: {name}", "TSEST: T": "10: Original",
                         "REGION: R": "50: Weighted average of eight capital cities", "FREQ: F": "Q: Quarterly", "TIME_PERIOD: t": t, "OBS_VALUE: v": v})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    monkeypatch.setattr(M.abs_api, "fetch_csv", lambda flow, key, start="1976": ("u", raw))
    series, idents, basis = M.fetch()
    assert np.allclose(series["Housing"].values, [1.0, 1.0]) and basis["Housing"] == "ORIG"

def test_groups_are_taken_from_the_data_when_names_change(monkeypatch):
    rows = []
    labels = [("10001", "All groups CPI")] + [(f"200{n:02d}", f"Group {n}") for n in range(1, 12)] + [("40001", "Milk")]
    for code, name in labels:
        for t, v in (("2026-Q1", 100.0), ("2026-Q2", 101.0)):
            rows.append({"MEASURE: M": "1: Index Numbers", "INDEX: I": f"{code}: {name}", "TSEST: T": "10: Original",
                         "REGION: R": "50: Australia", "FREQ: F": "Q: Quarterly", "TIME_PERIOD: t": t, "OBS_VALUE: v": v})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    monkeypatch.setattr(M.abs_api, "fetch_csv", lambda flow, key, start="1976": ("u", raw))
    series, idents, basis = M.fetch()
    assert set(series) == {f"Group {n}" for n in range(1, 12)} | {M.HEADLINE} and "Milk" not in series

def test_a_group_that_shares_its_name_with_a_class_is_picked_by_code(monkeypatch):
    rows = []
    labels = [("10001", "All groups CPI")] + [(f"200{n:02d}", f"Group {n}") for n in range(1, 11)] + [("20011", "Education"), ("131180", "Education")]
    for code, name in labels:
        for t, v in (("2026-Q1", 100.0), ("2026-Q2", 101.0)):
            rows.append({"MEASURE: M": "1: Index Numbers", "INDEX: I": f"{code}: {name}", "TSEST: T": "10: Original",
                         "REGION: R": "50: Australia", "FREQ: F": "Q: Quarterly", "TIME_PERIOD: t": t, "OBS_VALUE: v": v if code != "131180" else 2 * v})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    monkeypatch.setattr(M.abs_api, "fetch_csv", lambda flow, key, start="1976": ("u", raw))
    series, idents, basis = M.fetch()
    assert "20011" in idents["Education"] and len(series) == 12
