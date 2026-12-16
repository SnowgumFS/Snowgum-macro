"""First-release partials model, on invented figures."""
import numpy as np, pandas as pd, pytest
from pipeline import gdp_firstprint as F, gdp_realtime as T, gdp_method2 as M

Q = pd.period_range("1990Q1", "2025Q4", freq="Q")

def rows(noise=0.0, offset=0.0, seed=0):
    r = np.random.default_rng(seed); R = pd.DataFrame(r.normal(0, 0.4, (len(Q), 7)), index=Q, columns=F.ALL7); R["trend"] = 0.5
    R["actual"] = R["trend"] + R[F.ALL7].sum(axis=1) - offset * R["construction"] + r.normal(0, 1, len(Q)) * noise; return R

def test_exact_parts_give_exact_growth_and_need_enough_history():
    E, _ = F.estimate(rows()); ok = E["tracker"].dropna()
    assert (ok - E["actual"].reindex(ok.index)).abs().max() < 1e-9 and ok.index[0] == Q[F.TRAIN]

def test_tracker_learns_that_one_part_does_not_pass_through():
    E, c = F.estimate(rows(0.05, offset=0.9)); e = lambda m: M.rmse((E["actual"] - E[m])["2012Q1":])
    assert e("tracker") < 0.1 < e("accounting") and c[Q[-1]][0]["construction"] == pytest.approx(0.1, abs=0.08)

def test_training_uses_only_earlier_quarters():
    R = rows(0.2); t = pd.Period("2015Q4", "Q"); S = R.copy(); S.loc[S.index > t, :] = 99.0
    assert F.estimate(R)[0].at[t, "tracker"] == F.estimate(S)[0].at[t, "tracker"]
    S = R.copy(); S.at[t, "actual"] = 99.0; assert F.estimate(R)[0].at[t, "tracker"] == F.estimate(S)[0].at[t, "tracker"]          # nor its own outcome

def test_a_missing_part_gives_no_estimate():
    R = rows(); R.at[Q[-1], "inventories"] = np.nan; assert np.isnan(F.estimate(R)[0]["tracker"].iloc[-1])

def sheet(tmp_path, names, kind="Seasonally Adjusted"):
    n = 12; h = [["", *names], ["Unit", *["$ Millions"] * len(names)], ["Series Type", *[kind] * len(names)]] + [["x"] + [""] * len(names)] * 7
    b = [[d, *[100.0 + i] * len(names)] for i, d in enumerate(pd.date_range("2020-03-01", periods=n, freq="3MS"))]
    f = tmp_path / "inv_2022Q4.xlsx"
    with pd.ExcelWriter(f) as w: pd.DataFrame(h + b).to_excel(w, sheet_name="Data1", header=False, index=False)
    return f

def test_table_reader_needs_exactly_one_match(tmp_path):
    pre, want, anyof, _ = F.FIND["inventories"]; a, b = "Inventories ;  Total (State) ;  Total (Industry) ;  Chain Volume Measures ;  TOTAL (SCP_SCOPE) ;", "Inventories ;  Total (State) ;  Mining ;  Chain Volume Measures ;  TOTAL (SCP_SCOPE) ;"
    s = F.table(sheet(tmp_path, [a, b]), want, anyof); assert s.iloc[-1] == 111 and s.index[-1] == pd.Period("2022Q4", "Q")
    for bad in ([b], [a, a.replace("Total (State)", "Total (State) ; Other")]):
        with pytest.raises(LookupError): F.table(sheet(tmp_path, bad), want, anyof)

def test_news_is_centred_on_earlier_normal_quarters():
    c = pd.Series(1.0, index=Q); c["2020Q1":"2021Q4"] = 40.0; c[Q[-1]] = 3.0; assert F.news_at(c, Q[-1]) == 2.0 and np.isnan(F.news_at(c, Q[5]))
