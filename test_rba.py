import pandas as pd, pytest
from pipeline import rba

# Layout modelled on the RBA statistical-table CSV: header rows, a "Series ID" row, then dated data rows.
# The series IDs are the ones the live file listed on 30 Nov 2026; titles and values here are test fixtures.
CSV = (
    "F1 INTEREST RATES AND YIELDS,,,\n"
    "Title,Cash Rate Target,Cash Rate Target change,Interbank Overnight Cash Rate\n"
    "Frequency,Daily,Daily,Daily\n"
    "Units,Per cent per annum,Per cent per annum,Per cent per annum\n"
    "Series ID,FIRMMCRTD,FIRMMCCRT,FIRMMCRID\n"
    "03-Nov-2026,4.60,,4.58\n"
    "04-Nov-2026,4.85,0.25,4.83\n"
    "05-Nov-2026,4.85,,4.84\n"
).encode()

def _patch(monkeypatch):
    class R: content = CSV
    monkeypatch.setattr(rba, "get", lambda url: R())

def test_reads_the_right_column_and_latest_value(monkeypatch):
    _patch(monkeypatch)
    raw, s, ident = rba.fetch_series("x", "FIRMMCRTD", "Cash Rate Target")
    assert s.iloc[-1] == 4.85 and s.index[-1] == pd.Timestamp("2026-11-05") and ident.startswith("FIRMMCRTD")
    assert len(s) == 3 and s.iloc[0] == 4.60

def test_stops_if_title_does_not_match(monkeypatch):
    _patch(monkeypatch)
    with pytest.raises(RuntimeError, match="title is"):
        rba.fetch_series("x", "FIRMMCRID", "Cash Rate Target")

def test_error_lists_ids_with_titles(monkeypatch):
    _patch(monkeypatch)
    with pytest.raises(RuntimeError, match=r"FIRMMCRTD = Cash Rate Target"):
        rba.fetch_series("x", "FIRMMCRT", "Cash Rate Target")
