"""The comparison of our Sahm code with the Fed's published series, including days when FRED cannot be read. Invented figures."""
import json
import numpy as np, pandas as pd, pytest
from pipeline import verify as V
from pipeline.models import sahm

U = pd.Series(4 + np.sin(np.arange(120) / 9), index=pd.period_range("2017-01", periods=120, freq="M"))
def refuse(sid): raise RuntimeError(f"GET failed after 4 tries: {sid} (HTTP 403)")
def fred(ref): return lambda sid: U if sid == "UNRATE" else ref

@pytest.fixture(autouse=True)
def record(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "SAHM_RECORD", tmp_path / "archive/sahm_check.json"); return V.SAHM_RECORD

def compare(monkeypatch, day="2027-01-01"):
    monkeypatch.setattr(V, "_fred", fred(sahm(U, include_current=False)["sahm"])); return V.check_sahm_vs_fred(day)

def test_a_comparison_that_passes_is_recorded(monkeypatch):
    chk, inc = compare(monkeypatch)
    assert chk["ok"] and chk["critical"] and inc is False and json.loads(V.SAHM_RECORD.read_text())["verified_on"] == "2027-01-01"

def test_fred_unreadable_uses_the_last_comparison_and_says_so(monkeypatch):
    compare(monkeypatch); before = V.SAHM_RECORD.read_text(); monkeypatch.setattr(V, "_fred", refuse)
    chk, inc = V.check_sahm_vs_fred("2027-01-31")
    assert chk["ok"] and inc is False and "could not be read today" in chk["detail"] and "2027-01-01" in chk["detail"]
    assert V.SAHM_RECORD.read_text() == before                                   # the date of the real comparison never moves

def test_an_old_comparison_is_flagged_but_does_not_stop_publication(monkeypatch):
    compare(monkeypatch); monkeypatch.setattr(V, "_fred", refuse); chk, _ = V.check_sahm_vs_fred("2027-02-01")
    assert not chk["ok"] and not chk["critical"]

def test_changed_code_or_no_record_stops_publication_when_fred_is_unreadable(monkeypatch):
    monkeypatch.setattr(V, "_fred", refuse); chk, _ = V.check_sahm_vs_fred("2027-01-02"); assert not chk["ok"] and chk["critical"]
    compare(monkeypatch); monkeypatch.setattr(V, "_fred", refuse); monkeypatch.setattr(V, "_sahm_code", lambda: "other")
    chk, _ = V.check_sahm_vs_fred("2027-01-02"); assert not chk["ok"] and chk["critical"]

def test_a_real_mismatch_still_stops_publication_and_is_not_recorded(monkeypatch):
    monkeypatch.setattr(V, "_fred", fred(sahm(U)["sahm"] + 1)); chk, _ = V.check_sahm_vs_fred("2027-01-01")
    assert not chk["ok"] and chk["critical"] and not V.SAHM_RECORD.exists()
