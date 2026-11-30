"""Tests for the flash PMI release parser. Fixtures reproduce the LAYOUT of a release (including awkward line breaks) with invented numbers."""
import pandas as pd, pytest
from pipeline import pmi

def release(month="March", year=2026, comp=(51.2, 50.4), serv=(51.5, 50.9), mfg=(49.8, 50.1), mout=(50.3, 49.9), prior="Feb", collected="10-18", day=24, extra=""):
    return f"""© 2026 S&P Global
S&P Global Australia Composite PMI
Output
Comment
{month} {year}
Sources: S&P Global PMI, ABS via S&P Global Market Intelligence.
Flash Australia Composite PMI Output Index: {comp[0]} ({prior}: {comp[1]})
Flash Australia Services PMI Business Activity Index: 
{serv[0]} ({prior}: {serv[1]})
Flash Australia Manufacturing PMI: {mfg[0]} ({prior}: {mfg[1]})
Flash Australia Manufacturing PMI Output Index: {mout[0]} 
({prior}: {mout[1]})
Data were collected {collected} {month} {year}.
News Release
Embargoed until 0900 AEDT {day} {month} {year} (2200 UTC)
{extra}"""

def test_parses_values_prior_values_month_and_release_date():
    r = pmi.parse_flash_text(release())
    assert r["month"] == pd.Period("2026-03") and r["release_date"] == pd.Timestamp("2026-03-24")
    assert (r["composite"], r["composite_prev"]) == (51.2, 50.4) and (r["services"], r["services_prev"]) == (51.5, 50.9)
    assert (r["manufacturing"], r["manufacturing_prev"]) == (49.8, 50.1) and (r["mfg_output"], r["mfg_output_prev"]) == (50.3, 49.9)

def test_manufacturing_pmi_does_not_pick_up_the_output_index():
    r = pmi.parse_flash_text(release(mfg=(48.0, 48.5), mout=(44.0, 45.0)))
    assert r["manufacturing"] == 48.0 and r["mfg_output"] == 44.0

@pytest.mark.parametrize("text,why", [
    (release(prior="Jan"), "labelled 'Jan'"),                                  # prior reading is for the wrong month
    (release(comp=(15.2, 50.4)), "outside the plausible range"),
    (release(comp=(151.2, 50.4)), "could not find"),                          # three digits do not fit the pattern at all
    (release().replace("Data were collected 10-18 March 2026.", "Data were collected 10-18 April 2026."), "disagrees"),
    (release().replace("Flash Australia Composite PMI Output Index", "Composite"), "Composite PMI Output Index"),
    ("nothing useful here", "report month"),
    (release(day=24).replace("0900 AEDT 24 March 2026", "0900 AEDT 2 April 2026"), "not in the survey month"),
])
def test_anything_doubtful_is_rejected_not_guessed(text, why):
    with pytest.raises(ValueError, match=why):
        pmi.parse_flash_text(text)

def test_year_end_prior_label_wraps_to_december():
    r = pmi.parse_flash_text(release(month="January", year=2027, prior="Dec", day=22))
    assert r["month"] == pd.Period("2027-01")

def folder(tmp_path, monkeypatch, texts):
    for name in texts: (tmp_path / name).write_bytes(b"%PDF-1.4 dummy " + name.encode())
    monkeypatch.setattr(pmi, "pdf_text", lambda p: texts[pathlib_name(p)])
    return tmp_path

def pathlib_name(p): return str(p).split("/")[-1]

def test_load_dir_builds_table_and_reports_rejected_files(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec", comp=(49.0, 50.0), day=22), "b.pdf": release("February", prior="Jan", comp=(50.0, 49.5), day=23),
                                       "bad.pdf": release("March", prior="Mar")})
    df, problems = pmi.load_dir(f)
    assert list(df.index.astype(str)) == ["2026-01", "2026-02"] and len(problems) == 1 and "bad.pdf: REJECTED" in problems[0]

def test_revised_value_replaces_flash_for_earlier_months_but_not_for_the_newest(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec", comp=(49.0, 50.0), day=22), "b.pdf": release("February", prior="Jan", comp=(50.0, 49.5), day=23)})
    df, _ = pmi.load_dir(f)
    s, notes = pmi.series(df, "composite")
    assert s["2026-01"] == 49.5 and s["2026-02"] == 50.0 and s["2025-12"] == 50.0       # January restated 49.0 -> 49.5; February is still the flash
    assert any("2026-01: flash 49.0 later restated 49.5" in n for n in notes)

def test_asof_hides_reports_released_later(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec", comp=(49.0, 50.0), day=22), "b.pdf": release("February", prior="Jan", comp=(50.0, 49.5), day=23)})
    df, _ = pmi.load_dir(f)
    s, _ = pmi.series(df, "composite", asof="2026-02-10")
    assert s["2026-01"] == 49.0 and "2026-02" not in s.index                            # on 10 Feb the February flash did not exist yet and January was unrevised

def test_conflicting_duplicate_files_are_not_used(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec", comp=(49.0, 50.0)), "a_copy.pdf": release("January", prior="Dec", comp=(48.0, 50.0))})
    df, problems = pmi.load_dir(f)
    assert df.empty or "2026-01" not in df.index.astype(str)
    assert any("different values" in p for p in problems)

def test_identical_duplicate_files_count_once(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec"), "a_copy.pdf": release("January", prior="Dec")})
    df, problems = pmi.load_dir(f)
    assert len(df) == 1 and not problems

def test_report_flags_missing_months_and_restatements(tmp_path, monkeypatch):
    f = folder(tmp_path, monkeypatch, {"a.pdf": release("January", prior="Dec", comp=(49.0, 50.0), day=22), "c.pdf": release("March", prior="Feb", comp=(50.0, 49.0), day=24)})
    df, problems = pmi.load_dir(f)
    assert "months with no release file: 2026-02" in pmi.report(df, problems)


# ---- table loader, evidence statuses, consistency ----
import csv

COLS = ["month", "release_date", "composite", "services", "manufacturing", "mfg_output", "composite_prev", "services_prev", "manufacturing_prev", "mfg_output_prev", "flash_status", "prior_status", "source"]

def write_table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS)
        for r in rows: w.writerow(r)

OK1 = ["2026-01", "2026-01-23", 50.0, 50.2, 50.0, 49.8, 49.0, 49.1, 49.5, 49.0, "primary_single_read", "primary_single_read", "x"]     # 23 Jan 2026 is a Friday
OK2 = ["2026-02", "2026-02-20", 51.0, 51.3, 50.5, 49.9, 50.4, 50.6, 50.0, 49.7, "verified_two_reads", "primary_single_read", "x"]    # 20 Feb 2026 is a Friday

def test_table_loads_and_best_series_uses_the_next_reports_restatement(tmp_path):
    write_table(tmp_path / "t.csv", [OK1, OK2])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    assert not problems and list(df.index.astype(str)) == ["2026-01", "2026-02"]
    best, _ = pmi.series(df, "composite"); flash, _ = pmi.series(df, "composite", basis="flash")
    assert best["2025-12"] == 49.0 and best["2026-01"] == 50.4 and best["2026-02"] == 51.0          # Dec from Jan's report, Jan restated by Feb's report
    assert list(flash.index.astype(str)) == ["2026-01", "2026-02"] and flash["2026-01"] == 50.0

@pytest.mark.parametrize("edit,why", [
    ({"composite": 90.0}, "outside"),
    ({"composite": 56.0}, "not between"),                                   # composite above both services and manufacturing output
    ({"release_date": "2026-01-24"}, "weekend"),                            # a Saturday
    ({"release_date": "2026-02-02"}, "not in 2026-01"),
    ({"flash_status": "made_up"}, "unknown flash_status"),
])
def test_table_rejects_rows_that_fail_checks(tmp_path, edit, why):
    row = dict(zip(COLS, OK1)); row.update(edit)
    write_table(tmp_path / "t.csv", [[row[c] for c in COLS], OK2])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    assert any(why in p for p in problems) and list(df.index.astype(str)) == ["2026-02"]

def test_duplicate_months_are_all_dropped_and_reported(tmp_path):
    write_table(tmp_path / "t.csv", [OK1, OK1, OK2])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    assert list(df.index.astype(str)) == ["2026-02"] and any("duplicate" in p for p in problems)

def test_secondary_and_user_only_values_are_shown_but_not_modelled(tmp_path):
    sec = list(OK2); sec[11] = "secondary"                                    # February's restatement of January came from a third-party site
    usr = ["2026-03", "2026-03-24", 52.0, 52.2, 51.0, 50.5, "", "", "", "", "user_only", "", "x"]
    write_table(tmp_path / "t.csv", [OK1, sec, usr])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    assert not problems and len(df) == 3
    best, _ = pmi.series(df, "composite")
    assert best["2026-01"] == 50.0 and "2026-03" not in best.index          # restated 50.4 ignored (secondary); user_only March not used

def test_consistency_flags_a_misread_but_not_normal_revisions(tmp_path):
    bad = list(OK2); bad[6], bad[7] = 52.2, 52.4            # February's report restates January at 52.2 / 52.4 against January's own flash 50.0 / 50.2
    write_table(tmp_path / "t.csv", [OK1, bad])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    assert not problems                                       # internally consistent, so it loads
    flagged, summary = pmi.consistency(df)
    assert sorted(flagged["field"]) == ["composite", "services"] and summary["composite"][0] == 1
    write_table(tmp_path / "t2.csv", [OK1, OK2])
    df2, _ = pmi.load_csv(tmp_path / "t2.csv")
    assert pmi.consistency(df2)[0].empty

def test_pdf_replaces_a_table_row_and_disagreement_is_reported(tmp_path, monkeypatch):
    t = list(OK1); t[1] = "2026-03-24"; t[0] = "2026-03"; t[2:6] = [51.2, 51.5, 49.8, 50.3]
    write_table(tmp_path / "t.csv", [t])
    pdfs = tmp_path / "pdfs"; pdfs.mkdir(); (pdfs / "m.pdf").write_bytes(b"%PDF dummy")
    monkeypatch.setattr(pmi, "pdf_text", lambda p: release("March", comp=(51.9, 50.4)))        # the PDF says 51.9, the table says 51.2
    df, problems = pmi.load_all(pdfs, tmp_path / "t.csv")
    assert df.loc["2026-03", "composite"] == 51.9 and any("PDF says composite 51.9 but the table says 51.2" in p for p in problems)

def test_report_summarises_coverage(tmp_path):
    write_table(tmp_path / "t.csv", [OK1, OK2])
    df, problems = pmi.load_csv(tmp_path / "t.csv")
    txt = pmi.report(df, problems)
    assert "best-known composite series: 2025-12 to 2026-02, months still missing inside that span: none" in txt and "pairs beyond 1.5" in txt
