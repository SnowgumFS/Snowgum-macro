from pipeline import candidates as c

def test_rba_table_parser_reads_ids_titles_frequency(monkeypatch):
    csvtext = "F1 INTEREST RATES\nTitle,Cash Rate Target,Bank Bill\nFrequency,Daily,Daily\nSeries ID,FIRMMCRTD,FIRMMBAB30D\n01-Jan-2020,0.75,0.9\n"
    class R: content = csvtext.encode()
    monkeypatch.setattr(c, "get", lambda *a, **k: R())
    url, items = c.rba_table("f1")
    assert items == [("FIRMMCRTD", "Cash Rate Target", "Daily"), ("FIRMMBAB30D", "Bank Bill", "Daily")]

def test_main_writes_file_and_survives_a_bad_rba_table(tmp_path, monkeypatch):
    monkeypatch.setattr(c.abs_api, "list_dataflows", lambda: [("RT", "Retail Trade"), ("C21_X", "Census retail"), ("LF", "Labour Force")])
    monkeypatch.setattr(c, "rba_table", lambda code: (_ for _ in ()).throw(RuntimeError("down")))
    p = tmp_path / "c.txt"; c.main(str(p)); t = p.read_text()
    assert "RT = Retail Trade" in t and "C21_X" not in t and "could not read" in t
