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

def test_scan_flow_lists_dimensions_and_headline_series(monkeypatch):
    csv = ("DATAFLOW,MEASURE: Measure,TSEST: Adjustment,REGION: Region,TIME_PERIOD,OBS_VALUE\n"
           "X,1: Turnover,20: Seasonally Adjusted,AUS: Australia,2025-01,10\n"
           "X,1: Turnover,10: Original,AUS: Australia,2025-01,11\n"
           "X,1: Turnover,20: Seasonally Adjusted,1: New South Wales,2025-01,5\n")
    monkeypatch.setattr(c.abs_api, "fetch_csv", lambda f, key="all", start="": ("u", csv.encode()))
    t = "\n".join(c.scan_flow("X"))
    assert "3 series" in t and "REGION: Region (2)" in t
    assert "headline-looking series (Australia, seasonally adjusted or trend): 1" in t
    assert "DATAFLOW" not in t.split("dimensions:")[1].split("headline")[0]
