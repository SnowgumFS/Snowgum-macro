"""Offline tests for the survey parsers. The fixtures are INVENTED numbers in the publishers' layouts (no third-party text is committed).
Tests marked real_sample run against the genuine reports saved in reference/survey_samples/ when that private folder exists."""
import glob, os, pytest
import pandas as pd
from pipeline import surveys as S

# ---------- Westpac-Melbourne Institute (invented values, real layout) ----------
def wp_text(rows, cols="Item avg* Mar 2028 Mar 2029 Feb 2030 Mar 2030 %mth %yr", title="Consumer Sentiment – March 2030"):
    return "chart text\nConsumer Sentiment Index\n70\n80\n12 March 2030\n" + title + "\n" + cols + "\n" + "\n".join(rows) + "\nSource: Westpac–Melbourne Institute.\n"

WP_OK = ["Consumer Sentiment Index 100.0 90.0 95.0 100.0 105.0 5.0 10.5",
         "Unemployment Expectations Index 129.0 110.0 120.0 130.0 126.1 -3.0 5.1",
         "Interest Rate Expectations Index 154.0 n.a. 180.0 160.0 144.0 -10.0 -20.0"]

def test_westpac_table_gives_four_months_per_report():
    rows, problems = S.parse_westpac(wp_text(WP_OK))
    csi = {r["period"]: r["value"] for r in rows if r["field"] == "csi"}
    assert csi == {"2028-03": 90.0, "2029-03": 95.0, "2030-02": 100.0, "2030-03": 105.0}
    assert [r["release"] for r in rows if r["field"] == "csi" and r["period"] == "2030-03"] == ["2030-03-12"]
    assert not any(r["field"] == "rate_exp" and r["period"] == "2028-03" for r in rows)       # 'n.a.' is skipped, not zero

def test_westpac_en_dash_minus_and_header_without_item_column():
    rows_in = ["Consumer Sentiment Index 100.0 90.0 95.0 100.0 105.0 5.0 10.5",
               "Unemployment Expectations Index 129.0 110.0 120.0 130.0 126.1 \u20133.0 5.1"]      # en-dash minus, as the publisher now prints it
    rows, problems = S.parse_westpac(wp_text(rows_in, cols="avg* Mar 2028 Mar 2029 Feb 2030 Mar 2030 %mth %yr"))
    assert not [x for x in problems if "rejected" in x or "header" in x or "printed" in x]
    assert {r["period"]: r["value"] for r in rows if r["field"] == "unemp_exp"}["2030-03"] == 126.1
    rows, problems = S.parse_westpac(wp_text(["Consumer Sentiment Index 100.0 90.0 95.0 100.0 105.0 \u22125.0 10.5"]))  # a headline whose printed %mth disagrees is still rejected
    assert not rows and problems

def test_westpac_en_dash_minus_is_read_as_negative_and_checked():
    rows, problems = S.parse_westpac(wp_text(["Consumer Sentiment Index 100.0 90.0 95.0 105.0 100.0 \u20134.8 5.3"]))
    assert not [x for x in problems if "rejected" in x or "printed" in x]
    assert {r["period"]: r["value"] for r in rows if r["field"] == "csi"}["2030-03"] == 100.0

def test_westpac_header_year_typo_is_noted_but_positions_are_used():
    rows, problems = S.parse_westpac(wp_text(WP_OK, cols="Item avg* Mar 2028 Mar 2029 Feb 2031 Mar 2030 %mth %yr"))
    assert any(r["period"] == "2030-02" for r in rows) and any("publisher typo" in p for p in problems)

def test_westpac_wrong_header_month_rejects_the_report():
    rows, problems = S.parse_westpac(wp_text(WP_OK, cols="Item avg* Mar 2028 Mar 2029 Jan 2030 Mar 2030 %mth %yr"))
    assert rows == [] and "does not match" in problems[0]

def test_westpac_headline_that_disagrees_with_its_own_percent_change_rejects_everything():
    bad = ["Consumer Sentiment Index 100.0 90.0 95.0 100.0 105.0 9.0 10.5"] + WP_OK[1:]
    rows, problems = S.parse_westpac(wp_text(bad))
    assert rows == [] and any("whole report rejected" in p for p in problems)

def test_westpac_other_field_failing_only_drops_that_field():
    bad = [WP_OK[0], "Unemployment Expectations Index 129.0 110.0 120.0 130.0 126.1 -9.0 5.1"]
    rows, problems = S.parse_westpac(wp_text(bad))
    assert {r["field"] for r in rows} == {"csi"} and any("unemp_exp" in p for p in problems)

# ---------- NAB (invented values, real layouts) ----------
NAB_TABLE = """NAB Monthly Business Survey Mar-30
Summary
Business confidence rose 2pts to +4 index points in March. Business conditions eased by 1pt to +6 index points.
Capacity utilisation rose to 83.5% in the month.
Jan-30 Feb-30 Mar-30
Net balance
Business confidence 1 2 4
Business conditions 7 7 6
Trading 9 8 7
Profitability 3 4 4
Employment 8 9 7
Forw ard Orders -2 -1 0
% change at quarterly rate
Labour costs 1.6 1.7 1.8
Percent
Capacity utilisation rate 82.0 83.0 83.5
Embargoed until 11:30am AEDT, 12 April 2030
NAB Monthly Business Survey March 2030
"""

def nab(t): return S.parse_nab(t)

def test_nab_table_gives_three_months_and_agrees_with_narrative():
    rows, problems = nab(NAB_TABLE)
    by = {(r["field"], r["period"]): r for r in rows}
    assert by[("confidence", "2030-03")]["value"] == 4 and by[("confidence", "2030-01")]["value"] == 1
    assert by[("confidence", "2030-03")]["evidence"] == "table+narrative" and by[("fwd_orders", "2030-03")]["value"] == 0   # 'Forw ard' PDF artefact handled
    assert by[("confidence", "2030-03")]["release"] == "2030-04-12" and problems == []

def test_nab_narrative_disagreeing_with_table_drops_the_field():
    rows, problems = nab(NAB_TABLE.replace("rose 2pts to +4 index", "rose 2pts to +5 index"))
    assert any("says confidence 5" in p for p in problems)
    assert rows == []                      # headline confidence is then missing, so the whole report is refused (no guessing)

def test_nab_conditions_must_match_average_of_components():
    rows, problems = nab(NAB_TABLE.replace("Business conditions 7 7 6", "Business conditions 7 7 12").replace("eased by 1pt to +6", "eased by 1pt to +12"))
    assert rows == [] and any("not the average" in p for p in problems)

def test_nab_ambiguous_report_month_is_rejected():
    rows, problems = S.parse_nab("NAB Monthly Business Survey Mar-30\nNAB Monthly Business Survey April 2030\nBusiness confidence rose to +4 index points. Business conditions were at +6 index points.")
    assert rows == [] and "single report month" in problems[0]

def test_nab_embargo_line_date_is_not_mistaken_for_the_report_month():
    t = "Embargoed until 11:30am AEDT, 12 April 2030\nNAB Monthly Business Survey March 2030\nBusiness confidence rose 1pt to +4 index points. Business conditions were at +6 index points."
    rows, problems = S.parse_nab(t)
    assert {r["period"] for r in rows} == {"2030-03"}

def test_nab_new_layout_monthly_moves_and_cost_table():
    t = ("Business confidence rose 9pts to -5 index points. Business conditions were flat at 3 index points for the third month.\n"
         "June 2030\n \nNAB Monthly Business Survey\n -1pt \nEmployment \nTo 1 index point \n 0pt \nTrading \nTo 7 index points \n +2pts \nProfitability \nTo 0 index points\n"
         "+0.1ppts \nCapacity utilisation \nTo 82.0% \n+0.5ppts \nLabour costs \nTo 2.0% at quarterly rate\n"
         "Apr-30 May-30 Jun-30\n% change at quarterly rate\nLabour costs 1.6 1.5 2.0\n")
    rows, problems = S.parse_nab(t)
    by = {(r["field"], r["period"]): r for r in rows}
    assert by[("employment", "2030-06")]["value"] == 1 and by[("employment", "2030-06")]["evidence"] == "moves"
    assert by[("labour_costs", "2030-06")]["evidence"] == "table+moves" and by[("labour_costs", "2030-04")]["value"] == 1.6
    assert by[("confidence", "2030-06")]["value"] == -5 and problems == []

def test_nab_table_must_end_on_the_report_month():
    t = NAB_TABLE.replace("NAB Monthly Business Survey March 2030", "NAB Monthly Business Survey April 2030").replace("NAB Monthly Business Survey Mar-30", "NAB Monthly Business Survey Apr-30")
    rows, problems = nab(t)
    assert rows == [] and "does not match the report month" in problems[-1]

# ---------- Ai Group (invented values, real wording pattern) ----------
AI = ("Australian Industry Group Australian Industry Index - March 2030 1300 x The Australian Industry Index&reg; rose 6.4 points in March to -19.1 (seasonally adjusted). "
      "While the activity/sales indicator improved by 3.2 points to -28.2 in March, it remains low. The employment indicator edged higher by 4.8 points in March but remained in contraction at -10.9 seasonally adjusted. "
      "The new orders indicator rose by 12.8 points to -22.0 on a seasonally adjusted basis. Input volumes slightly increased by 6.1 in March to -6.8. "
      "The Australian PMI&reg; (manufacturing) declined by 13.4 points to -20.1 in March. The Australian PCI&reg; (Construction) improved modestly by 8 points to -26.9. "
      "The input price index rose to 69.3, its highest level. The sales price index rose very slightly to 15.4 leading to a gap. The average wages index eased slightly by 1.5 points to 47.2 in March. "
      "Capacity utilisation in Australian industry moved slightly downward to 76.1% (seasonally adjusted) in March. About the index.")

def test_ai_group_page_values_come_from_their_own_sentences():
    rows, problems = S.parse_ai_index(AI)
    v = {r["field"]: r["value"] for r in rows}
    assert v["aii"] == -19.1 and v["aii_employment"] == -10.9 and v["aii_pmi"] == -20.1 and v["aii_capacity"] == 76.1 and v["aii_wages"] == 47.2 and problems == []
    assert {r["period"] for r in rows} == {"2030-03"}

def test_ai_group_page_without_headline_is_rejected():
    rows, problems = S.parse_ai_index(AI.replace("The Australian Industry Index&reg; rose", "Index marker rose"))
    assert rows == [] and any("headline" in p for p in problems)

def test_ai_group_old_pmi_pdf_layout():
    t = "dropping 0.6 points to 49.6 points in October 2030. KEY NUMBERS\nAustralian PMI® 49.6 -0.6  50.9 Australian PMI® trend 49.2 -0.8  50.8\n"
    rows, problems = S.parse_ai_pmi_pdf(t)
    assert {(r["field"], r["value"]) for r in rows} == {("pmi_old", 49.6), ("pmi_old_trend", 49.2)}
    rows, problems = S.parse_ai_pmi_pdf(t.replace("to 49.6 points", "to 48.1 points"))
    assert rows == []

# ---------- store, vintages and release timing ----------
def test_store_merges_reports_and_flags_conflicts(tmp_path):
    path = tmp_path / "v.csv"
    r1 = [S.row("westpac_mi", "csi", "2030-02", 100.0, "2030-02", "a", "table", "2030-02-11"), S.row("westpac_mi", "csi", "2030-02", 100.4, "2030-03", "b", "table")]
    assert S.add(r1, path) == (2, [])
    n, conflicts = S.add([S.row("westpac_mi", "csi", "2030-02", 99.0, "2030-02", "c", "table")], path)
    assert n == 0 and len(conflicts) == 1 and len(S.load(path)) == 2
    assert S.add(r1, path) == (0, [])          # re-ingesting the same report changes nothing

def test_series_respects_release_timing_and_vintage():
    df = pd.DataFrame([S.row("westpac_mi", "csi", "2030-02", 100.0, "2030-02", "a", "table", "2030-02-11"),
                       S.row("westpac_mi", "csi", "2030-02", 100.4, "2030-03", "b", "table", "2030-03-12"),
                       S.row("westpac_mi", "csi", "2030-03", 105.0, "2030-03", "b", "table", "2030-03-12")])
    assert S.series(df, "westpac_mi", "csi", asof="2030-02-20").to_dict() == {pd.Period("2030-02"): 100.0}
    best = S.series(df, "westpac_mi", "csi", asof="2030-03-20")
    assert best[pd.Period("2030-02")] == 100.4 and best[pd.Period("2030-03")] == 105.0
    assert S.series(df, "westpac_mi", "csi", asof="2030-03-20", basis="first")[pd.Period("2030-02")] == 100.0
    assert S.series(df, "westpac_mi", "csi", asof="2030-01-01").empty

def test_release_date_is_assumed_from_month_end_only_when_missing():
    assert str(S.available_from("nab", "2030-03", "")) == "2030-04-14" and str(S.available_from("nab", "2030-03", "2030-04-09")) == "2030-04-09"
    assert str(S.available_from("westpac_mi", "2030-03", "")) == "2030-03-15"

def test_consistency_flags_reports_that_disagree_about_one_month():
    df = pd.DataFrame([S.row("nab", "confidence", "2030-02", 3, "2030-02", "a", "table"), S.row("nab", "confidence", "2030-02", 9, "2030-04", "b", "table"),
                       S.row("nab", "labour_costs", "2030-02", 1.6, "2030-02", "a", "table"), S.row("nab", "labour_costs", "2030-02", 1.7, "2030-03", "b", "table")])
    p = S.consistency(df)
    assert len(p) == 1 and "confidence" in p[0]

def test_ingest_folder_reports_unrecognised_files(tmp_path):
    (tmp_path / "x.txt").write_text("nothing recognisable here")
    (tmp_path / "w.txt").write_text(wp_text(WP_OK))
    out = S.ingest(tmp_path, tmp_path / "store.csv")
    assert "added" in out and "x.txt" in out and "layout not recognised" in out and "westpac_mi" in out

# ---------- real reports (private; skipped when absent) ----------
REF = "reference/survey_samples/"
real = pytest.mark.skipif(not os.path.isdir(REF), reason="private sample reports not present")
def sample(name): return open(glob.glob(REF + name)[0]).read()

@real
def test_real_westpac_bulletins_match_the_published_numbers():
    rows, problems = S.parse_westpac(sample("westpac*2023-11.txt"))
    v = {(r["field"], r["period"]): r["value"] for r in rows}
    assert v[("csi", "2023-11")] == 79.9 and v[("csi", "2023-10")] == 82.0 and v[("unemp_exp", "2023-11")] == 130.4 and ("rate_exp", "2021-11") not in v
    rows, problems = S.parse_westpac(sample("westpac*2024-01.txt"))
    v = {(r["field"], r["period"]): r["value"] for r in rows}
    assert v[("csi", "2024-01")] == 81.0 and v[("csi", "2023-12")] == 82.1 and v[("csi", "2023-01")] == 84.3

@real
def test_real_westpac_newer_layouts_match_the_published_numbers():
    for name, p, v, prev in [("2024-09", "2024-09", 84.6, 85.0), ("2026-06", "2026-06", 80.6, 83.0), ("2026-10", "2026-10", 80.4, 84.4)]:
        rows, problems = S.parse_westpac(sample(f"westpac*{name}.txt"))
        d = {(r["field"], r["period"]): r["value"] for r in rows}
        assert not problems and d[("csi", p)] == v and d[("csi", S.shift(p, -1))] == prev

@real
def test_real_nab_reports_match_the_published_numbers():
    rows, problems = S.parse_nab(sample("nab*2025-04.txt"))
    v = {(r["field"], r["period"]): r["value"] for r in rows}
    assert (v[("confidence", "2025-04")], v[("conditions", "2025-03")], v[("capex", "2025-04")], v[("capacity_util", "2025-04")]) == (-1, 3, 1, 81.4) and problems == []
    rows, problems = S.parse_nab(sample("nab*2025-09.txt"))
    v = {(r["field"], r["period"]): r["value"] for r in rows}
    assert (v[("confidence", "2025-09")], v[("conditions", "2025-09")], v[("capacity_util", "2025-09")]) == (7, 7, 83.4)
    rows, problems = S.parse_nab(sample("nab*mnb__2026-06.txt"))
    v = {(r["field"], r["period"]): r["value"] for r in rows}
    assert (v[("confidence", "2026-06")], v[("conditions", "2026-06")], v[("trading", "2026-06")], v[("labour_costs", "2026-05")]) == (-5, 3, 7, 1.5)

@real
def test_real_ai_group_page_matches_the_published_numbers():
    rows, problems = S.parse_ai_index(sample("aigroup*industry-index_.txt"))
    v = {r["field"]: r["value"] for r in rows}
    assert (v["aii"], v["aii_pmi"], v["aii_pci"], v["aii_capacity"]) == (-19.1, -20.1, -26.9, 76.1) and len(v) == 11
    rows, _ = S.parse_ai_pmi_pdf(sample("aigroup*pmi_pdf_old_site__2022-10.txt"))
    assert {r["field"]: r["value"] for r in rows}["pmi_old"] == 49.6


# ---------- automatic collector (fake publisher, no network) ----------
class FakeFetcher:
    def __init__(self, pages): self.pages, self.asked = pages, []
    def get(self, url):
        self.asked.append(url)
        return (200, self.pages[url], "") if url in self.pages else (404, b"", "")

def collector_cfg(**probe):
    p = {"name": "wp", "collect": True, "template": "https://x.test/er{yyyymmdd}.pdf", "days": [6, 21], **probe}
    return {"surveys": {"westpac_mi_sentiment": {"name": "t", "seeds": [], "probes": [p]}}}

def test_collector_finds_a_report_by_pattern_and_stores_only_what_the_parser_accepts(tmp_path):
    from pipeline import survey_collect as C
    f = FakeFetcher({"https://x.test/er20300312.pdf": b"report"})
    out = C.collect(collector_cfg(), ["2030-03"], f=f, path=tmp_path / "s.csv", to_text=lambda b: wp_text(WP_OK))
    df = S.load(tmp_path / "s.csv")
    assert set(df[df.field == "csi"].period) == {"2028-03", "2029-03", "2030-02", "2030-03"}
    assert "values accepted" in out

def test_collector_reports_a_document_the_parser_rejects_and_stores_nothing(tmp_path):
    from pipeline import survey_collect as C
    f = FakeFetcher({"https://x.test/er20300312.pdf": b"report"})
    out = C.collect(collector_cfg(), ["2030-03"], f=f, path=tmp_path / "s.csv", to_text=lambda b: "an unrelated pdf")
    assert S.load(tmp_path / "s.csv").empty and "0 new values stored" in out.replace("\n", " ") or "0 new values" in out

def test_collector_does_not_probe_months_outside_a_patterns_validity_window(tmp_path):
    from pipeline import survey_collect as C
    f = FakeFetcher({})
    C.collect(collector_cfg(**{"from": "2024-01", "to": "2024-09"}), ["2023-12", "2024-10"], f=f, path=tmp_path / "s.csv", to_text=lambda b: "")
    assert f.asked == []

def test_collector_ignores_patterns_not_marked_confirmed(tmp_path):
    from pipeline import survey_collect as C
    f = FakeFetcher({})
    C.collect(collector_cfg(collect=False), ["2030-03"], f=f, path=tmp_path / "s.csv", to_text=lambda b: "")
    assert f.asked == []

def test_month_helpers():
    from pipeline import survey_collect as C
    import datetime as dt
    assert C.month_range("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
    assert C.recent_months(dt.date(2026, 12, 1), 4) == ["2026-09", "2026-10", "2026-11", "2026-12"]


def test_nab_narrative_accepts_capitalised_labels_as_in_the_2026_headline_panel():
    t = "Business Confidence Fell 4pts (unrounded) to -13 index points, below its long-run average of 4 index points. Business Conditions Was flat in September at -1 index points, below average."
    assert S.nab_narrative(t) == {"confidence": -13.0, "conditions": -1.0}

def test_collector_saves_the_text_of_a_rejected_document(tmp_path):
    from pipeline import survey_collect as C
    f = FakeFetcher({"https://x.test/er20300312.pdf": b"report"})
    C.collect(collector_cfg(), ["2030-03"], f=f, path=tmp_path / "s.csv", to_text=lambda b: "an unrecognised layout", reject_dir=tmp_path / "rej")
    assert [p.read_text() for p in (tmp_path / "rej").glob("*.txt")] == ["an unrecognised layout"]


# ---------- Ai Group monthly report PDF (invented values, real layout) ----------
AI_PDF = """ 
Australian Industry Index®
March 2031
Headline words
KEY FINDINGS
• The Australian Industry Index® rose 2.5 points in March to -9.5
(seasonally adjusted).
Australian Industry
Index® (all industry)
▲ 2.5 points
-9.5
  Australian PMI®
(manufacturing)
▼ 4.0points
-12.0
Australian PCI®
(construction)
▲ 1.0 points
-7.0
  Activity/sales
▲ 1.1 points -8.0
  Employment
▲ 2.0 points -3.0
  New orders
▲ 3.0 points -11.0
  Input volumes
▲ 1.0 points -2.0
  Input prices
▲ 4.0 points 60.0
  Sales prices
▲ 1.5 points 20.0
Average wages
▼ 1.0 points 45.0
Activity indicators
• The Australian PMI® (manufacturing) declined by 4.0 points
to -12.0 in March, reversing earlier gains.
• The activity/sales indicator improved by 1.1 points to -
8.0 in March.
"""

def test_ai_group_report_pdf_reads_panel_and_cross_checks_the_narrative():
    rows, problems = S.parse_any(AI_PDF, "x")
    v = {r["field"]: (r["value"], r["evidence"]) for r in rows}
    assert not problems and set(r["period"] for r in rows) == {"2031-03"}
    assert v["aii"] == (-9.5, "pdf panel+narrative") and v["aii_pmi"][0] == -12.0 and v["aii_wages"] == (45.0, "pdf panel")
    assert v["aii_activity"] == (-8.0, "pdf panel+narrative")            # sign split from digits by a line wrap

def test_ai_group_report_pdf_headline_disagreeing_with_its_sentence_rejects_the_report():
    rows, problems = S.parse_any(AI_PDF.replace("to -9.5\n(seasonally", "to -8.5\n(seasonally"), "x")
    assert rows == [] and any("headline disagrees" in p for p in problems)

def test_ai_group_report_pdf_other_field_disagreeing_is_dropped_alone():
    rows, problems = S.parse_any(AI_PDF.replace("to -12.0 in March", "to -13.0 in March"), "x")
    assert "aii_pmi" not in {r["field"] for r in rows} and "aii" in {r["field"] for r in rows} and any("field dropped" in p for p in problems)

@real
def test_real_ai_group_report_pdf_matches_the_published_numbers():
    rows, problems = S.parse_any(sample("aigroup_report_2026-10.txt"), "x")
    v = {r["field"]: r["value"] for r in rows}
    assert not problems and v["aii"] == -19.1 and v["aii_pmi"] == -20.1 and v["aii_pci"] == -26.9 and v["aii_input_prices"] == 69.3 and len(v) == 10


# ---------- NAB history supplied as CSV ----------
NAB_CSV = """Month,Business confidence,Business conditions,Trading,Profitability,Employment,Capacity utilisation rate,Mystery
Jan-31,-5,3,4,3,2,81.5,9
2031-02,-3,4,5,3,4,81.9,9
Mar 2031,1,6,6,6,6,82.0,9
"""

def test_nab_csv_loads_with_aliases_and_flags_unknown_columns():
    rows, problems = S.parse_nab_csv(NAB_CSV, "t.csv")
    d = {(r["field"], r["period"]): r["value"] for r in rows}
    assert d[("conditions", "2031-01")] == 3 and d[("confidence", "2031-03")] == 1 and d[("capacity_util", "2031-02")] == 81.9
    assert any("Mystery" in p for p in problems) and all(r["evidence"] == "csv" and r["report"] == r["period"] for r in rows)

def test_nab_csv_conditions_that_are_not_the_average_of_components_are_dropped_for_that_month():
    bad = NAB_CSV.replace("2031-02,-3,4,5,3,4", "2031-02,-3,9,5,3,4")
    rows, problems = S.parse_nab_csv(bad, "t.csv")
    assert not any(r["period"] == "2031-02" and r["field"] in ("conditions", "trading", "profitability", "employment") for r in rows)
    assert any("not the average" in p for p in problems) and any(r["period"] == "2031-02" and r["field"] == "confidence" for r in rows)

def test_nab_csv_refuses_ambiguous_dates_duplicates_text_and_wild_values():
    t = "Month,Business confidence,Business conditions\n3/04/2031,1,1\n2031-05,1,1\n2031-05,2,2\n2031-06,abc,1\n2031-07,500,1\n"
    rows, problems = S.parse_nab_csv(t, "t.csv")
    d = {(r["field"], r["period"]): r["value"] for r in rows}
    assert not any(p.startswith("2031-04") for _, p in d) and d[("confidence", "2031-05")] == 1
    assert ("confidence", "2031-06") not in d and ("confidence", "2031-07") not in d and ("conditions", "2031-07") in d
    assert len(problems) == 4

def test_ingest_reads_a_nab_csv_into_the_store(tmp_path):
    (tmp_path / "in").mkdir(); (tmp_path / "in" / "nab_history.csv").write_text(NAB_CSV)
    out = S.ingest(tmp_path / "in", tmp_path / "s.csv")
    assert "added" in out and not S.load(tmp_path / "s.csv").empty


def test_crosscheck_compare_reports_overlap_and_outliers():
    from pipeline.survey_crosscheck import compare
    a = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.period_range("2030-01", periods=4, freq="M"))
    b = pd.Series([1.0, 2.0, 3.5, 4.0, 9.0], index=pd.period_range("2030-01", periods=5, freq="M"))
    r = compare(a, b, 0.1)
    assert r["n"] == 4 and r["bad"] == [("2030-03", 3.0, 3.5)] and abs(r["max_abs"] - 0.5) < 1e-9


def test_offset_fit_accepts_a_constant_offset_within_rounding_and_finds_a_transcription_error():
    from pipeline.survey_crosscheck import offset_fit
    idx = pd.period_range("2020-01", periods=40, freq="M")
    true = pd.Series([(i * 0.7) % 9 - 4 for i in range(40)], index=idx)
    b, a = true - 3.3, true.round()
    r = offset_fit(a, b)
    assert r["feasible"] and r["lo"] < 3.3 < r["hi"] and r["suspects"] == []
    a2 = a.copy(); a2.iloc[10] += 4
    r = offset_fit(a2, b)
    assert not r["feasible"] and [p for p, *_ in r["suspects"]] == ["2020-11"]


# ---------- NAB CSV cleaner and known-URL list ----------
def clean_csv(rows):
    head = "Month,Business confidence,Business conditions,Trading,Profitability,Employment,Capex,Source_PDF\n"
    return head + "\n".join(rows) + "\n"

def test_cleaner_keeps_good_months_and_quarantines_each_failure_with_a_reason():
    from pipeline.nab_csv_clean import clean_table
    ok = "https://web.archive.org/web/2020id_/https://business.nab.com.au/wp-content/uploads/2030/04/NAB-Monthly-Business-Survey-March-2030.pdf"
    t = clean_csv([f"2030-03,5,10,12,9,9,3,{ok}",                                                        # good
                   f"2030-04,5,10,12,9,9,3,{ok.replace('2030/04', '2030/05')}",                      # same headline as previous month: duplicate
                   f"2030-06,1,20,12,9,9,3,{ok.replace('2030/04', '2030/07')}",                      # conditions 20 vs average 10
                   f"2030-08,2,6,6,6,6,-60,{ok.replace('2030/04', '2030/09')}",                      # capex jump of 63
                   f"2030-09,2,6,6,6,6,3,https://x.test/asx300-business-survey.pdf",                 # other survey
                   f"2030-10,2,6,6,6,6,3,https://web.archive.org/x/wp-content/uploads/2035/01/a.pdf"]) # source years later
    clean, held = clean_table(t, verified_from="2031-01")
    assert [r["Month"] for r in clean] == ["2030-03", "2030-06", "2030-08"] or [r["Month"] for r in clean] == ["2030-03", "2030-06", "2030-08"]
    why = {(h["Month"], h["Field"]): h["Reason"] for h in held}
    assert "identical" in why[("2030-04", "conditions")] and "not the average" in why[("2030-06", "conditions")] and "jumps" in why[("2030-08", "capex")]
    assert "ASX300" in why[("2030-09", "conditions")] and "cannot contain" in why[("2030-10", "conditions")]
    june = next(r for r in clean if r["Month"] == "2030-06")
    assert june["Business conditions"] == "" and june["Business confidence"] == "1"          # only the failing group is held back

def test_cleaner_output_round_trips_through_the_importer_without_problems():
    from pipeline.nab_csv_clean import clean_table, write_csv, ORDER, NAMES
    t = clean_csv(["2030-03,5,10,12,9,9,3,https://x.test/a.pdf", "2030-05,7,8,10,7,7,2,https://x.test/b.pdf"])
    clean, _ = clean_table(t, verified_from="2031-01")
    import io, csv
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=["Month"] + [NAMES[f] for f in ORDER] + ["Source_PDF"]); w.writeheader(); w.writerows(clean)
    rows, problems = S.parse_nab_csv(buf.getvalue(), "t.csv")
    assert problems == [] and {r["source"] for r in rows} == {"https://x.test/a.pdf", "https://x.test/b.pdf"}

def test_cleaner_does_not_take_months_the_pdf_parser_reads_itself():
    from pipeline.nab_csv_clean import clean_table
    clean, held = clean_table(clean_csv(["2030-03,5,10,12,9,9,3,https://x.test/a.pdf"]), verified_from="2030-01")
    assert clean == [] and all("PDF parser" in h["Reason"] for h in held)

def test_collector_fetches_known_urls_and_parses_them(tmp_path):
    from pipeline import survey_collect as C
    (tmp_path / "urls.txt").write_text("# a comment\nhttps://x.test/known.pdf\n")
    cfg = {"surveys": {"westpac_mi_sentiment": {"name": "t", "seeds": [], "probes": [], "known_urls_file": "urls.txt"}}}
    f = FakeFetcher({"https://x.test/known.pdf": b"report"})
    out = C.collect(cfg, ["2030-03"], f=f, path=tmp_path / "s.csv", to_text=lambda b: wp_text(WP_OK), base=tmp_path)
    assert "known url" in out and not S.load(tmp_path / "s.csv").empty


def test_local_offset_test_ignores_a_drifting_gap_but_flags_an_isolated_error():
    from pipeline.survey_crosscheck import local_offset_test
    idx = pd.period_range("2015-01", periods=60, freq="M")
    true = pd.Series([(i * 0.9) % 11 - 3 for i in range(60)], index=idx)
    b = true - 2.5 - 0.02 * pd.Series(range(60), index=idx)       # the gap between the two series drifts slowly
    a = true.round(); a.iloc[30] += 6                            # one transcription error
    d = local_offset_test(a, b)
    assert list(d[d.flagged].index.astype(str)) == ["2017-07"]


def test_anchor_check_reports_ok_mismatch_and_missing(tmp_path):
    from pipeline.survey_crosscheck import check_anchors
    df = pd.DataFrame([S.row("nab", "confidence", "2030-03", -15.0, "2030-03", "x", "table")])
    (tmp_path / "a.csv").write_text("survey,field,period,value,tolerance,source\nnab,confidence,2030-03,-15,0,site A\nnab,confidence,2030-03,-13,0,site B\nnab,conditions,2030-03,-2,0,site C\n")
    out, bad = check_anchors(df, tmp_path / "a.csv")
    assert bad == 1 and out[0].startswith("   OK") and out[1].startswith("   MISMATCH") and out[2].startswith("   NOT IN STORE")


def test_reference_check_counts_agreement_flags_big_gaps_and_finds_copied_values(tmp_path):
    from pipeline.survey_crosscheck import check_reference, reference_anomalies, load_reference
    df = pd.DataFrame([S.row("nab", "confidence", p, v, p, "x", "csv") for p, v in (("2030-03", 5.0), ("2030-06", 9.0), ("2030-09", 0.0))])
    ref = pd.Series([5.0, 8.0, 7.0], index=pd.PeriodIndex(["2030-03", "2030-06", "2030-09"], freq="M"))
    out, bad = check_reference(df, "confidence", ref, "confidence", since="2030-01")
    assert bad == 1 and "exact 1, within 1: 2" in out[0] and any("2030-09" in l for l in out)
    a = pd.Series([2.5, 4.0], index=pd.PeriodIndex(["2030-03", "2030-06"], freq="M")); b = pd.Series([2.5, 3.0], index=a.index)
    assert len(reference_anomalies(a, b)) == 1
    (tmp_path / "r.csv").write_text("Date,Value\n1/03/2030,5\n1/10/2030,-2\n")
    r = load_reference(tmp_path / "r.csv")
    assert list(r.index.astype(str)) == ["2030-03", "2030-10"]


def test_reference_releases_a_held_conditions_value_only_when_it_agrees_and_never_the_components():
    from pipeline.nab_csv_clean import clean_table
    ok = "https://web.archive.org/web/2020id_/https://business.nab.com.au/wp-content/uploads/2030/04/NAB-Monthly-Business-Survey-March-2030.pdf"
    t = clean_csv([f"2030-03,1,20,12,9,9,3,{ok}", f"2030-06,1,20,12,9,9,3,{ok.replace('2030/04', '2030/07')}"])      # both fail the identity check
    clean, held = clean_table(t, verified_from="2031-01", ref_conditions={"2030-03": 19.5, "2030-06": 14.0})
    by = {r["Month"]: r for r in clean}
    assert by["2030-03"]["Business conditions"] == "20" and by["2030-03"]["Trading"] == "" and by["2030-03"]["Business confidence"] == "1"
    assert "2030-06" not in by or by["2030-06"]["Business conditions"] == ""                                            # the reference disagrees, so it stays held
    why = {(h["Month"], h["Field"]): h["Reason"] for h in held}
    assert "released" in why[("2030-03", "trading")] and ("2030-03", "conditions") not in why and ("2030-06", "conditions") in why


NAB_A = """NAB MONTHLY BUSINESS SURVEY JULY 2021
CONFIDENCE AND CONDITIONS FALL FURTHER
May-21 Jun-21 Jul-21
Net balance
Business confidence 20 11 -8
Business conditions 34 25 11
Trading 44 32 12
Profitability 38 25 6
Employment 25 18 10
Forward orders 26 15 -6
Stocks 7 10 4
Exports 1 -1 -2
% change at quarterly rate
Labour costs 1.7 1.6 0.9
Purchase costs 1.5 2.1 2.0
Final products prices 1.0 1.5 1.2
Retail prices 1.0 2.0 1.2
Per cent
Capacity utilisation rate 84.7      83.8      81.2
"""
NAB_B = """NAB MONTHLY BUSINESS SURVEY
AUGUST 2017
NAB MONTHLY BUSINESS SURVEY AUGUST 2017 NAB Group Economics
Jun Jul Aug Jun Jul Aug
2017 2017 2017 2017 2017 2017
Net balance Net balance
Business confidence 9 12 5 Employment 8 7 11
Business conditions 14 14 15 Forward orders 5 3 4
Trading 20 19 18 Stocks 4 0 0
Profitability 15 16 15 Exports 2 -1 0
% change at quarterly rate % change at quarterly rate
Labour costs 1.1 0.7 1.2 Retail prices 0.3 0.0 -0.1
Purchase costs 0.6 0.4 0.6 Per cent
Final products prices 0.5 0.2 0.4 Capacity utilisation rate 81.9      81.9      81.6
"""
NAB_C = """NAB Monthly Business Survey
by NAB Group Economics
Table 1:  Key monthly business statistics*
February 2016
Embargoed until:
Dec Jan Feb Dec Jan Feb
2016 2016 2016 2016 2016 2016
Net balance Net balance
Business confidence 2 3 3 Employment 0 -1 1
Business conditions 7 5 8 Forward orders 4 1 3
Trading 13 10 12 Stocks 5 -1 11
Profitability 8 6 11 Exports 2 0 2
% change at quarterly rate % change at quarterly rate
Labour costs 0.8 0.6 0.7 Retail prices 0.5 0.3 0.3
Purchase costs 0.5 0.5 0.4 Per cent
Final products prices 0.3 0.1 0.1 Capacity utilisation rate 79.9      80.9      81.5
"""

def _nab_vals(text):
    rows, problems = S.parse_any(text, "t.pdf")
    return {(r["field"], r["period"]): r["value"] for r in rows}, problems

def test_nab_all_capitals_title_and_forward_orders_are_read():
    v, p = _nab_vals(NAB_A)
    assert p == [] and v[("conditions", "2021-07")] == 11 and v[("fwd_orders", "2021-06")] == 15 and v[("capacity_util", "2021-07")] == 81.2 and len(v) == 39

def test_nab_two_column_layout_reads_both_halves_and_the_report_month():
    v, p = _nab_vals(NAB_B)
    assert p == [] and v[("employment", "2017-08")] == 11 and v[("confidence", "2017-06")] == 9 and v[("capacity_util", "2017-08")] == 81.6 and len(v) == 39

def test_nab_december_january_year_typo_and_bare_month_line_are_handled():
    v, p = _nab_vals(NAB_C)          # the year row prints 2016 over December too; the months are consecutive so December is 2015
    assert p == [] and v[("conditions", "2015-12")] == 7 and v[("conditions", "2016-02")] == 8 and v[("employment", "2016-01")] == -1

def test_nab_conditions_not_exactly_the_average_is_accepted_but_a_misread_column_is_not():
    v, p = _nab_vals(NAB_A)             # July 2021: conditions 11 against a component average of 9.3, as NAB printed it
    assert p == [] and v[("conditions", "2021-07")] == 11
    rows, problems = S.parse_any(NAB_A.replace("Business conditions 34 25 11", "Business conditions 34 25 30"), "t.pdf")
    assert rows == [] and any("not the average" in x for x in problems)

def test_a_pdf_value_replaces_an_unverified_csv_value_but_two_pdf_values_still_conflict(tmp_path):
    path = tmp_path / "s.csv"
    S.add([S.row("nab", "conditions", "2030-03", 4.0, "2030-03", "csv", "csv")], path)
    sup = []
    n, conflicts = S.add([S.row("nab", "conditions", "2030-03", 3.0, "2030-03", "a.pdf", "table")], path, sup)
    assert n == 1 and conflicts == [] and len(sup) == 1 and S.load(path)["value"].tolist() == [3.0]
    n, conflicts = S.add([S.row("nab", "conditions", "2030-03", 5.0, "2030-03", "b.pdf", "table")], path, sup)
    assert n == 0 and len(conflicts) == 1 and S.load(path)["value"].tolist() == [3.0]


PMI_CSV = """Month,Release,Composite,Services,Manufacturing PMI,Manufacturing Output,Basis,Source,Verification
2030-01,2030-01-23,51.5,52.0,49.0,48.5,flash,https://x.test/a,matches the S&P release (read 2030-02-01)
2030-02,2030-02-22,49.0,48.8,50.1,50.2,flash,https://x.test/b,user extract; NOT yet checked against the release
2030-03,,50.2,50.4,48.0,47.0,final,https://x.test/c,FINAL value (not flash) read from the April release
2030-04,2030-04-23,5.1,51.0,50.0,50.0,flash,https://x.test/d,
"""

def test_flash_pmi_csv_keeps_flash_and_final_apart_labels_evidence_and_rejects_impossible_values():
    rows, problems = S.parse_flash_pmi_csv(PMI_CSV, "pmi.csv")
    by = {(r["field"], r["period"]): r for r in rows}
    assert by[("composite", "2030-01")]["evidence"] == "release" and by[("composite", "2030-01")]["release"] == "2030-01-23"
    assert by[("composite", "2030-02")]["evidence"] == "user_extract"
    assert ("composite", "2030-03") not in by and by[("composite_final", "2030-03")]["evidence"] == "final_proxy"      # a final never sits in the flash series
    assert ("composite", "2030-04") not in by and any("5.1" in p and "15 to 70" in p for p in problems)                  # a typo like 5.1 is dropped, not stored
    assert by[("services", "2030-04")]["value"] == 51.0                                                                  # only the bad cell is lost

def test_flash_pmi_csv_accepts_composite_only_rows_and_labels_cba_newsroom_reprints():
    text = ("Month,Release,Composite,Services,Manufacturing PMI,Manufacturing Output,Basis,Source,Verification\n"
            "2030-05,2030-05-23,52.2,,,,flash,https://x.test/e,read from the CBA newsroom release by Claude\n")
    rows, problems = S.parse_flash_pmi_csv(text, "pmi.csv")
    assert problems == [] and [(r["field"], r["value"], r["evidence"]) for r in rows] == [("composite", 52.2, "release_secondary")]

def test_flash_pmi_is_available_before_month_end():
    import datetime as dt
    assert S.available_from("sp_pmi", "2030-01", "") == dt.date(2030, 1, 23)          # month end 31 Jan minus 8 days
    assert S.available_from("sp_pmi", "2030-01", "2030-01-21") == dt.date(2030, 1, 21)

def test_private_inputs_use_first_print_flash_and_fill_gaps_only_from_final(tmp_path):
    from pipeline import private_inputs as P
    store = tmp_path / "s.csv"
    rows, _ = S.parse_flash_pmi_csv(PMI_CSV.replace("5.1", "51.1"), "pmi.csv"); S.add(rows, store)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("store_inputs:\n  pmi:\n    survey: sp_pmi\n    field: composite\n    fallback_field: composite_final\n    group: surveys\n    lag_days: -8\n    transform: level\n    freq: M\n")
    panel, specs, r = P.load(cfg, store)
    assert r[0][5] is None and "+1 months from composite_final" in r[0][1]
    assert panel["pmi"].to_dict() == {pd.Period("2030-01", "M"): 51.5, pd.Period("2030-02", "M"): 49.0, pd.Period("2030-03", "M"): 50.2, pd.Period("2030-04", "M"): 51.1}

def test_nowcast_run_refuses_private_inputs_without_a_private_output_folder():
    import pytest
    from pipeline import nowcast_run
    with pytest.raises(SystemExit): nowcast_run.main(["--private-store", "x.csv"])


def test_nab_infographic_headlines_are_read_in_order_and_cross_checked():
    txt = ("Summary Business confidence fell 1pt in July. conditions rose 1pt in July to +4 index points. "
           "-6 \n Index \n points \n +4 \n Index points \n Business Confidence \n Fell 1pt \n Business Conditions \n Rose 1pt "
           "\n July 2026\n \nNAB Monthly Business Survey\n \nMonthly Moves +2pts Employment To 3 index points 0pt Trading To 8 index points +1pt Profitability To 1 index points -3pts Forward orders To -3 index points")
    assert S.nab_infographic(txt) == {"confidence": -6.0, "conditions": 4.0}
    swapped = txt.replace("-6 \n Index", "+9 \n Index")         # a misread order or value disagrees with the sentence: the report must not pass quietly
    assert S.nab_infographic(swapped)["confidence"] == 9.0
    rows, problems = S.parse_nab(txt, "t.pdf")
    got = {(r["field"], r["period"]): r["value"] for r in rows}
    assert not problems and got[("confidence", "2026-07")] == -6.0 and got[("conditions", "2026-07")] == 4.0 and got[("fwd_orders", "2026-07")] == -3.0
    swapped_t = txt.replace("-6 \n Index \n points \n +4", "-6 \n Index \n points \n +7")
    rows2, problems2 = S.parse_nab(swapped_t, "t.pdf")
    assert any("conditions" in p for p in problems2)


def test_private_inputs_config_names_the_three_store_inputs_with_assumptions_marked():
    import yaml
    cfg = yaml.safe_load(open("config/private_inputs.yaml"))["store_inputs"]
    bridge = {k for k, v in cfg.items() if not v.get("diffusion_only")}
    assert bridge == {"flash_pmi_composite", "nab_business_confidence", "nab_forward_orders"}      # the only private BRIDGE inputs
    adj = yaml.safe_load(open("config/adjustment.yaml"))["indicators"]
    for k, v in cfg.items():
        if v.get("diffusion_only"): assert k in adj, k                                          # every diffusion-only input is declared, with a sign
    for name, spec in cfg.items():
        assert spec["provisional"] and spec["group"] == "surveys" and spec["freq"] == "M" and "lag_days" in spec
    assert (cfg["nab_business_confidence"]["survey"], cfg["nab_business_confidence"]["field"]) == ("nab", "confidence")
    assert (cfg["nab_forward_orders"]["survey"], cfg["nab_forward_orders"]["field"]) == ("nab", "fwd_orders")
