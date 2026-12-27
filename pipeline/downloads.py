"""Plain tables of everything the page shows (docs/data/csv/) and a methods page with today's test results (docs/METHODS.md), rewritten at every refresh from the
same file the page reads, so neither can fall out of step with it. Nothing is read here that is not already public in dashboard.json."""
import csv, json, pathlib

HISTORY = pathlib.Path("docs/data/estimate_history.json")
RAW = "https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/"

def quarter(x): return f"{int(x + 1e-6)}Q{int(round((x + 1e-6) % 1 * 4)) + 1}"
def month(x): y = int(x + 1e-6); return f"{y}-{int(round((x - y) * 12)) + 1:02d}"

def tables(out, history=None):
    """{file: (what it is, header, rows)}."""
    T, G, M, H = {}, out.get("gdp") or {}, out.get("inflation_trend") or {}, out["sahm"]
    if history: T["gdp_estimates_by_day.csv"] = ("Every daily GDP estimate the page has shown", ["date", "quarter", "estimate_qoq_pct", "range_low", "range_high", "model", "inputs"], [[r["date"], r["quarter"], r["point"], r.get("lo"), r.get("hi"), r["model"], r["inputs"]] for r in history])
    B = G.get("backtest")
    if B:
        act = {round(x, 2): y for x, y in B["actual"]}; mod = {h: {round(x, 2): y for x, y in r} for h, r in B["models"].items()}
        T["gdp_backtest.csv"] = ("Out-of-sample estimates beside published GDP", ["quarter", "published_qoq_pct"] + [f"model_{h}" for h in mod], [[quarter(x), act.get(x)] + [mod[h].get(x) for h in mod] for x in sorted(set().union(*mod.values()) if mod else [])])
    if G.get("turning"): T["gdp_fall_odds.csv"] = ("Odds of a fall in GDP as they would have been given at the time", ["quarter", "odds_pct_rounded_to_5", "gdp_fell"], G["turning"]["rows"])
    if M.get("history"): T["core_inflation_trend.csv"] = ("Core inflation trend, real time", ["quarter", "trend_pct", "trimmed_mean_quarter_annualised_pct"], M["history"])
    T["sahm_rule.csv"] = ("Sahm rule reading for Australia", ["month", "unemployment_3m_avg", "12m_low", "reading"], [[month(r[0])] + r[1:] for r in H["series"]])
    t = out["taylor"]; T["taylor_rule_inputs.csv"] = ("Taylor Rule inputs in use", ["input", "value", "source"], [[k, v, (t["assumptions"].get(k) or {}).get("source", "ABS or RBA, see dashboard.json")] for k, v in t["inputs"].items()])
    return T

def methods(out, T):
    G, M, H = out.get("gdp") or {}, out.get("inflation_trend") or {}, out["sahm"]; tu, n = G.get("turning"), lambda x, d=2: "n/a" if x is None else f"{x:.{d}f}"
    L = ["# Snowgum macro dashboard: methods and current test results", "", f"Rewritten by the pipeline at every refresh. This copy: {out['generated_at'][:16].replace('T', ' ')} UTC. "
         f"{sum(c['ok'] for c in out['checks'])} of {len(out['checks'])} data checks passed.", "", "Written for an economist who wants to check the work. The code is in this repository; every rule named here can be read there.", ""]
    L += ["## 1. GDP estimate", "", "**Target.** Quarterly growth in ABS chain-volume GDP, seasonally adjusted.", "", "**Models.** Several are run each week, out of sample and with only data published at each date. For each quarter the page uses the one with the smallest past error, "
          "pandemic quarters left out, and always shows a simple trend beside it. One exception: once a quarter has ended, the model that tracked it stays until the ABS publishes, unless "
          "another model has been better by more than luck would give (Diebold-Mariano p below 0.10). Without this the estimate could jump on the first day of a new quarter with no news. Added 27 December 2026.", "", "| Quarter | Target | Model | Quarters tested | Error (RMSE) | Trend's error | Ratio | p (Diebold-Mariano) |", "|---|---|---|---|---|---|---|---|"]
    for h, x in (G.get("horizons") or {}).items():
        s = x.get("score") or {}; L.append(f"| {h} | {x['target']} | `{x['model']}` | {s.get('n')} | {n(s.get('rmse'), 3)} | {n(s.get('rmse_trend'), 3)} | {n(s.get('ratio'))} | {n(s.get('dm_p'))} |")
    L += ["", "**Read this as it is:** a ratio near 1 means the point estimate is about as accurate as a simple trend. No model has yet beaten trend by a margin that could not be luck."
          if not any(x.get("beats_trend") for x in (G.get("horizons") or {}).values()) else "At least one model beats trend with p below 0.10.", ""]
    L += ["**Range.** The middle 68% of the model's own latest 40 out-of-sample errors, scaled for the point in the quarter. A wider range for weak quarters was tested on 22 December 2026 with rules fixed in advance. It did not improve accuracy, so it was not adopted (`pipeline/risk.py`).", ""]
    if tu:
        L += ["## 2. Odds of a fall in GDP", "", "A logistic curve in one index of surveys, jobs, housing and credit data, refitted at every run on published quarters since 1985, pandemic left out. A fall is growth the ABS prints as below zero. "
              "The rules and pass marks were committed before the first run; the designer had already seen which past quarters had falls, which is why each rule also had to pass with whole five-year blocks held out.", "",
              "| Test | Quarters | Falls | Brier score against the benchmark | Area under the ROC curve |", "|---|---|---|---|---|",
              f"| Real time, {tu['from']} to {tu['to']} | {tu['n']} | {tu['falls']} | {tu['brier_skill'] * 100:.0f}% better | {n(tu['auc'])} |", f"| Five-year blocks held out | {tu['held_out']['n']} | {tu['held_out']['falls']} | {tu['held_out']['brier_skill'] * 100:.0f}% better | {n(tu['held_out']['auc'])} |", "",
              "| Odds given at the time | Quarters | GDP fell in |", "|---|---|---|"] + [f"| {b['lo']}% to {b['hi']}% | {b['n']} | {b['falls']} |" for b in tu["bins"]] + ["",
              f"**Limits.** There are only {tu['falls']} falls in the real-time test, so the odds are uncertain and are rounded to {tu['step']} points. The past figures use today's version of GDP and of the surveys the RBA republishes, not the first prints. "
              "The test is re-scored at every run. If the odds stop beating the benchmark, or the held-out area drops below 0.70, they come off the page by themselves.", ""]
    L += ["## 3. Taylor Rule", "", "Balanced approach: r* + inflation + 0.5 x (inflation - 2.5) + Okun coefficient x (NAIRU - unemployment). The card shows the answer across the RBA's range for r*.", ""]
    for k, a in out["taylor"]["assumptions"].items(): L.append(f"- **{k} = {a['value']}** ({'sourced' if a.get('verified') else 'a convention, not an Australian estimate'}). {a['source']}")
    o = out["taylor"].get("okun_check")
    if o: L += ["", f"Using Australian estimates of the Okun coefficient ({o['low']} to {o['high']}) in place of 2.0 would change the central answer from {n(o['base'])}% to between {n(o['at_low'])}% and {n(o['at_high'])}%."]
    t = M.get("track_record") or {}
    L += ["", "## 4. Core inflation trend", "", "Local-level model of the quarterly trimmed mean, re-estimated by maximum likelihood at each date. "
          + (f"As a forecast of the next four quarters ({t['from']} to {t['to']}, {t['n']} forecasts) its error is {n(t['rmse_trend'])} points, against {n(t['rmse_last_year'])} for last year's rate (p {n(t['p_vs_last_year'])}) and {n(t['rmse_target'])} for the 2.5% target (p {n(t['p_vs_target'])}). The gain is not conclusive." if t.get("n") and t.get("p_vs_last_year") is not None and t["p_vs_last_year"] >= 0.1 else "")]
    c = H["calibrated"]
    L += ["", "## 5. Sahm rule for Australia", "", f"Three-month average unemployment less its 12-month low. The threshold of {n(c['thr'])} is fitted on {c['episodes']} downturns; anything from {n(c['range'][0])} to {n(c['range'][1])} works almost as well; leaving each downturn out in turn, it caught {c['leave_one_out_detected']} of {c['episodes']}.",
          "", "## 6. Data", "", "Official series come from the ABS Data API and the RBA statistical tables. Private surveys (NAB, Westpac-Melbourne Institute, S&P Global) are blended in a separate private system. Their values are not published here, and only pooled results leave it.", "",
          "| File | Contents |", "|---|---|"] + [f"| [{f}]({RAW}{f}) | {d} |" for f, (d, _, _) in T.items()] + ["", "Snowgum Financial Services. General information only, not personal financial advice.", ""]
    return "\n".join(L)

def write(out, folder, page, history=HISTORY):
    folder, history = pathlib.Path(folder), pathlib.Path(history); folder.mkdir(parents=True, exist_ok=True)
    T = tables(out, json.loads(history.read_text()) if history.exists() else None)
    for f, (_, head, rows) in T.items():
        with open(folder / f, "w", newline="") as h: w = csv.writer(h); w.writerow(head); w.writerows(rows)
    pathlib.Path(page).write_text(methods(out, T)); return sorted(T)
