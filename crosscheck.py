"""Cross-check of an external model's data columns against the ABS. Reads a CSV the user places in reference/.
Reports how closely the external GDP and hours-worked columns match official ABS-derived figures. Discovery only."""
import pathlib, sys
import numpy as np, pandas as pd, yaml
from . import abs_api, inputs

def parse_quarter(s):
    y, q = str(s).replace(" ", "").split("Q")
    return pd.Period(f"{y}Q{q}", "Q")

def gdp_yoy(qoq):
    """Through-the-year growth compounded from the four latest quarterly changes."""
    f = 1 + qoq / 100
    return (f.rolling(4).apply(np.prod, raw=True) - 1) * 100

def hours_yoy(hours_m):
    q = hours_m.groupby(hours_m.index.asfreq("Q")).agg(["mean", "count"])
    q = q[q["count"] == 3]["mean"]
    return (q / q.shift(4) - 1) * 100

def compare(ext, ref, label):
    d = pd.concat([ext, ref], axis=1, keys=["external", "abs"]).dropna()
    d["diff"] = d["external"] - d["abs"]
    lines = [f"== {label}: {len(d)} overlapping quarters {d.index[0]} to {d.index[-1]}",
             f"   correlation {d['external'].corr(d['abs']):.3f}; mean absolute difference {d['diff'].abs().mean():.2f}; largest absolute difference {d['diff'].abs().max():.2f} pts; "
             f"quarters differing by more than 0.5 pts: {int((d['diff'].abs() > 0.5).sum())}"]
    worst = d.reindex(d["diff"].abs().sort_values(ascending=False).index).head(8)
    lines += ["   largest differences (quarter: external, ABS-derived, difference):"] + [f"     {q}: {r.external:6.2f}  {r['abs']:6.2f}  {r['diff']:+6.2f}" for q, r in worst.iterrows()]
    return "\n".join(lines), d

def main(csv="reference/gemini_model_export.csv", out="docs/data/crosscheck_report.txt"):
    ext = pd.read_csv(csv)
    ext.index = [parse_quarter(x) for x in ext.iloc[:, 0]]
    cfg = yaml.safe_load(open("config/series.yaml"))["abs"]["gdp_qoq"]
    g, _ = abs_api.select_series(abs_api.fetch_csv(cfg["dataflow_id"], "all", start="1959")[1], cfg["match"], [], "Q")
    spec = yaml.safe_load(open("config/nowcast_inputs.yaml"))["abs"]["hours_worked"]
    hrs, _ = abs_api.select_series(abs_api.fetch_csv(spec["dataflow_id"], "all", start="1978")[1], spec["match"], [], "M")
    parts = ["CROSS-CHECK OF THE EXTERNAL MODEL'S DATA AGAINST THE ABS (discovery only)", ""]
    t1, d1 = compare(ext["Observed_Real_GDP_YoY"], gdp_yoy(g), "Real GDP through-the-year growth (external vs compounded from ABS quarterly changes)")
    t2, d2 = compare(ext["ABS_Hours_Worked_YoY"], hours_yoy(hrs), "Aggregate monthly hours worked, through-the-year (external vs ABS)")
    parts += [t1, "", t2, ""]
    both = pd.concat([hours_yoy(hrs), gdp_yoy(g)], axis=1, keys=["hours", "gdp"]).dropna()
    parts.append(f"For reference, the correlation between OFFICIAL ABS hours growth and official GDP growth over the same period is {both['hours'].corr(both['gdp']):.3f} "
                 f"(external file: {ext['ABS_Hours_Worked_YoY'].corr(ext['Observed_Real_GDP_YoY']):.3f}).")
    text = "\n".join(parts)
    p = pathlib.Path(out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); print(text)

if __name__ == "__main__":
    main(*sys.argv[1:])
