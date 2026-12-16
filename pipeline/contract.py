"""What the approved page design reads from docs/data/dashboard.json. The design is frozen at a release tag while the data files keep changing,
so a field the approved page needs must not be renamed or dropped. Add fields freely; remove one only after a design that does not use it is live."""
NEEDS = ["generated_at", "status", "checks", "latest.unemployment_rate.value", "latest.gdp_qoq.value", "latest.trimmed_mean_annual.value", "latest.cash_rate_target.value",
         "taylor.inputs.cash", "taylor.inputs.pi", "taylor.inputs.u", "taylor.inputs.nairu", "taylor.inputs.rstar", "taylor.inputs.pit", "taylor.inputs.okun", "taylor.assumptions",
         "taylor.range.low", "taylor.range.high", "taylor.decision.cash", "sahm.u", "sahm.series", "sahm.recessions", "sahm.calibrated.thr", "sahm.threshold_table", "sahm.trigger_levels",
         "sahm.watch.av", "sahm.watch.la", "sahm.watch.uo", "sahm.watch.last", "gdp.status", "inflation_trend.status", "banner", "plain.summary", "plain.taylor", "plain.sahm"]
WORDS = {"taylor.range.low", "taylor.range.high", "taylor.decision.cash", "plain.summary", "plain.taylor", "plain.sahm"}

def missing(out):
    def has(p):
        x = out
        for k in p.split("."):
            if not isinstance(x, dict) or k not in x: return False
            x = x[k]
        return True
    worded = "plain" in out                   # a wording fault has its own check, and the page copes without the words
    return [p for p in NEEDS if not has(p) and (worded or p not in WORDS)]
