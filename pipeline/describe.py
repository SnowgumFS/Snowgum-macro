"""Plain descriptions of what the live GDP estimates are made from, generated from the model in use that day, so the page stays true if the
model changes. Nothing here describes a model by hand for a date: the model's name and its input list decide the words."""
import pathlib, yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
GROUPS = {"business": "business surveys", "pmi": "purchasing managers’ surveys", "consumer": "consumer surveys", "labour": "jobs data", "housing_credit": "housing and credit data"}
BRIDGES = "Averages many small models, each linking one economic indicator to GDP, and gives more weight to those that have done better in the past."
USES_PARTS = ("components", "components_adj")          # the only models in which the spending figures can move the estimate

def join(xs): return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + (", and " if " and " in xs[-1] and len(xs) > 2 else " and ") + xs[-1]

def public_inputs():
    y = yaml.safe_load(open(ROOT / "config/nowcast_inputs.yaml")); return {k for part in y.values() for k in part}

def index_groups(source, cfg=None, public=None):
    """The kinds of data in the index today: all of them when the private surveys are blended in, otherwise only those with a public series."""
    cfg = cfg or yaml.safe_load(open(ROOT / "config/adjustment.yaml")); public = public if public is not None else public_inputs()
    used = {v["group"] for k, v in cfg["indicators"].items() if source == "blended" or k in public}
    return [GROUPS[g] for g in GROUPS if g in used]

def model(name, source, cfg=None, public=None):
    cfg = cfg or yaml.safe_load(open(ROOT / "config/adjustment.yaml"))
    idx = f"an index of {join(index_groups(source, cfg, public))}"
    texts = {
        "trend_adj": f"Starts from recent average growth (the simple trend) and moves it up or down with {idx}, by no more than {cfg['cap']} points.",
        "components": "Adds up an estimate for each part of spending, from that part’s own official figures as they are published.",
        "components_adj": f"Adds up an estimate for each part of spending as its official figures are published. Until they are, it starts from recent average growth and {idx}.",
        "legacy_combo_anchored": BRIDGES + " The result is held close to average growth over the last 12 quarters.",
        "combo_anchored_ex": BRIDGES + " The result is held close to average growth over the last 12 quarters, and the pandemic is left out when the models are fitted.",
        "combo_trend": BRIDGES + " The result is measured from the simple trend.",
        "factor_trend": "Reduces many economic indicators to a few common movements and measures them from the simple trend.",
        "pls_trend": "Combines many economic indicators into the one index that has tracked GDP best, measured from the simple trend.",
        "ridge_cv_trend": "Uses many economic indicators at once, with the weight on each kept small to avoid chance patterns, measured from the simple trend."}
    return texts.get(name)

def build(G):
    """{horizon: text, inputs: text, parts: text, parts_used: bool}. A model with no description gives no text rather than a wrong one."""
    H, src = G.get("horizons") or {}, G.get("source"); names = [x["model"] for x in H.values()]
    out = {h: model(x["model"], src) for h, x in H.items()}; used = any(n in USES_PARTS for n in names)
    if names and all(n == "trend_adj" for n in names):
        out["inputs"] = (f"Today’s estimates use past GDP growth and {join(index_groups(src))}. The other inputs listed do not feed today’s estimates: they feed the "
                         "other models we test against them, and the table of spending parts.")
    else: out["inputs"] = "Which of these feed an estimate depends on the model in use, described under each estimate."
    out["parts"] = ("These figures feed at least one of today’s estimates." if used else "These figures are for information. They do not feed today’s estimates: in testing, adding them did not make the estimates more accurate.")
    out["parts_used"] = used
    return out
