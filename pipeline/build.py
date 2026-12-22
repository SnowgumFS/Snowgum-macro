"""Daily build: fetch -> verify -> model -> write docs/data/dashboard.json. Any critical failure exits non-zero
and leaves the last good file untouched."""
import argparse, datetime as dt, io, json, pathlib, sys
import pandas as pd, yaml
from . import abs_api, rba, models, verify
from .http import provenance, archive

OUT, PIN, AR = pathlib.Path("docs/data/dashboard.json"), pathlib.Path("config/pinned.json"), pathlib.Path("archive")

def xm(p): return p.year + (p.month - 1) / 12
def xq(p): return p.year + (p.quarter - 1) / 4

def review_text(out, S, sh, inputs):
    """One plain-text page for a human to eyeball the latest figures, model results and integrity checks."""
    L = [f"SNOWGUM MACRO REVIEW  (generated {out['generated_at']} UTC)", ""]
    L += ["LATEST OFFICIAL FIGURES", ""]
    for name, s in S.items():
        tail = list(s.items())[-6:]
        L.append(f"{name}: " + ",  ".join(f"{str(k)[:10]} {v:.2f}" for k, v in tail))
        L.append(f"    source: {out['sources'][name]['series']}")
    L += ["", "TAYLOR RULE INPUTS AND RESULT", ""]
    L.append("inputs: " + ", ".join(f"{k}={v}" for k, v in inputs.items()))
    kw = dict(rstar=inputs["rstar"], nairu=inputs["nairu"], pi=inputs["pi"], u=inputs["u"], pit=inputs["pit"], okun=inputs["okun"])
    for rule in ("taylor", "balanced", "inertial"):
        L.append(f"  {rule:9s}: {models.taylor(rule=rule, cash=inputs['cash'], **kw):.2f}%   (cash rate {inputs['cash']:.2f}%)")
    unver = [k for k, v in out["taylor"]["assumptions"].items() if not v.get("verified")]
    L.append("  UNVERIFIED assumptions still in use: " + (", ".join(unver) or "none"))
    L += ["", "SAHM RULE (monthly: 3-month average, its 12-month low, and the gap)", ""]
    for p, r in sh.tail(14).iterrows():
        L.append(f"  {p}   avg {r['avg']:.2f}   low {r['low']:.2f}   sahm {r['sahm']:.2f}")
    c = out["sahm"]["calibrated"]
    L.append(f"calibrated threshold (standard 3-month vs 12-month definition): {c['thr']:.2f}; near-best range {c['range'][0]:.2f} to {c['range'][1]:.2f}; "
             f"episodes {c['episodes']}; leave-one-out caught {c['leave_one_out_detected']} of {c['episodes']}; "
             f"fit: {c['params']['misses']:.0f} missed, {c['params']['false']:.0f} false alarms")
    e = out["sahm"]["episodes"]
    L.append(f"episodes used: GDP technical recessions {e['gdp_technical_recessions']}; unemployment surges {e['unemployment_surges']}; merged {e['merged']}")
    L.append("what each threshold would have done (standard definition): caught / missed / false alarms")
    L.append("(alarms under 9 months old are PENDING: their outcome is not known yet, so they are not counted as false)")
    for r in out["sahm"]["threshold_table"]:
        pend = f"   PENDING: {', '.join(r['pending'])}" if r["pending"] else ""
        L.append(f"  {r['thr']:.2f}: {r['caught']} / {r['missed']} / {r['false_alarms']}   alarms at {', '.join(r['alarms']) or 'none'}{pend}")
    s = out["sahm"]["sensitivity"]
    L.append(f"sensitivity only: best over other smoothing/lookback choices = {s['best_any_definition']}; leave-one-out caught {s['leave_one_out_detected']}")
    L.append("unemployment needed for next print(s) to reach each threshold (None = cannot):")
    for t, d in out["sahm"]["trigger_levels"].items():
        L.append(f"  threshold {t}: " + ", ".join(f"{h}: {('%.2f' % v) if v is not None else 'None'}" for h, v in d.items()))
    L += ["", "INTEGRITY CHECKS", ""]
    for ch in out["checks"]:
        L.append(("PASS  " if ch["ok"] else "FAIL  ") + ch["check"] + "  -  " + str(ch["detail"]))
    return "\n".join(L) + "\n"

def discover(cfg):
    """Prints, per series spec, the dataflows to scan and the candidate series inside them (recent data only)."""
    flows = abs_api.list_dataflows()
    for name, spec in cfg["abs"].items():
        print(f"\n===== [{name}] =====")
        if spec.get("skip_discover"):
            print("Labels already confirmed in an earlier discovery run; skipped.")
            continue
        scan = list(spec.get("scan") or ([spec["dataflow_id"]] if spec.get("dataflow_id") else []))
        if not scan:
            exact = [i for i, n in flows if n.lower() == spec.get("dataflow_name", "").lower()]
            scan = exact
        if not scan:
            terms = [t.lower() for t in spec.get("search", [])]
            hits = [(i, n) for i, n in flows if any(t in n.lower() for t in terms) and not i.startswith(("C21_", "C16_", "ABS_C", "ABS_CENSUS"))]
            print(f"No dataflow selected. Keyword search {terms} found {len(hits)} non-Census flows:")
            for h in hits[:60]: print("   ", h)
            continue
        for flow in scan:
            try:
                _, raw = abs_api.fetch_csv(flow, "all", start="2025")
                df = pd.read_csv(io.BytesIO(raw), dtype=str)
                dims = [c for c in df.columns if not c.upper().startswith(("TIME_PERIOD", "OBS_"))]
                ids = df[dims].fillna("").agg(" | ".join, axis=1).unique()
                allm = [i for i in ids if all(m.lower() in i.lower() for m in spec["match"])]
                first = [i for i in ids if spec["match"][0].lower() in i.lower()]
                print(f"\n-- flow {flow}: {len(df)} rows, {len(ids)} series. Dimensions: {dims}")
                print(f"   matching ALL terms {spec['match']}: {len(allm)}")
                for i in allm[:15]: print("     ALL:", i)
                print(f"   containing '{spec['match'][0]}': {len(first)}")
                for i in first[:60]: print("     ", i)
            except Exception as e:
                print(f"\n-- flow {flow}: could not scan ({e})")

def headline_cpi():
    """Headline CPI, year-ended % change (original series, as the ABS reports it), for the reference strip in the banner. Optional:
    a failure shows a dash in the banner and never blocks publication."""
    try:
        _, raw = abs_api.fetch_csv("CPI", "3.10001.10.50.M", start="2024")
        s, ident = abs_api.select_series(raw, ["3: Percentage change from previous year |", "| 10001: All groups CPI |", "| 10: Original |"], [], "M")
        return {"period": str(s.index[-1]), "value": round(float(s.iloc[-1]), 2), "series": ident}
    except Exception as e:
        print("headline CPI for the banner not available:", e)
        return None

def headline_gdp(g_pub):
    """GDP growth over the year to the latest quarter, for the banner: from the ABS chain-volume GDP level (seasonally adjusted),
    which is how the ABS computes its own year-ended figure. Verified before use: the level's latest quarter must be the latest
    published quarter, and its q/q change must round to the published q/q growth. Returns (banner entry or None, check)."""
    try:
        from . import component_model as CM
        L = CM.gdp_level().dropna()
        t = L.index[-1]
        qoq = (float(L[t]) / float(L[t - 1]) - 1) * 100
        yoy = (float(L[t]) / float(L[t - 4]) - 1) * 100
        same_q = t == g_pub.index[-1]
        agrees = same_q and abs(round(qoq, 1) - float(g_pub.iloc[-1])) <= 0.051
        detail = (f"ANA_EXP chain-volume GDP to {t}: q/q {qoq:.2f}% vs published {float(g_pub.iloc[-1]):.1f}% ({g_pub.index[-1]}); "
                  f"year-ended {yoy:.2f}%")
        chk = verify._res("gdp_annual: chain-volume level agrees with published q/q growth", agrees, detail, critical=False)
        if not agrees:
            print("annual GDP for the banner withheld:", detail); return None, chk
        return {"period": str(t), "value": round(yoy, 2), "qoq": round(float(g_pub.iloc[-1]), 2),
                "series": "ANA_EXP: Gross domestic product, chain volume measures, seasonally adjusted (VCH, GPM, SSS)"}, chk
    except Exception as e:
        print("annual GDP for the banner not available:", e)         # the banner shows a dash; nothing to verify
        return None, None

def okun_check(inputs, ass):
    """What the range of Australian estimates of the Okun coefficient would do to the rule at the central assumptions."""
    o = ass["okun"]
    if "low" not in o: return None
    at = lambda k: round(models.taylor(inputs["rstar"], inputs["nairu"], inputs["pi"], inputs["u"], inputs["pit"], k, rule="balanced"), 2)
    return {"low": o["low"], "high": o["high"], "base": at(o["value"]), "at_low": at(o["low"]), "at_high": at(o["high"])}

def run(cfg, ass):
    today, prov, checks, S = pd.Timestamp.today().normalize(), {}, [], {}
    pins = json.loads(PIN.read_text()) if PIN.exists() else {}
    flows, cache = abs_api.list_dataflows(), {}
    for name, spec in cfg["abs"].items():
        flow = abs_api.resolve_flow(spec, flows)
        s = None
        for key in ([spec["key"], "all"] if spec.get("key") else ["all"]):
            try:
                if (flow, key) not in cache: cache[(flow, key)] = abs_api.fetch_csv(flow, key)
                url, raw = cache[(flow, key)]
                s, ident = abs_api.select_series(raw, spec["match"], spec["exclude"], spec["freq"])
                break
            except Exception as e:
                print(f"[{name}] key '{key}' failed: {e}")
                err = e
        if s is None:
            raise err
        S[name] = s; prov[name] = {**provenance(url, raw), "series": ident, "dataflow": flow}
        archive(name, raw, AR); pins_new = {"flow": flow, "identity": ident}
        checks.append(verify._res(f"{name}: identity matches pinned", name not in pins or pins[name] == pins_new, ident))
        pins[name] = pins.get(name, pins_new)
    for name, spec in cfg["rba"].items():
        raw, s, ident = rba.fetch_series(spec["url"], spec["series_id"], spec["title_contains"])
        S[name] = s; prov[name] = {**provenance(spec["url"], raw), "series": ident}; archive(name, raw, AR)
    for name, s in S.items():
        spec = cfg["abs"].get(name) or cfg["rba"][name]
        checks += verify.check_series(name, s, {**spec, "freq": spec.get("freq")}, today)
        prev = AR / name / "series.json"
        if prev.exists():
            old = pd.Series(json.loads(prev.read_text()))
            checks.append(verify.check_revisions(name, pd.Series({str(k): v for k, v in s.items()}), old, spec.get("revision_tol", 1.0)))
    fred_check, inc = verify.check_sahm_vs_fred(today)
    checks.append(fred_check)
    bad = [c for c in checks if c["critical"] and not c["ok"]]
    if bad:
        for c in checks: print(("PASS " if c["ok"] else "FAIL ") + c["check"], "-", c["detail"])
        sys.exit("Integrity checks failed; nothing published.")

    u, g, tm, cash = S["unemployment_rate"], S["gdp_qoq"], S["trimmed_mean_annual"], S["cash_rate_target"]
    cash, cash_note = rba.announced(cash); print("cash rate:", cash_note)          # on decision day the RBA's own table has the outcome before table F1 does
    A = {k: v["value"] for k, v in ass.items()}
    inputs = dict(cash=float(cash.iloc[-1]), pi=float(tm.iloc[-1]), u=float(u.iloc[-1]), **A)
    sh = models.sahm(u, include_current=inc)
    ons_g, ons_u = models.onsets_from_gdp(g), models.onsets_from_unemployment(u)
    union = models.merge_episodes(sorted(set(ons_g) | set(ons_u)), window=24)
    # Headline threshold: calibrated on the SAME definition the dashboard displays (3-month average vs 12-month low).
    cal = models.calibrate(u, union, ks=(3,), lbs=(12,), include_current=inc, end=u.index[-1])
    thr = cal["best"]["thr"]
    # Sensitivity only: other smoothing/lookback choices. Never mixed into the headline threshold.
    sens = models.calibrate(u, union, include_current=inc, end=u.index[-1])
    ttab = models.threshold_table(u, union, include_current=inc)
    neg, rec, start = (g < 0).values, [], None
    for i, n in enumerate(neg):
        if n and start is None: start = i
        if (not n or i == len(neg) - 1) and start is not None:
            end = i if n else i - 1
            if end - start >= 1: rec.append([xq(g.index[start]), xq(g.index[end]) + .25])
            start = None
    trig = {f"{t}": {f"h{h}": models.trigger_level(u, t, h, include_current=inc) for h in (1, 2, 3)} for t in (0.5, 0.75, thr)}
    out = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "status": "ok",
           "taylor": {"inputs": inputs, "assumptions": ass},
           "sahm": {"u": [[round(xm(p), 4), round(float(v), 2)] for p, v in u.items()], "recessions": rec,
                    "series": [[round(xm(p), 4), round(float(r["avg"]), 3), round(float(r["low"]), 3), round(float(r["sahm"]), 3)]
                               for p, r in sh.iterrows()],
                    "convention": {"include_current": inc},
                    "calibrated": {"thr": thr, "range": cal["thr_range"], "episodes": cal["n_episodes"],
                                   "leave_one_out_detected": cal["loeo_detected"],
                                   "params": {k: cal["best"][k] for k in ("k", "lb", "misses", "false")}},
                    "episodes": {"gdp_technical_recessions": [str(o) for o in ons_g],
                                 "unemployment_surges": [str(o) for o in ons_u], "merged": [str(o) for o in union]},
                    "threshold_table": ttab,
                    "sensitivity": {"best_any_definition": {k: (float(v) if k != "table" else None) for k, v in sens["best"].items()},
                                    "leave_one_out_detected": sens["loeo_detected"]},
                    "watch": dict(us=float(u.iloc[-2]), uo=float(u.iloc[-1]), av=float(sh["avg"].iloc[-1]),
                                  la=float(sh["low"].iloc[-1]), lb=float(sh["low"].iloc[-1]), ct=thr,
                                  prev=str(u.index[-2]), last=str(u.index[-1]),
                                  next=str(u.index[-1] + 1), next2=str(u.index[-1] + 2)),
                    "trigger_levels": trig},
           "latest": {n: {"period": str(s.index[-1])[:10], "value": round(float(s.iloc[-1]), 3)} for n, s in {**S, "cash_rate_target": cash}.items()},
           "sources": prov, "checks": checks}
    ga, gchk = headline_gdp(g)
    if gchk: out["checks"].append(gchk)
    out["banner"] = {"cpi_headline_annual": headline_cpi(), "gdp_annual": ga}
    from . import gdp_live, inflation_trend
    out["gdp"] = gdp_live.daily(g, today)
    try:                                         # the pre-release record and scoreboard; a fault is flagged but never stops the numbers
        from . import official
        official.update(out["gdp"], g, today)
    except Exception as e:
        print("::warning::pre-release record not updated:", type(e).__name__, e)
        out["checks"].append(verify._res("pre-release GDP record updated", False, f"{type(e).__name__}: {str(e)[:200]}", critical=False))
    out["inflation_trend"] = inflation_trend.daily()
    try:                                         # new and moved ABS release dates are taken straight from the ABS calendar, so nobody has to type them in
        from . import release_dates, plain as _c
        for t in release_dates.update(_c.CALENDAR, today): print("release calendar:", t)
    except Exception as e: print("::warning::release calendar not updated:", type(e).__name__, e)
    try:                                         # the estimate's history and the comparison table: extras, so a fault leaves them out and is flagged
        from . import history, compare, plain as _p
        rel = yaml.safe_load(open(_p.CALENDAR)); seen = {**_p.markers(out), "rba": _p.rba_decision(cash, today, rel, {})["date"]}
        history.update(out["gdp"], rel, today, seen=seen); out["comparisons"] = compare.build(out, today)
    except Exception as e:
        print("::warning::history or comparisons not updated:", type(e).__name__, e)
        out["checks"].append(verify._res("estimate history and comparisons updated", False, f"{type(e).__name__}: {str(e)[:200]}", critical=False))
    print("Core inflation trend:", out["inflation_trend"].get("status"), out["inflation_trend"].get("reason", ""))
    print("GDP nowcast:", out["gdp"].get("status"), out["gdp"].get("reason", ""))
    try:                                         # the plain-English wording; a fault here must not stop the numbers publishing
        from . import plain
        prev_out = json.loads(OUT.read_text()) if OUT.exists() else None
        plain.build(out, cash, ass["rstar"], today, prev_out, plain.fetch_business_move())
        print("Summary:", " ".join(out["plain"]["summary"]))
    except Exception as e:
        print("::warning::plain-English wording not generated:", type(e).__name__, e)
        out["checks"].append(verify._res("plain-English wording generated", False, f"{type(e).__name__}: {str(e)[:200]}", critical=False))
    out["taylor"]["okun_check"] = okun_check(inputs, ass)
    from . import contract
    gone = contract.missing(out)
    out["checks"].append(verify._res("every field the approved page design needs is present", not gone, "missing: " + ", ".join(gone) if gone else f"{len(contract.NEEDS)} fields", critical=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), default=float))
    try:                                         # the same figures as plain tables, and the methods page with today's test results
        from . import downloads
        downloads.write(out, OUT.parent / "csv", pathlib.Path("docs/METHODS.md"))
    except Exception as e: print("::warning::downloads not written:", type(e).__name__, e)
    try:
        from . import render_page
        render_page.render()
    except Exception as e:                       # the page is cosmetic next to the data: never block publication
        print("dashboard page not rendered:", e)
    (OUT.parent / "review.txt").write_text(review_text(out, S, sh, inputs))
    PIN.write_text(json.dumps(pins, indent=1))
    for name, s in S.items():
        (AR / name).mkdir(parents=True, exist_ok=True)
        (AR / name / "series.json").write_text(json.dumps({str(k): float(v) for k, v in s.items()}))
    print(f"Published {OUT}: {len(checks)} checks passed")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--discover", action="store_true"); a = ap.parse_args()
    cfg = yaml.safe_load(open("config/series.yaml")); ass = yaml.safe_load(open("config/assumptions.yaml"))
    discover(cfg) if a.discover else run(cfg, ass)
