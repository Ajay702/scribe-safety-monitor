"""Build the static dashboard (site/index.html) from the evaluation results. No server, no keys.

    python -m scribe_monitor.build
"""
import json, os
from .evaluate import OUT, DATA, transcript
from .hazards import live_log, census_prior, HAZARDS, MATRIX, CONSEQ, LIKELY, BANDS
from .monitor import simulate, tune_h, weekly_stream, Cusum, wilson, sample_size

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")

# scenario for the replay: the published census found a verified failure in 31.3% of real scribe notes. We ask:
# if a supplier update quietly pushed that to 60%, how fast would a 40-notes-a-week audit notice?
SCENARIO = {"per_week": 40, "q0": 0.313, "q1": 0.60, "change_week": 12, "weeks": 26}
GRID = {"per_week": [20, 40, 60], "q1": [0.45, 0.60, 0.80]}


def main():
    ev = json.load(open(os.path.join(OUT, "eval.json")))
    m = json.load(open(os.path.join(OUT, "metrics.json")))
    notes, pairs, facts = ev["notes"], ev["pairs"], ev["facts"]
    rule = "cal" if (m["point"]["detect_critical_cal"] - m["point"]["clean_flag_rate_cal"]) > \
                    (m["point"]["detect_critical"] - m["point"]["clean_flag_rate"]) else "critical"
    thr = m["threshold"]
    flag = (lambda n: n["score"] > thr) if rule == "cal" else (lambda n: n["flagged"])
    fc = [flag(n) for n in notes.values() if n["role"] == "clean"]
    fe = [flag(n) for n in notes.values() if n["role"] == "errored"]
    det, fa = sum(fe) / len(fe), sum(fc) / len(fc)
    S = SCENARIO
    p0, p1 = S["q0"] * det + (1 - S["q0"]) * fa, S["q1"] * det + (1 - S["q1"]) * fa
    h = tune_h(fc, fe, per_week=S["per_week"], q0=S["q0"], p0=p0, p1=p1)
    sim = simulate(fc, fe, per_week=S["per_week"], q0=S["q0"], q1=S["q1"], change_week=S["change_week"],
                   weeks=S["weeks"] + 40, h=h, p0=p0, p1=p1)
    # monthly check by a plain percentage, for comparison: alarm if a 4-week rate exceeds its 95% upper limit
    stream = weekly_stream(fc, fe, per_week=S["per_week"], q0=S["q0"], q1=S["q1"], change_week=S["change_week"], weeks=S["weeks"], seed=21)
    import random
    rnd = random.Random(4); c = Cusum(p0, p1, h); cus, alarm = [], None
    for w, k in enumerate(stream):                    # notes arrive in random order within the week
        week = [True] * k + [False] * (S["per_week"] - k); rnd.shuffle(week); peak = 0.0
        for f in week:
            if c.add(f) and alarm is None: alarm = w
            peak = max(peak, c.s)
        cus.append(round(peak, 2))                    # the week's highest point, so the chart and the alert agree

    grid = []                                          # planning table: audit size x size of the rise
    for per in GRID["per_week"]:
        for q1 in GRID["q1"]:
            a0, a1 = S["q0"] * det + (1 - S["q0"]) * fa, q1 * det + (1 - q1) * fa
            hh = tune_h(fc, fe, per_week=per, q0=S["q0"], p0=a0, p1=a1)
            r = simulate(fc, fe, per_week=per, q0=S["q0"], q1=q1, change_week=52, weeks=120, h=hh, p0=a0, p1=a1, runs=800)
            grid.append({"per_week": per, "q1": q1, **r})
    year = next(g for g in grid if g["per_week"] == S["per_week"] and g["q1"] == S["q1"])

    prior, census_n = census_prior(DATA)
    audited = [n["findings"] for n in notes.values()]
    hz = live_log(audited, len(audited), prior)

    by_pair = {p["pair_id"]: p for p in pairs}
    ui_notes = []
    for nid, n in notes.items():
        p = by_pair.get(nid)
        ui_notes.append({"id": nid, "key": n["key"], "role": n["role"], "score": round(n["score"], 2), "flag": flag(n),
                         "findings": n["findings"], "injected": p and {"what": p["what"], "class": p["class"], "severity": p["severity"]},
                         "text": next((x["errored"] for x in _pairs() if x["pair_id"] == nid), None) if p else _clean(n["key"])})
    data = {"metrics": m, "rule": rule, "threshold": thr, "det": det, "fa": fa, "scenario": S, "p0": p0, "p1": p1, "h": h,
            "sim": sim, "grid": grid, "year": year, "stream": stream, "cusum": cus, "alarm": alarm, "hazards": hz, "census_n": census_n,
            "matrix": MATRIX, "conseq": CONSEQ, "likely": LIKELY, "bands": BANDS,
            "notes": sorted(ui_notes, key=lambda x: (x["key"], x["role"] != "clean")),
            "transcripts": {k: transcript(k) for k in facts}, "facts": facts,
            "plan": {"n_for_5pt": sample_size(0.313, 0.05), "n_for_10pt": sample_size(0.313, 0.10)},
            "wilson_example": wilson(round(0.313 * 80), 80)}
    os.makedirs(SITE, exist_ok=True)
    html = open(os.path.join(ROOT, "scribe_monitor", "template.html")).read().replace("/*DATA*/null", json.dumps(data))
    # styles compiled once with the Tailwind CLI (see README), inlined so the page works offline
    css = open(os.path.join(ROOT, "scribe_monitor", "tailwind.css")).read()
    html = html.replace('<script src="https://cdn.tailwindcss.com"></script>', f"<style>{css}</style>")
    open(os.path.join(SITE, "index.html"), "w").write(html)
    json.dump({k: data[k] for k in ("rule", "threshold", "det", "fa", "scenario", "p0", "p1", "h", "sim", "grid", "year", "alarm", "plan")},
              open(os.path.join(OUT, "monitoring.json"), "w"), indent=1)
    print(f"site/index.html  rule={rule} det={det:.2f} fa={fa:.2f} h={h} sim={sim}")


_P = None
def _pairs():
    global _P
    if _P is None: _P = json.load(open(os.path.join(DATA, "dataset_v2.json")))["pairs"]
    return _P


def _clean(key):
    return next(x["clean"] for x in _pairs() if x["key"] == key)


if __name__ == "__main__":
    main()
