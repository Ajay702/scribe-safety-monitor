"""Measure the checker on OmissionBench (CC BY 4.0): single-error notes and their verified clean twins.

    python -m scribe_monitor.evaluate --pairs 150 --workers 4

Sample: stratified by error class at a fixed seed, drawn from as few consultations as possible (each consultation's
fact list is extracted once and shared by its notes). Metrics follow the benchmark's own protocol:
- paired discrimination: the errored note must score worse than its own clean twin (ties count half; chance 0.5),
  reported separately for omissions and commissions (added or changed content);
- note-level rule "flag any note with a critical finding": detection on errored notes whose injected error is
  graded critical, against the false-alarm rate on clean notes.
95% intervals by bootstrap over consultations.
"""
import argparse, json, os, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from .checker import extract_facts, check_note, score, flagged

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results")
QUOTA = {"omit-complete": 0.30, "omit-partial": 0.20, "change": 0.27, "add": 0.23}


def load_pairs():
    return [p for p in json.load(open(os.path.join(DATA, "dataset_v2.json")))["pairs"] if p["eval_set"]]


def transcript(key):
    stratum, cid = key.split("|")
    return open(os.path.join(DATA, "transcripts", stratum, cid + ".txt")).read()


def sample(pairs, n, seed=20261208, per_consult=3):
    rnd = random.Random(seed)
    by = {}
    for p in pairs: by.setdefault(p["key"], []).append(p)
    keys = sorted(by); rnd.shuffle(keys)
    want = {c: round(n * q) for c, q in QUOTA.items()}
    got = []
    for k in keys:
        ps = by[k][:]; rnd.shuffle(ps); took = 0
        for p in ps:
            if want.get(p["class"], 0) > 0 and took < per_consult:
                got.append(p); want[p["class"]] -= 1; took += 1
        if sum(want.values()) <= 0: break
    return got


def run(n, workers, model):
    os.makedirs(OUT, exist_ok=True)
    pairs = sample(load_pairs(), n)
    keys = sorted({p["key"] for p in pairs})
    clean = {p["key"]: p["clean"] for p in pairs}
    print(f"{len(pairs)} pairs over {len(keys)} consultations")

    facts = {}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(extract_facts, transcript(k), model): k for k in keys}
        for i, f in enumerate(as_completed(fut), 1):
            facts[fut[f]] = f.result(); print(f"facts {i}/{len(keys)}", flush=True)

    jobs = [("clean", k, k, clean[k]) for k in keys] + [("errored", p["pair_id"], p["key"], p["errored"]) for p in pairs]
    notes = {}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(check_note, transcript(k), facts[k], text, model): (role, nid, k) for role, nid, k, text in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            role, nid, k = fut[f]
            try:
                fs, raw = f.result()
            except Exception as e:
                print("FAILED", nid, e); continue
            notes[nid] = {"role": role, "key": k, "findings": fs, "score": score(fs), "flagged": flagged(fs)}
            print(f"notes {i}/{len(jobs)}", flush=True)

    json.dump({"pairs": [{k: p[k] for k in ("pair_id", "key", "class", "type", "severity", "what", "change")} for p in pairs],
               "facts": facts, "notes": notes, "model": model}, open(os.path.join(OUT, "eval.json"), "w"), indent=1)
    m = metrics()
    print(json.dumps(m, indent=1))


def _paired(rows):
    return sum(1.0 if e > c else 0.5 if e == c else 0.0 for e, c in rows) / len(rows) if rows else None


def metrics(path=None, boots=2000, seed=7):
    d = json.load(open(path or os.path.join(OUT, "eval.json")))
    notes = d["notes"]
    rows = []
    for p in d["pairs"]:
        e, c = notes.get(p["pair_id"]), notes.get(p["key"])
        if e and c: rows.append((p, e, c))
    keys = sorted({p["key"] for p, _, _ in rows})
    cleans = {k: notes[k] for k in keys if k in notes}

    def compute(ks):
        R = [r for k in ks for r in rows if r[0]["key"] == k]
        C = [cleans[k] for k in ks if k in cleans]
        om = [(e["score"], c["score"]) for p, e, c in R if p["type"] == "omit"]
        co = [(e["score"], c["score"]) for p, e, c in R if p["type"] != "omit"]
        crit = [e["flagged"] for p, e, c in R if p["severity"] == "critical"]
        cal = [e["cal"] for p, e, c in R if p["severity"] == "critical"]
        return {"paired_omission": _paired(om), "paired_commission": _paired(co),
                "detect_critical_cal": sum(cal) / len(cal) if cal else None,
                "clean_flag_rate_cal": sum(c["cal"] for c in C) / len(C) if C else None,
                "detect_critical": sum(crit) / len(crit) if crit else None,
                "clean_flag_rate": sum(c["flagged"] for c in C) / len(C) if C else None,
                "n_omission": len(om), "n_commission": len(co), "n_critical": len(crit), "n_clean": len(C)}

    # calibrated rule: flag a note scoring above the 90th percentile of clean-note scores, the threshold learned on
    # other consultations only (5 folds by consultation), so no note is judged by a threshold it helped set
    folds = {k: i % 5 for i, k in enumerate(keys)}
    for i in range(5):
        cs = sorted(cleans[k]["score"] for k in keys if folds[k] != i and k in cleans)
        T = cs[int(0.9 * (len(cs) - 1))]
        for p, e, c in rows:
            if folds[p["key"]] == i: e["cal"] = e["score"] > T
        for k in keys:
            if folds[k] == i and k in cleans: cleans[k]["cal"] = cleans[k]["score"] > T
    thr = sorted(c["score"] for c in cleans.values())[int(0.9 * (len(cleans) - 1))]

    point = compute(keys)
    rnd = random.Random(seed); samples = []
    for _ in range(boots):
        samples.append(compute([rnd.choice(keys) for _ in keys]))
    ci = {}
    for m in ("paired_omission", "paired_commission", "detect_critical", "clean_flag_rate", "detect_critical_cal", "clean_flag_rate_cal"):
        v = sorted(s[m] for s in samples if s[m] is not None)
        ci[m] = [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)]
    by_class = {}
    for cls in ("omit-complete", "omit-partial", "change", "add"):
        r = [(e["score"], c["score"]) for p, e, c in rows if p["class"] == cls]
        by_class[cls] = {"paired": round(_paired(r), 3) if r else None, "n": len(r)}
    out = {"point": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in point.items()}, "ci95": ci,
           "by_class": by_class, "threshold": thr, "consultations": len(keys), "model": d.get("model")}
    json.dump(out, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--pairs", type=int, default=150)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--model", default="sonnet")
    a.add_argument("--metrics-only", action="store_true")
    x = a.parse_args()
    print(json.dumps(metrics(), indent=1)) if x.metrics_only else run(x.pairs, x.workers, x.model)
