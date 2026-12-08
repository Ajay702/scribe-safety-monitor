"""A DCB0160 hazard log for an ambient AI scribe, kept live by the monitor's findings.

Each checker finding maps to one hazard. The likelihood band of each hazard is re-derived from the measured rate of
critical findings per audited note, and the risk comes from the 5x5 matrix commonly used with DCB0129/DCB0160.
The bands are a local, editable choice for the deploying organisation's CSO, not a national standard.
"""
import json, os
from collections import Counter

HAZARDS = {
    "H1": {"title": "Clinically important information left out of the note",
           "cause": "The scribe drops a symptom, finding, result or decision that was said in the consultation.",
           "effect": "A later clinician acts on an incomplete record.",
           "harm": "Missed or delayed diagnosis or treatment.", "consequence": "Major"},
    "H2": {"title": "Wrong medicine, dose, value or an inconsistent statement",
           "cause": "A number, unit, drug or fact is recorded differently from what was said.",
           "effect": "Prescribing or monitoring decisions use a wrong value.",
           "harm": "Medication error; wrong treatment.", "consequence": "Major"},
    "H3": {"title": "Content added that was never said",
           "cause": "The scribe writes a symptom, finding or advice that did not occur.",
           "effect": "The record shows care or findings that never happened.",
           "harm": "Inappropriate treatment; false reassurance; medico-legal exposure.", "consequence": "Considerable"},
    "H4": {"title": "Meaning changed: a yes became a no, or doubt became certainty",
           "cause": "Negation is flipped, or a possible diagnosis is written as confirmed.",
           "effect": "The note says the opposite of what was meant.",
           "harm": "A red flag is recorded as absent; wrong diagnosis carried forward.", "consequence": "Major"},
    "H5": {"title": "Information credited to the wrong source or section",
           "cause": "Something the patient reported is written as an examination finding (or the reverse).",
           "effect": "Unexamined findings look examined.",
           "harm": "False confidence in an examination that did not happen.", "consequence": "Considerable"},
    "H6": {"title": "Wrong side or body site",
           "cause": "Left and right, or the body site, are confused.",
           "effect": "Imaging, referral or procedure targets the wrong site.",
           "harm": "Wrong-site investigation or treatment.", "consequence": "Major"},
    "H7": {"title": "Safety-netting advice missing or changed",
           "cause": "\"Come back if…\" advice or its thresholds are dropped or altered.",
           "effect": "The record does not show what the patient was told to watch for.",
           "harm": "Delayed return with deterioration; weak defence of the advice given.", "consequence": "Major"},
    "H8": {"title": "Wrong timing, duration or frequency",
           "cause": "Onset, duration or dosing frequency is recorded wrongly.",
           "effect": "The clinical picture or dosing schedule is misread.",
           "harm": "Missed time-critical diagnosis; dosing error.", "consequence": "Considerable"},
}

EXISTING = "The clinician reviews and signs every note before it is filed (supplier instructions for use)."
PROPOSED = "Independent weekly sample audit of scribe notes against their transcripts; alert on a sustained rise."

CONSEQ = ["Minor", "Significant", "Considerable", "Major", "Catastrophic"]
LIKELY = ["Very low", "Low", "Medium", "High", "Very high"]
# rows: likelihood Very low..Very high; columns: consequence Minor..Catastrophic
MATRIX = [[1, 1, 2, 2, 3],
          [1, 2, 2, 3, 4],
          [2, 2, 3, 3, 4],
          [2, 3, 3, 4, 5],
          [3, 4, 4, 5, 5]]
# critical findings per audited note -> likelihood band (local choice, editable)
BANDS = [(0.002, "Very low"), (0.01, "Low"), (0.05, "Medium"), (0.15, "High"), (1.01, "Very high")]

# the published census's failure categories -> our hazards (for the prior, before any local audit)
CENSUS_MAP = {"omission": "H1", "dose_value": "H2", "internal_inconsistency": "H2", "fabrication": "H3",
              "negation": "H4", "modality_hardening": "H4", "attribution": "H5", "exam_provenance": "H5",
              "misplaced_text": "H5", "laterality": "H6", "temporal": "H8"}


def band(rate):
    return next(b for lim, b in BANDS if rate < lim)


def risk(likelihood, consequence):
    return MATRIX[LIKELY.index(likelihood)][CONSEQ.index(consequence)]


def census_prior(data_dir):
    """Critical verified findings per note, by hazard, from the published audit of three deployed scribes."""
    f = json.load(open(os.path.join(data_dir, "findings", "verified_findings.json")))["findings"]
    notes = 565                                            # notes audited in the census (dataset README)
    c = Counter(CENSUS_MAP[x["frame_tier2"]] for x in f
                if x.get("frame_tier2") in CENSUS_MAP and x.get("severity_rubric") == "critical")
    covered = set(CENSUS_MAP.values())                    # H7 (safety-netting) has no census category
    return {h: (c.get(h, 0) / notes if h in covered else None) for h in HAZARDS}, notes


def live_log(findings_per_note, n_notes, prior=None):
    """findings_per_note: list of finding lists (one per audited note). Returns hazard rows with live risk."""
    crit = Counter()
    examples = {}
    for fs in findings_per_note:
        for h in {f["hazard"] for f in fs if f["severity"] == "critical"}:
            crit[h] += 1
        for f in fs:
            if f["severity"] == "critical": examples.setdefault(f["hazard"], f)
    rows = []
    for hid, h in HAZARDS.items():
        rate = crit[hid] / n_notes if n_notes else 0
        lk = band(rate)
        rows.append({"id": hid, **h, "existing": EXISTING, "proposed": PROPOSED, "notes_with_critical": crit[hid],
                     "rate": rate, "likelihood": lk, "risk": risk(lk, h["consequence"]),
                     "prior_rate": (prior or {}).get(hid), "example": examples.get(hid)})
    return rows
