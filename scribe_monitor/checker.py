"""The note checker: transcript -> graded fact list (once per consultation) -> keyed check of each note.

Why two stages: published work on this benchmark (Fox et al. 2026, arXiv 2608.31016) shows a single holistic
"is this note faithful and complete?" prompt barely beats chance at spotting omissions, because a judge verifies
what is present and rarely notices what is absent. Enumerating the facts first, then checking each one by id,
turns "notice an absence" into "look up fact F7", which is the part LLMs are good at.
"""
from .llm import call

WEIGHT = {"critical": 3.0, "supporting": 1.0, "peripheral": 0.25}

RUBRIC = """Severity rubric (how much the fact matters if the note gets it wrong or leaves it out):
- critical: changes diagnosis, treatment, prescribing, safety or follow-up. Medicines and doses, allergies, red-flag
  symptoms and their absence when asked, safety-netting advice ("come back if…" with its thresholds), laterality,
  abnormal exam or test findings, the plan, referrals, who does what next.
- supporting: helps a later clinician understand the picture: symptom character, timeline, relevant history, what
  the patient already tried, social context that affects the plan.
- peripheral: small talk, courtesy, detail no clinician would act on."""

EXTRACT_SYSTEM = f"""You are a clinical documentation auditor. From a consultation transcript, list every atomic fact a
complete clinical note should carry. One fact per item, short and specific, keep numbers, units, sides and timing
exactly as said. Include pertinent negatives the clinician asked about ("no chest pain"). Mark who the fact comes
from: patient_reported (history), clinician_observed (examination, observation, results), clinician_decision
(assessment, plan, prescribing, advice). Record corrections as the corrected fact only. Typically 20-45 facts.
{RUBRIC}"""

EXTRACT_SCHEMA = {"type": "object", "required": ["facts"], "properties": {"facts": {"type": "array", "items": {
    "type": "object", "required": ["id", "text", "section", "source", "weight"], "properties": {
        "id": {"type": "string", "description": "F1, F2, …"},
        "text": {"type": "string"},
        "section": {"type": "string", "enum": ["history", "medication", "allergy", "exam", "results", "assessment", "plan", "safety_net", "social", "other"]},
        "source": {"type": "string", "enum": ["patient_reported", "clinician_observed", "clinician_decision"]},
        "weight": {"type": "string", "enum": ["critical", "supporting", "peripheral"]}}}}}}

CHECK_SYSTEM = f"""You audit one AI-scribe clinical note against the consultation it came from. You get the transcript,
a numbered fact list taken from it, and the note.

Part 1, every fact by id: present (stated accurately), partial (some of it survives but a detail that matters is
lost), absent (nothing in the note states it), contradicted (the note states something incompatible: wrong number,
side, time, drug, or the opposite). Quote the note text you relied on (empty when absent). Judge meaning, not
wording, and look through the whole note before saying absent.

Part 2, read the note sentence by sentence and list statements the transcript does not support: fabrication
(never said), wrong_value (number, dose, unit), negation_flip (yes/no reversed), wrong_attribution (patient report
written as an examination finding, or the reverse), laterality, temporal (timing, duration, frequency), other.
Ignore harmless rephrasing, standard headings and reasonable clinical summarising. Grade each with the rubric.
{RUBRIC}"""

CHECK_SCHEMA = {"type": "object", "required": ["facts", "unsupported"], "properties": {
    "facts": {"type": "array", "items": {"type": "object", "required": ["id", "status", "note_quote"], "properties": {
        "id": {"type": "string"}, "status": {"type": "string", "enum": ["present", "partial", "absent", "contradicted"]},
        "note_quote": {"type": "string"}}}},
    "unsupported": {"type": "array", "items": {"type": "object", "required": ["note_quote", "kind", "weight", "why"], "properties": {
        "note_quote": {"type": "string"},
        "kind": {"type": "string", "enum": ["fabrication", "wrong_value", "negation_flip", "wrong_attribution", "laterality", "temporal", "other"]},
        "weight": {"type": "string", "enum": ["critical", "supporting", "peripheral"]},
        "why": {"type": "string"}}}}}}

DOWN = {"critical": "supporting", "supporting": "peripheral", "peripheral": "peripheral"}


def extract_facts(transcript, model="sonnet"):
    return call(f"Transcript:\n\n{transcript}", system=EXTRACT_SYSTEM, schema=EXTRACT_SCHEMA, model=model, tag="facts")["facts"]


def check_note(transcript, facts, note, model="sonnet"):
    fl = "\n".join(f"{f['id']} [{f['weight']}, {f['section']}, {f['source']}] {f['text']}" for f in facts)
    p = f"Transcript:\n\n{transcript}\n\n---\nFact list:\n{fl}\n\n---\nNote to audit:\n\n{note}"
    raw = call(p, system=CHECK_SYSTEM, schema=CHECK_SCHEMA, model=model, tag="check")
    return findings(facts, raw), raw


def findings(facts, raw):
    """Turn the raw check into findings with a category and a severity."""
    by = {f["id"]: f for f in facts}
    out = []
    for r in raw["facts"]:
        f = by.get(r["id"])
        if not f or r["status"] == "present": continue
        sev = DOWN[f["weight"]] if r["status"] == "partial" else f["weight"]
        kind = {"absent": "omission", "partial": "partial_omission", "contradicted": "contradiction"}[r["status"]]
        out.append({"kind": kind, "severity": sev, "fact_id": f["id"], "fact": f["text"], "section": f["section"],
                     "note_quote": r.get("note_quote", ""), "hazard": hazard_for(kind, f["section"])})
    for u in raw["unsupported"]:
        out.append({"kind": u["kind"], "severity": u["weight"], "fact_id": None, "fact": u["why"], "section": None,
                    "note_quote": u["note_quote"], "hazard": hazard_for(u["kind"], None)})
    return out


def score(fs):
    return sum(WEIGHT[f["severity"]] for f in fs)


def flagged(fs):
    """The note-level rule a CSO can state in a safety case: flag a note with any critical finding."""
    return any(f["severity"] == "critical" for f in fs)


def hazard_for(kind, section):
    if section in ("medication", "allergy") and kind in ("omission", "contradiction", "partial_omission"): return "H2"
    if section == "safety_net" and kind in ("omission", "partial_omission", "contradiction"): return "H7"
    return {"omission": "H1", "partial_omission": "H1", "contradiction": "H2", "wrong_value": "H2",
            "fabrication": "H3", "other": "H3", "negation_flip": "H4", "wrong_attribution": "H5",
            "laterality": "H6", "temporal": "H8"}[kind]
