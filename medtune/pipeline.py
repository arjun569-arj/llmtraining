"""NLP models + fine-tuned LLM working together.

    note ──► 1. mask identifiers (de-id NER model and/or regex)
         ──► 2. extract entities + assertion status (NER + assertion models)  ──► structured facts (JSON)
         ──► 3. LLM writes the output, grounded on the facts and the note
         ──► 4. verify: run the same NER over the LLM's output and check every entity
                against the facts (unsupported, contradicted, omitted)

The small NLP models are fast, cheap and measurable; the LLM writes fluent text.
Step 4 is the important one: the extractors act as a safety check on the generator.
"""
from __future__ import annotations

import json
import re

from .data import scrub_phi
from .nlp import PHI_LABELS, NLPAnalyzer

TASKS = {
    "Discharge summary": (
        "Write a concise discharge summary with sections: Diagnoses, Key findings, Medications at discharge "
        "(drug, dose, frequency), Follow-up. Use only information in the note and facts. Do not mention "
        "conditions marked absent except as negatives."),
    "Patient-friendly explanation": (
        "Explain this note to the patient in simple language (8th-grade level): what they have, what medicines "
        "to take and how, and warning signs to come back for. Use only information in the note."),
    "Structured JSON": (
        "Return only JSON with keys: diagnoses (list of {name, status}), medications (list of {name, dose, "
        "frequency}), investigations (list of {name, result}), follow_up (string). Use only the note and facts."),
    "Insurance pre-auth justification": (
        "Draft a medical necessity justification for insurance pre-authorisation: diagnosis, supporting "
        "findings, planned treatment and why it is needed now. Use only information in the note."),
    "Answer a question": "Answer the question below using only the note and facts. Say if the note does not say.",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def mask_identifiers(text: str, analyzer: NLPAnalyzer) -> str:
    """Regex masking for well-formed identifiers first, then PHI entities found by any de-id NER model."""
    out = scrub_phi(text)
    ents = [e for e in analyzer.entities(out) if e["label"].upper() in PHI_LABELS]
    for e in sorted(ents, key=lambda e: -e["start"]):
        out = out[:e["start"]] + f"[{e['label'].upper()}]" + out[e["end"]:]
    return out


def facts_block(ents: list[dict]) -> str:
    groups: dict[str, list[str]] = {}
    for e in ents:
        if e["label"].upper() in PHI_LABELS:
            continue
        tag = "" if e.get("assertion") in (None, "present") else f" ({e['assertion']})"
        groups.setdefault(e["label"], [])
        item = f"{e['text']}{tag}"
        if item not in groups[e["label"]]:
            groups[e["label"]].append(item)
    return "\n".join(f"- {k}: {', '.join(v)}" for k, v in groups.items()) or "- (no entities found)"


def verify(output: str, note_ents: list[dict], out_ents: list[dict], check_omissions: bool) -> list[dict]:
    note_clin = [e for e in note_ents if e["label"].upper() not in PHI_LABELS]
    note_norm = [(_norm(e["text"]), e) for e in note_clin]
    findings = []
    for o in out_ents:
        if o["label"].upper() in PHI_LABELS:
            continue
        on = _norm(o["text"])
        if not on:
            continue
        match = next((e for n, e in note_norm if n and (n == on or n in on or on in n)), None)
        if not match:
            findings.append({"issue": "unsupported", "entity": o["text"], "type": o["label"],
                             "detail": "Mentioned in the output but not found in the note"})
        elif match.get("assertion") == "absent" and o.get("assertion") == "present":
            findings.append({"issue": "contradiction", "entity": o["text"], "type": o["label"],
                             "detail": "Negated in the note but stated as present in the output"})
    if check_omissions:
        out_norm = _norm(output)
        seen = set()
        for n, e in note_norm:
            if e.get("assertion") == "present" and n and n not in out_norm and n not in seen:
                seen.add(n)
                findings.append({"issue": "omitted", "entity": e["text"], "type": e["label"],
                                 "detail": "Present in the note but missing from the output"})
    return findings


def run_pipeline(note: str, analyzer: NLPAnalyzer, chat=None, task: str = "Discharge summary",
                 question: str = "", mask: bool = True, max_new_tokens: int = 512) -> dict:
    clean = mask_identifiers(note, analyzer) if mask else note
    ents = analyzer.analyze(clean)
    result = {"masked_note": clean, "entities": ents,
              "facts": [{k: e[k] for k in ("text", "label", "assertion") if k in e}
                        for e in ents if e["label"].upper() not in PHI_LABELS]}
    if chat is None:
        return result

    instruction = TASKS[task] + (f"\n\nQuestion: {question}" if task == "Answer a question" and question else "")
    messages = [
        {"role": "system", "content": "You are a careful clinical documentation assistant. Never invent "
                                      "diagnoses, drugs, doses or results that are not in the source."},
        {"role": "user", "content": f"Clinical note:\n{clean}\n\nFacts extracted by the clinical NLP models "
                                    f"(entity type: items, with status when not present):\n{facts_block(ents)}"
                                    f"\n\nTask: {instruction}"},
    ]
    output = chat.generate(messages, use_adapter=True, max_new_tokens=max_new_tokens, temperature=0.1)
    out_ents = analyzer.analyze(output)
    result.update(output=output, output_entities=out_ents,
                  checks=verify(output, ents, out_ents, check_omissions=task in ("Discharge summary", "Structured JSON")))
    if task == "Structured JSON":
        m = re.search(r"\{.*\}", output, re.S)
        try:
            result["json_valid"] = bool(m and json.loads(m.group()))
        except Exception:
            result["json_valid"] = False
    return result
