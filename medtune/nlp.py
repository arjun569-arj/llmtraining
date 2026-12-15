"""Clinical NLP: entity recognition (NER), assertion status, and the analyzer used at inference.

Data formats accepted for NER training
  * Label Studio JSON export  (data.text + annotations[].result[].value{start,end,labels})
  * JSONL with character spans  {"text": "...", "entities": [{"start": 0, "end": 9, "label": "DRUG"}]}
  * JSONL with tokens           {"tokens": [...], "tags": ["B-DRUG", "O", ...]}
  * CoNLL / BIO text            one "token<space or tab>tag" per line, blank line between sentences

Assertion training data (CSV/JSONL)
  * sentence, entity, label     (entity must appear in the sentence)
  * text, label                 (entity already wrapped as [E] ... [/E])
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
import re
from pathlib import Path

# --------------------------------------------------------------------------- public NER datasets
PUBLIC_NER = {
    "ncbi_disease": dict(name="NCBI Disease", hub_id="ncbi/ncbi_disease", tag_field="ner_tags", names=None,
                         description="~6.9k PubMed sentences annotated with disease mentions (Disease).",
                         license="Public domain (US Gov work); cite authors"),
    "bc5cdr": dict(name="BC5CDR", hub_id="tner/bc5cdr", tag_field="tags",
                   names=["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"],
                   description="~1,500 PubMed abstracts annotated with chemicals/drugs and diseases.",
                   license="See dataset card"),
}

ENCODERS = {
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext": "BiomedBERT · PubMed-trained, strong default",
    "emilyalsentzer/Bio_ClinicalBERT": "ClinicalBERT · trained on MIMIC clinical notes",
    "michiyasunaga/BioLinkBERT-base": "BioLinkBERT · PubMed with citation links",
    "dmis-lab/biobert-base-cased-v1.2": "BioBERT · cased, PubMed",
    "google-bert/bert-base-multilingual-cased": "mBERT · Hindi/English mixed notes",
}

PHI_LABELS = {"NAME", "PATIENT", "DOCTOR", "PERSON", "ID", "MRN", "PHONE", "EMAIL", "ADDRESS",
              "LOCATION", "HOSPITAL", "DATE", "CONTACT", "AADHAAR", "UHID"}


def _load_split(hub_id: str, split: str, key: str):
    """Load a Hub split; fall back to the Hub's auto-converted parquet branch for script-based repos."""
    from datasets import load_dataset
    local = os.environ.get("MEDTUNE_LOCAL_DATA")
    if local and (Path(local) / f"{key}_{split}.jsonl").exists():
        return load_dataset("json", data_files=str(Path(local) / f"{key}_{split}.jsonl"), split="train")
    try:
        return load_dataset(hub_id, split=split)
    except Exception:
        return load_dataset(hub_id, split=split, revision="refs/convert/parquet")


def load_public_ner(key: str, split: str, n: int | None = None, seed: int = 42) -> list[dict]:
    d = PUBLIC_NER[key]
    ds = _load_split(d["hub_id"], split, key)
    names = d["names"]
    if names is None:
        feat = ds.features[d["tag_field"]]
        names = getattr(getattr(feat, "feature", None), "names", None) or ["O", "B-Disease", "I-Disease"]
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    if n:
        idx = idx[:n]
    out = []
    for r in ds.select(idx):
        tags = [names[t] if isinstance(t, int) else str(t) for t in r[d["tag_field"]]]
        if r["tokens"]:
            out.append({"tokens": list(r["tokens"]), "tags": tags, "source": key})
    return out


# --------------------------------------------------------------------------- tokenisation helpers
_TOKEN_RE = re.compile(r"\w+(?:[-'./]\w+)*|[^\w\s]")
_SEG_RE = re.compile(r"[^\n.!?;]+(?:[.!?;]+|$)|\n")


def tokenize_with_offsets(text: str, base: int = 0) -> list[tuple[str, int, int]]:
    return [(m.group(), base + m.start(), base + m.end()) for m in _TOKEN_RE.finditer(text)]


def segments(text: str) -> list[tuple[int, int]]:
    """Sentence/line spans (start, end) — notes are often bullet lists, so newlines split too."""
    spans = []
    for m in re.finditer(r"[^\n]+", text):
        line_start = m.start()
        line = m.group()
        last = 0
        for s in re.finditer(r"(?<=[.!?;])\s+(?=[A-Z0-9(])", line):
            spans.append((line_start + last, line_start + s.start()))
            last = s.end()
        spans.append((line_start + last, line_start + len(line)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def spans_to_bio(text: str, spans: list[dict]) -> list[dict]:
    """Character-span annotations -> one BIO example per sentence/line."""
    out = []
    for a, b in segments(text):
        toks = tokenize_with_offsets(text[a:b], a)
        if not toks:
            continue
        tags = ["O"] * len(toks)
        for sp in spans:
            inside = [i for i, (_, s, e) in enumerate(toks) if s < sp["end"] and e > sp["start"]]
            if inside:
                tags[inside[0]] = f"B-{sp['label']}"
                for i in inside[1:]:
                    tags[i] = f"I-{sp['label']}"
        out.append({"tokens": [t for t, _, _ in toks], "tags": tags})
    return out


def _labelstudio_tasks(data) -> list[dict]:
    out = []
    for task in data:
        text = (task.get("data") or {}).get("text")
        anns = task.get("annotations") or task.get("completions") or []
        if not text or not anns:
            continue
        res = anns[0].get("result", [])
        spans = [{"start": r["value"]["start"], "end": r["value"]["end"], "label": r["value"]["labels"][0]}
                 for r in res if r.get("value", {}).get("labels")]
        out.extend(spans_to_bio(text, spans))
    return out


def parse_ner_file(path: str | Path) -> list[dict]:
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    name = path.name
    ex: list[dict] = []
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("data", [data])
        if data and "annotations" in data[0] or (data and "completions" in data[0]):
            ex = _labelstudio_tasks(data)
        else:
            raw = "\n".join(json.dumps(d) for d in data)
            path = path.with_suffix(".jsonl")
    if path.suffix.lower() == ".jsonl" and not ex:
        for line in raw.split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            if "tokens" in r and ("tags" in r or "ner_tags" in r):
                ex.append({"tokens": r["tokens"], "tags": r.get("tags") or r["ner_tags"]})
            elif "text" in r and ("entities" in r or "spans" in r):
                spans = [{"start": s["start"], "end": s["end"], "label": s.get("label") or s.get("labels")[0]}
                         for s in (r["entities"] if "entities" in r else r.get("spans")) or []]   # [] = nothing to find
                ex.extend(spans_to_bio(r["text"], spans))
            elif "data" in r and "annotations" in r:
                ex.extend(_labelstudio_tasks([r]))
    elif path.suffix.lower() in (".conll", ".txt", ".bio", ".tsv"):
        toks, tags = [], []
        for line in raw.split("\n") + [""]:
            line = line.strip()
            if not line or line.startswith("-DOCSTART-"):
                if toks:
                    ex.append({"tokens": toks, "tags": tags})
                toks, tags = [], []
                continue
            parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1] if len(parts) > 1 else "O")
    for e in ex:
        e["source"] = f"file:{name}"
    return ex


# --------------------------------------------------------------------------- metrics
def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    spans, start, label = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != label):
            if start is not None:
                spans.add((start, i, label))
                start, label = None, None
            if t.startswith(("B-", "I-")):        # an I- without B- starts a new entity
                start, label = i, t[2:]
    return spans


def entity_f1(gold: list[list[str]], pred: list[list[str]]) -> dict:
    stats: dict[str, list[int]] = {}
    for g, p in zip(gold, pred):
        gs, ps = bio_to_spans(g), bio_to_spans(p)
        for lab in {s[2] for s in gs | ps}:
            tp = len({s for s in gs if s[2] == lab} & {s for s in ps if s[2] == lab})
            st = stats.setdefault(lab, [0, 0, 0])
            st[0] += tp
            st[1] += sum(1 for s in ps if s[2] == lab) - tp
            st[2] += sum(1 for s in gs if s[2] == lab) - tp
    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "support": tp + fn}
    out = {lab: prf(*v) for lab, v in sorted(stats.items())}
    tot = [sum(v[i] for v in stats.values()) for i in range(3)]
    out["ALL (micro)"] = prf(*tot)
    return out


# --------------------------------------------------------------------------- assertion status
NEG_PRE = r"\b(no|not|denies|denied|denying|without|negative for|free of|absence of|ruled out|rules out|r/o|no evidence of|no signs? of|resolved|nil)\b"
NEG_POST = r"\b(ruled out|was negative|is negative|absent|not seen|unlikely|excluded)\b"
POSSIBLE = r"\b(possible|possibly|probable|probably|suspected|suspicious for|likely|query|\?|may have|could be|cannot exclude|differential|vs\.?|versus)\b"
HYPOTHETICAL = r"\b(if|in case of|should .{0,20}develop|return if|watch for|monitor for|risk of|to prevent|prophylaxis)\b"
FAMILY = r"\b(mother|father|brother|sister|sibling|aunt|uncle|grandmother|grandfather|family history|fh)\b"
HISTORY = r"\b(history of|h/o|k/c/o|known case of|past history|previous|prior|in the past|s/p|status post|old)\b"
BREAKERS = r"\b(but|however|although|except|which|who)\b|[,;:]"


def assert_rules(sentence: str, start: int, end: int) -> str:
    """NegEx-style rules: look at a short window around the entity within its clause."""
    before = sentence[max(0, start - 60):start].lower()
    after = sentence[end:end + 40].lower()
    parts = re.split(BREAKERS, before)
    before = parts[-1] if parts else before
    after = re.split(BREAKERS, after)[0]
    if re.search(FAMILY, before) or re.search(FAMILY, after):
        return "family"
    if re.search(NEG_PRE, before) or re.search(NEG_POST, after):
        return "absent"
    if re.search(HYPOTHETICAL, before):
        return "hypothetical"
    if re.search(POSSIBLE, before) or re.search(POSSIBLE, after):
        return "possible"
    if re.search(HISTORY, before):
        return "historical"
    return "present"


def mark_entity(sentence: str, start: int, end: int) -> str:
    return f"{sentence[:start]}[E] {sentence[start:end]} [/E]{sentence[end:]}"


def parse_assertion_file(path: str | Path) -> list[dict]:
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(l) for l in raw.split("\n") if l.strip()]
    elif path.suffix.lower() == ".json":
        rows = json.loads(raw)
    else:
        rows = list(csv.DictReader(io.StringIO(raw)))
    out = []
    for r in rows:
        r = {str(k).strip().lower(): (v or "").strip() if isinstance(v, str) else v for k, v in r.items()}
        label = (r.get("label") or r.get("assertion") or "").lower()
        if not label:
            continue
        if r.get("text") and "[E]" in r["text"]:
            out.append({"text": r["text"], "label": label})
            continue
        sent, ent = r.get("sentence") or r.get("text"), r.get("entity") or r.get("concept")
        if sent and ent:
            i = sent.lower().find(ent.lower())
            if i >= 0:
                out.append({"text": mark_entity(sent, i, i + len(ent)), "label": label})
    return out


# --------------------------------------------------------------------------- inference
def resolve_model_path(choice: str, nlp_runs_dir: Path) -> str:
    """'run:<name>' -> local trained model folder; anything else is a Hub id or path."""
    if choice and choice.startswith("run:"):
        return str(nlp_runs_dir / choice[4:] / "model")
    return choice


class NLPAnalyzer:
    """Runs one or more NER models plus assertion (trained model or rules) over a clinical note."""

    def __init__(self, ner_paths: list[str], assertion_path: str | None = None):
        import torch
        from transformers import pipeline
        dev = 0 if torch.cuda.is_available() else -1
        self.ner = [pipeline("token-classification", model=p, aggregation_strategy="simple", device=dev)
                    for p in ner_paths]
        self.assertion = pipeline("text-classification", model=assertion_path, device=dev,
                                  truncation=True) if assertion_path else None

    def entities(self, text: str) -> list[dict]:
        segs = segments(text)
        found = []
        for ner in self.ner:
            pieces = [text[a:b] for a, b in segs]
            if not pieces:
                break
            results = ner(pieces, batch_size=16)
            for (a, _), res in zip(segs, results):
                for r in res:
                    s, e = a + int(r["start"]), a + int(r["end"])
                    # widen to whole words (subword aggregation can cut words)
                    while s > a and text[s - 1].isalnum():
                        s -= 1
                    while e < len(text) and text[e].isalnum():
                        e += 1
                    if text[max(0, s - 1):s] == "[" and text[e:e + 1] == "]":
                        continue          # a masking placeholder such as [PHONE], not a clinical entity
                    found.append({"text": text[s:e], "label": r["entity_group"], "start": s, "end": e,
                                  "score": round(float(r["score"]), 3)})
        # resolve overlaps between models: keep the higher-confidence entity
        found.sort(key=lambda x: (-x["score"], x["start"]))
        kept: list[dict] = []
        for f in found:
            if all(f["end"] <= k["start"] or f["start"] >= k["end"] for k in kept):
                kept.append(f)
        return sorted(kept, key=lambda x: x["start"])

    def analyze(self, text: str) -> list[dict]:
        ents = self.entities(text)
        segs = segments(text)
        to_classify = []
        for ent in ents:
            if ent["label"].upper() in PHI_LABELS:
                ent["assertion"] = "-"
                continue
            a, b = next(((a, b) for a, b in segs if a <= ent["start"] < b), (0, len(text)))
            sent = text[a:b]
            s, e = ent["start"] - a, min(ent["end"], b) - a
            if self.assertion:
                to_classify.append((ent, mark_entity(sent, s, e)))
            else:
                ent["assertion"] = assert_rules(sent, s, e)
                ent["assertion_by"] = "rules"
        if to_classify:
            preds = self.assertion([t for _, t in to_classify], batch_size=16)
            for (ent, _), p in zip(to_classify, preds):
                ent["assertion"] = p["label"]
                ent["assertion_by"] = "model"
        return ents
