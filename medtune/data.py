"""Data layer.

Everything is converted to two simple formats:

* training records  -> {"messages": [...], "source": str}   (instruction / Q&A data)
                       {"text": str, "source": str}         (raw domain documents)
* evaluation items  -> {"question": str, "options": {"A": ..}, "answer": "A", "source": str}

Public datasets are pulled from the Hugging Face Hub. For offline / air-gapped
machines, put a JSONL file named <dataset_key>.jsonl (same columns as the Hub
version) in the folder given by the MEDTUNE_LOCAL_DATA environment variable.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful medical assistant. Answer accurately and concisely, "
    "say when you are unsure, and remind users to consult a clinician for personal medical decisions."
)

LETTERS = "ABCDEFGHIJ"


# --------------------------------------------------------------------------- helpers
def _msgs(user: str, assistant: str, system: str | None) -> list[dict]:
    m = []
    if system:
        m.append({"role": "system", "content": system})
    m.append({"role": "user", "content": user.strip()})
    m.append({"role": "assistant", "content": assistant.strip()})
    return m


def format_mcq(question: str, options: dict[str, str]) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    return f"{question.strip()}\n\n{opts}\n\nAnswer with the letter of the correct option."


def _clean(s) -> str:
    return "" if s is None else str(s).strip()


# --------------------------------------------------------------------------- public datasets
@dataclass
class PublicDataset:
    key: str
    name: str
    hub_id: str
    description: str
    license: str
    config: str | None = None
    train_split: str = "train"
    eval_split: str | None = None          # split used for the MCQ benchmark, if any
    eval_config: str | None = None
    to_train: Callable[[dict, str | None], dict | None] = field(default=None, repr=False)
    to_eval: Callable[[dict], dict | None] | None = field(default=None, repr=False)


# ---- converters -----------------------------------------------------------
def _medmcqa_options(r):
    return {"A": _clean(r.get("opa")), "B": _clean(r.get("opb")),
            "C": _clean(r.get("opc")), "D": _clean(r.get("opd"))}


def medmcqa_train(r, system):
    opts = _medmcqa_options(r)
    cop = r.get("cop")
    if cop is None or not all(opts.values()):
        return None
    letter = LETTERS[int(cop)]
    answer = f"{letter}. {opts[letter]}"
    exp = _clean(r.get("exp"))
    if exp:
        answer += f"\n\nExplanation: {exp}"
    return {"messages": _msgs(format_mcq(r["question"], opts), answer, system)}


def medmcqa_eval(r):
    opts = _medmcqa_options(r)
    cop = r.get("cop")
    if cop is None or cop < 0 or not all(opts.values()):
        return None
    return {"question": _clean(r["question"]), "options": opts, "answer": LETTERS[int(cop)]}


def _medqa_options(r) -> dict[str, str]:
    o = r.get("options")
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in sorted(o.items())}
    if isinstance(o, list):  # some mirrors store [{"key": "A", "value": ...}]
        return {_clean(x.get("key")): _clean(x.get("value")) for x in o}
    return {}


def medqa_eval(r):
    opts = _medqa_options(r)
    ans = _clean(r.get("answer_idx"))
    if not opts or ans not in opts:
        return None
    return {"question": _clean(r["question"]), "options": opts, "answer": ans}


def medqa_train(r, system):
    item = medqa_eval(r)
    if not item:
        return None
    a = item["answer"]
    return {"messages": _msgs(format_mcq(item["question"], item["options"]),
                              f"{a}. {item['options'][a]}", system)}


def _pubmedqa_context(r) -> str:
    c = r.get("context") or {}
    parts = c.get("contexts") if isinstance(c, dict) else c
    return " ".join(parts or [])


def pubmedqa_train(r, system):
    decision = _clean(r.get("final_decision"))
    long_answer = _clean(r.get("long_answer"))
    if not decision or not long_answer:
        return None
    user = f"Context: {_pubmedqa_context(r)}\n\nQuestion: {_clean(r['question'])}"
    return {"messages": _msgs(user, f"{decision.capitalize()}. {long_answer}", system)}


def pubmedqa_eval(r):
    decision = _clean(r.get("final_decision")).lower()
    mapping = {"yes": "A", "no": "B", "maybe": "C"}
    if decision not in mapping:
        return None
    q = f"Context: {_pubmedqa_context(r)}\n\nQuestion: {_clean(r['question'])}"
    return {"question": q, "options": {"A": "Yes", "B": "No", "C": "Maybe"}, "answer": mapping[decision]}


def instruction_train(q_keys, a_keys, ctx_keys=()):
    def conv(r, system):
        q = next((_clean(r[k]) for k in q_keys if _clean(r.get(k))), "")
        a = next((_clean(r[k]) for k in a_keys if _clean(r.get(k))), "")
        ctx = next((_clean(r[k]) for k in ctx_keys if _clean(r.get(k))), "")
        if not q or not a:
            return None
        user = f"{q}\n\n{ctx}" if ctx and ctx != q else q
        return {"messages": _msgs(user, a, system)}
    return conv


PUBLIC_DATASETS: dict[str, PublicDataset] = {d.key: d for d in [
    PublicDataset(
        key="medmcqa", name="MedMCQA", hub_id="openlifescienceai/medmcqa",
        description="~183k Indian medical entrance exam (AIIMS/NEET-PG) MCQs with expert explanations, 21 subjects.",
        license="Apache-2.0", eval_split="validation",
        to_train=medmcqa_train, to_eval=medmcqa_eval),
    PublicDataset(
        key="medqa", name="MedQA (USMLE, 4 options)", hub_id="GBaker/MedQA-USMLE-4-options",
        description="~10k US medical licensing exam questions. Standard benchmark for clinical knowledge.",
        license="CC-BY-4.0", eval_split="test",
        to_train=medqa_train, to_eval=medqa_eval),
    PublicDataset(
        key="pubmedqa", name="PubMedQA (artificial, train)", hub_id="qiaojin/PubMedQA",
        description="Biomedical research Q&A over PubMed abstracts (yes/no/maybe + reasoning). 211k auto-labelled for training; 1k expert-labelled set used for evaluation.",
        license="MIT", config="pqa_artificial", eval_split="train", eval_config="pqa_labeled",
        to_train=pubmedqa_train, to_eval=pubmedqa_eval),
    PublicDataset(
        key="chatdoctor", name="ChatDoctor HealthCareMagic", hub_id="lavita/ChatDoctor-HealthCareMagic-100k",
        description="~112k real patient questions with doctor replies from an online consultation site. Good for patient-facing tone; quality varies.",
        license="Check dataset card before commercial use",
        to_train=instruction_train(["input", "instruction"], ["output"])),
    PublicDataset(
        key="medquad", name="MedQuAD (NIH)", hub_id="keivalya/MedQuad-MedicalQnADataset",
        description="~16k consumer health Q&A pairs from trusted NIH sources (MedlinePlus, NCI, GARD...).",
        license="Check dataset card (source: NIH websites)",
        to_train=instruction_train(["Question", "question"], ["Answer", "answer"])),
    PublicDataset(
        key="flashcards", name="Medical Meadow Flashcards", hub_id="medalpaca/medical_meadow_medical_flashcards",
        description="~34k Anki-style medical student flashcards turned into Q&A. Short factual answers.",
        license="Check dataset card",
        to_train=instruction_train(["input"], ["output"])),
]}


def _iter_hub(hub_id: str, config: str | None, split: str, n: int, seed: int, key: str) -> Iterator[dict]:
    """Up to n randomly sampled rows. Uses a local JSONL override when available.

    The split is downloaded once into the Hugging Face cache (~/.cache/huggingface), so
    rebuilding a dataset later is fast and works offline.
    """
    from datasets import load_dataset

    local_dir = os.environ.get("MEDTUNE_LOCAL_DATA")
    suffix = f"_{config}" if config else ""
    if local_dir:
        for cand in (Path(local_dir) / f"{key}{suffix}_{split}.jsonl",
                     Path(local_dir) / f"{key}{suffix}.jsonl", Path(local_dir) / f"{key}.jsonl"):
            if cand.exists():
                rows = [json.loads(l) for l in cand.read_text(encoding="utf-8").split("\n") if l.strip()]
                random.Random(seed).shuffle(rows)
                yield from rows[:n]
                return
    ds = load_dataset(hub_id, config, split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    yield from ds.select(idx[:n])


def load_public_train(key: str, n: int, system: str | None, seed: int = 42) -> list[dict]:
    d = PUBLIC_DATASETS[key]
    out = []
    # over-fetch a little because some rows are dropped as invalid
    for r in _iter_hub(d.hub_id, d.config, d.train_split, int(n * 1.1) + 10, seed, key):
        rec = d.to_train(r, system)
        if rec:
            rec["source"] = key
            out.append(rec)
        if len(out) >= n:
            break
    return out


def load_public_eval(key: str, n: int, seed: int = 0) -> list[dict]:
    d = PUBLIC_DATASETS[key]
    if not d.to_eval or not d.eval_split:
        return []
    out = []
    for r in _iter_hub(d.hub_id, d.eval_config or d.config, d.eval_split, n * 2, seed, key):
        item = d.to_eval(r)
        if item:
            item["source"] = key
            out.append(item)
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- user files
Q_COLS = ["instruction", "question", "prompt", "input", "query", "q"]
A_COLS = ["response", "answer", "output", "completion", "target", "a"]
CTX_COLS = ["context", "input_context", "document", "passage"]


def _read_table(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if suffix == ".jsonl":
        return [json.loads(l) for l in text.split("\n") if l.strip()]
    if suffix == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [])
    if suffix in (".csv", ".tsv"):
        dialect = "excel-tab" if suffix == ".tsv" else "excel"
        return list(csv.DictReader(io.StringIO(text), dialect=dialect))
    raise ValueError(f"Unsupported table format: {path.name}")


def _norm_keys(r: dict) -> dict:
    return {str(k).strip().lower(): v for k, v in r.items()}


def _is_mcq_row(r: dict) -> bool:
    return "answer" in r and all(k in r for k in ("a", "b")) and "question" in r


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, max_chars: int = 2000, overlap: int = 200) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > max_chars:  # very long paragraph: hard split
            chunks.append(p[:max_chars])
            p = p[max_chars - overlap:]
        if len(cur) + len(p) + 2 > max_chars and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p if overlap else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) > 100]


def load_user_file(path: str | Path, system: str | None) -> tuple[list[dict], list[dict], str]:
    """Returns (train_records, eval_items, human-readable note)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".pdf"):
        chunks = chunk_text(read_document(path))
        recs = [{"text": c, "source": f"doc:{path.name}"} for c in chunks]
        return recs, [], f"{path.name}: {len(recs)} text chunks (domain knowledge)"

    rows = [_norm_keys(r) for r in _read_table(path)]
    train, evals, skipped = [], [], 0
    for r in rows:
        n_before = len(train) + len(evals)
        if _is_mcq_row(r):
            opts = {L: _clean(r[L.lower()]) for L in LETTERS if _clean(r.get(L.lower()))}
            ans = _clean(r["answer"]).upper()[:1]
            if ans in opts:
                evals.append({"question": _clean(r["question"]), "options": opts, "answer": ans,
                              "source": f"file:{path.name}"})
        elif "messages" in r and isinstance(r["messages"], list):
            msgs = [{"role": str(m.get("role", "")).lower(), "content": _clean(m.get("content"))}
                    for m in r["messages"] if isinstance(m, dict)]
            msgs = [m for m in msgs if m["role"] in ("system", "user", "assistant") and m["content"]]
            if system and msgs and msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": system}] + msgs
            # one training example per assistant reply, so every reply in the conversation is learned
            for i, m in enumerate(msgs):
                if m["role"] == "assistant" and any(x["role"] == "user" for x in msgs[:i]):
                    train.append({"messages": msgs[:i + 1], "source": f"file:{path.name}"})
        elif "text" in r and not any(k in r for k in Q_COLS):
            if _clean(r["text"]):
                train.append({"text": _clean(r["text"]), "source": f"file:{path.name}"})
        else:
            q_key = next((k for k in Q_COLS if _clean(r.get(k))), None)
            a = next((_clean(r[k]) for k in A_COLS if _clean(r.get(k))), "")
            # Alpaca style: instruction + input + output -> the input is the material to work on
            ctx_key = next((k for k in CTX_COLS + ["input"] if k != q_key and _clean(r.get(k))), None)
            if q_key and a:
                q, ctx = _clean(r[q_key]), _clean(r[ctx_key]) if ctx_key else ""
                if ctx:
                    user = f"{q}\n\n{ctx}" if ctx_key == "input" else f"{q}\n\nContext: {ctx}"
                else:
                    user = q
                train.append({"messages": _msgs(user, a, system), "source": f"file:{path.name}"})
        skipped += len(train) + len(evals) == n_before
    note = f"{path.name}: {len(train)} training examples, {len(evals)} evaluation MCQs"
    if skipped:
        note += f", {skipped} rows skipped (empty or unrecognised columns)"
    if not train and not evals:
        note += " (no usable rows: expected columns like question/answer, instruction/response, text, or question/A/B/C/D/answer)"
    return train, evals, note


def inspect_user_file(path: str | Path, system: str | None = None) -> dict:
    """What the app will make of a file, plus quality warnings. Used by the 'Check my file' button."""
    train, evals, note = load_user_file(path, system)
    warnings = []
    qa = [r for r in train if "messages" in r]
    docs = [r for r in train if "text" in r]
    if qa:
        answers = [r["messages"][-1]["content"] for r in qa]
        if len(qa) < 50:
            warnings.append(f"Only {len(qa)} examples. Aim for 300+ for a noticeable effect; raise 'Weight of your data' meanwhile.")
        short = sum(len(a) < 20 for a in answers)
        if short > len(answers) * 0.3:
            warnings.append(f"{short} answers are very short (< 20 characters). The model copies the length and style "
                            "of your answers, so write them the way you want it to reply.")
        dups = len(answers) - len({_fingerprint(r) for r in qa})
        if dups:
            warnings.append(f"{dups} duplicate examples will be removed.")
        long_ = sum(_char_len(r) > 6000 for r in qa)
        if long_:
            warnings.append(f"{long_} examples are longer than 6,000 characters and will be dropped; split them up.")
        phi = sum(scrub_phi(m["content"]) != m["content"] for r in qa for m in r["messages"])
        if phi:
            warnings.append(f"{phi} messages contain phone numbers, IDs, emails or dates that will be masked "
                            "(names are NOT detected; remove them yourself).")
    if docs and not qa:
        warnings.append("Raw documents teach vocabulary and style, but Q&A or task examples teach far more. "
                        "Consider writing Q&A pairs from these documents.")
    if evals and len(evals) < 30:
        warnings.append(f"Your test set has {len(evals)} questions; 50-100+ gives a more reliable score.")
    preview = []
    for r in train[:20]:
        if "text" in r:
            preview.append({"kind": "document chunk", "model sees (input)": r["text"], "model learns to write": "(whole text)",
                            "length": f"{len(r['text']):,} chars, ~{len(r['text']) // 4:,} tokens"})
        else:
            conv = [m for m in r["messages"][:-1] if m["role"] != "system"]
            shown = "\n".join(f"[{m['role']}] {m['content']}" for m in conv)
            ans = r["messages"][-1]["content"]
            preview.append({"kind": "conversation" if len(conv) > 1 else "instruction",
                            "model sees (input)": shown, "model learns to write": ans,
                            "length": f"answer {len(ans):,} chars, ~{int(_char_len(r) / 3.6) + 30:,} tokens in total"})
    for e in evals[:10]:
        preview.append({"kind": "test MCQ (never trained on)",
                        "model sees (input)": format_mcq(e["question"], e["options"]),
                        "model learns to write": f"(scored: correct answer {e['answer']})"})
    return {"note": note, "warnings": warnings, "preview": preview,
            "counts": {"training": len(train), "test": len(evals)}}


# --------------------------------------------------------------------------- cleaning
_PHI_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "[PHONE]"),          # Indian mobile
    (re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),  # US phone
    (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "[ID]"),                               # Aadhaar-like
    (re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[ID]"),                                    # SSN-like
    (re.compile(r"\b(?:MRN|UHID|IP\s?No|Patient\s?ID)[:#\s]*[A-Z0-9-]{4,}\b", re.I), "[MRN]"),
    (re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"), "[DATE]"),
]


def scrub_phi(text: str) -> str:
    """Basic pattern-based masking. NOT a substitute for proper de-identification."""
    for pat, repl in _PHI_PATTERNS:
        text = pat.sub(repl, text)
    return text


def _scrub_record(rec: dict) -> dict:
    if "text" in rec:
        rec["text"] = scrub_phi(rec["text"])
    else:
        rec["messages"] = [{**m, "content": scrub_phi(m["content"])} for m in rec["messages"]]
    return rec


def _fingerprint(rec: dict) -> str:
    body = rec.get("text") or json.dumps(rec["messages"][-2:], sort_keys=True)
    return hashlib.md5(re.sub(r"\s+", " ", body.lower()).encode()).hexdigest()


def _char_len(rec: dict) -> int:
    return len(rec["text"]) if "text" in rec else sum(len(m["content"]) for m in rec["messages"])


# --------------------------------------------------------------------------- build
@dataclass
class BuildConfig:
    public: dict[str, int] = field(default_factory=dict)      # key -> number of examples
    user_files: list[str] = field(default_factory=list)
    eval_sources: list[str] = field(default_factory=list)     # public keys used as benchmark
    eval_per_source: int = 200
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
    user_weight: int = 1                                      # repeat your own data N times
    scrub: bool = True
    val_fraction: float = 0.05
    max_chars: int = 6000
    seed: int = 42


# characters str.splitlines() treats as line breaks; escaped so each record stays on one line
_LINE_SEPS = re.compile("[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def build_dataset(cfg: BuildConfig, out_dir: str | Path, log: Callable[[str], None] = print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    evals: list[dict] = []

    for key, n in cfg.public.items():
        if n <= 0:
            continue
        log(f"Downloading {PUBLIC_DATASETS[key].name} ({n} examples)...")
        recs = load_public_train(key, n, cfg.system_prompt, cfg.seed)
        log(f"  got {len(recs)}")
        records += recs

    file_info = []
    for f in cfg.user_files:
        tr, ev, note = load_user_file(f, cfg.system_prompt)
        log(note)
        records += tr * max(1, cfg.user_weight)
        evals += ev
        file_info.append({"name": Path(f).name, "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest(),
                          "training_examples": len(tr), "test_questions": len(ev)})

    for key in cfg.eval_sources:
        log(f"Loading benchmark questions from {PUBLIC_DATASETS[key].name}...")
        items = load_public_eval(key, cfg.eval_per_source)
        log(f"  got {len(items)}")
        evals += items

    # avoid training on the benchmark questions themselves
    def qkey(s: str) -> str:  # first paragraph, normalised
        return re.sub(r"\s+", " ", s.strip().split("\n\n")[0].lower())[:200]

    eval_qs = {qkey(e["question"]) for e in evals}
    before = len(records)
    records = [r for r in records if "messages" not in r or not any(
        qkey(m["content"]) in eval_qs for m in r["messages"] if m["role"] == "user")]
    removed_overlap = before - len(records)
    if removed_overlap:
        log(f"Removed {removed_overlap} training examples that overlap the evaluation set")

    if cfg.scrub:
        records = [_scrub_record(r) for r in records]

    # dedupe (keep repeats that came from user_weight) + length filter
    seen, deduped = {}, []
    for r in records:
        fp = _fingerprint(r)
        seen[fp] = seen.get(fp, 0) + 1
        allowed = cfg.user_weight if r["source"].startswith(("file:", "doc:")) else 1
        if seen[fp] <= allowed and _char_len(r) <= cfg.max_chars:
            deduped.append(r)
    log(f"{len(records)} examples -> {len(deduped)} after dedupe/length filter")

    rng = random.Random(cfg.seed)
    rng.shuffle(deduped)
    n_val = max(1, int(len(deduped) * cfg.val_fraction)) if len(deduped) > 20 else 0
    val, train = deduped[:n_val], deduped[n_val:]

    def dump(name, rows):
        with open(out / name, "w", encoding="utf-8") as fh:
            for r in rows:
                line = json.dumps(r, ensure_ascii=False)
                fh.write(_LINE_SEPS.sub(lambda m: f"\\u{ord(m.group()):04x}", line) + "\n")

    dump("train.jsonl", train)
    dump("val.jsonl", val)
    dump("eval_mcq.jsonl", evals)

    by_source: dict[str, int] = {}
    for r in train:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    # approximate token lengths (≈3.6 characters per token for English medical text, plus chat-format overhead)
    lens = sorted(int(_char_len(r) / 3.6) + 30 for r in train) or [0]
    pct = lambda q: lens[min(len(lens) - 1, int(len(lens) * q))]
    lengths = {"median": pct(0.5), "p95": pct(0.95), "max": lens[-1],
               "over": {str(n): sum(1 for x in lens if x > n) for n in (512, 1024, 2048, 4096)}}
    eval_by_source: dict[str, int] = {}
    for e in evals:
        eval_by_source[e["source"]] = eval_by_source.get(e["source"], 0) + 1
    stats = {"train": len(train), "val": len(val), "eval_mcq": len(evals), "by_source": by_source,
             "eval_by_source": eval_by_source, "config": {**cfg.__dict__}, "lengths": lengths,
             "provenance": {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": file_info,
                            "removed_overlap": removed_overlap, "removed_duplicates_or_long": len(records) - len(deduped),
                            "public": {k: {"hub_id": PUBLIC_DATASETS[k].hub_id, "license": PUBLIC_DATASETS[k].license}
                                       for k, n in cfg.public.items() if n > 0}}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    log(f"Saved {len(train)} train / {len(val)} val / {len(evals)} eval questions to {out}")
    return stats


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]
