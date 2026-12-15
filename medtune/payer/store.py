"""Documents and (document, configuration) pairs on disk; importing past work; building training datasets.

Layout under <workspace>/payer/:
  documents/<id>.json          an uploaded document: pages (after redaction), hash, who uploaded it
  pairs/<system>/<id>.json     a document with the configuration people entered for one target system
"""
from __future__ import annotations

import csv
import io
import json
import random
import re
import time
from pathlib import Path

from . import docs as D
from . import payer_home, redact, schema, synth

INSTRUCTIONS = ("You configure health plan benefits in {title}. Read the benefit document and return only a JSON "
                "object with exactly these keys, in this order. Use the in-network benefit unless a key says "
                "out-of-network. Apply any rider or amendment that changes the standard schedule. Use null when the "
                "document does not provide a value or the field does not apply.\n\nKeys:\n{fields}")


def build_messages(system: dict, doc_name: str, text: str) -> list[dict]:
    """The exact prompt used for training and for translation, so they always match."""
    return [{"role": "system", "content": INSTRUCTIONS.format(title=system.get("title", system["name"]),
                                                               fields=schema.field_lines(system))},
            {"role": "user", "content": f"Document: {doc_name}\n\n{text}"}]


def _plain(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def config_json(system: dict, config: dict) -> str:
    """The training target: compact JSON with every key, in the system's order."""
    return json.dumps({f["key"]: _plain(config.get(f["key"])) for f in system["fields"]}, ensure_ascii=False)


# --------------------------------------------------------------------------- documents
def docs_dir(home: Path) -> Path:
    d = payer_home(home) / "documents"
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_document(home: Path, path: str | Path, user: str = "", do_redact: bool = True) -> dict:
    p = Path(path)
    pages = D.read_pages(p)
    counts: dict[str, int] = {}
    examples: list[dict] = []
    if do_redact:
        new = []
        for t in pages:
            t2, c, ex = redact.redact(t)
            new.append(t2)
            examples += ex
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
        pages = new
    sha = D.sha256(p)
    rec = {"id": sha[:12], "name": p.name, "sha256": sha, "pages": pages, "text": D.joined(pages),
           "redacted": do_redact, "redactions": counts, "uploaded_by": user, "uploaded_at": time.time()}
    (docs_dir(home) / f"{rec['id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return {**rec, "redaction_examples": examples}


def list_documents(home: Path) -> list[dict]:
    out = []
    for p in sorted(docs_dir(home).glob("*.json"), key=lambda p: -p.stat().st_mtime):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def get_document(home: Path, doc_id: str) -> dict:
    return json.loads((docs_dir(home) / f"{doc_id}.json").read_text(encoding="utf-8"))


def delete_document(home: Path, doc_id: str):
    (docs_dir(home) / f"{doc_id}.json").unlink(missing_ok=True)


# --------------------------------------------------------------------------- pairs
def pairs_dir(home: Path, system: str) -> Path:
    d = payer_home(home) / "pairs" / system
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_pair(home: Path, system: dict, doc_id: str, name: str, text: str, config: dict, source: str,
             user: str = "", extra: dict | None = None) -> dict:
    cfg, problems = schema.coerce_config(system, config)
    rec = {"id": doc_id, "system": system["name"], "name": name, "text": text, "config": cfg, "source": source,
           "problems": problems, "added_by": user, "added_at": time.time(), **(extra or {})}
    (pairs_dir(home, system["name"]) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', doc_id)}.json").write_text(
        json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def list_pairs(home: Path, system: str) -> list[dict]:
    out = []
    for p in sorted(pairs_dir(home, system).glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def delete_pairs(home: Path, system: str, source_prefix: str = "") -> int:
    n = 0
    for p in pairs_dir(home, system).glob("*.json"):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("source", "").startswith(source_prefix):
                p.unlink()
                n += 1
        except Exception:
            continue
    return n


def pair_counts(home: Path) -> list[dict]:
    rows = []
    for s in schema.list_systems(home):
        ps = list_pairs(home, s["name"])
        by: dict[str, int] = {}
        for p in ps:
            src = p["source"].split(":")[0]
            by[src] = by.get(src, 0) + 1
        rows.append({"system": s["name"], "title": s.get("title", s["name"]), "pairs": len(ps), "by_source": by,
                     "with_problems": sum(1 for p in ps if p.get("problems"))})
    return rows


def add_samples(home: Path, n: int, seed: int = 7, user: str = "") -> int:
    """Made-up plans with configurations for each bundled sample system."""
    items = synth.generate(n, seed)
    for it in items:
        for sysname, cfg in it["configs"].items():
            add_pair(home, schema.BUNDLED[sysname], it["id"], it["name"], it["text"], cfg, "sample",
                     user, {"style": it["style"], "has_rider": it["has_rider"]})
    return len(items)


# --------------------------------------------------------------------------- importing past work
def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", Path(str(name)).stem.lower())


def parse_configs(path: str | Path) -> dict[str, dict]:
    """Configurations people already entered, keyed by document name. Accepted layouts:
      JSON  {"plan_a.pdf": {"FIELD": value, ...}, ...}  or  [{"document": "plan_a.pdf", "config": {...}}, ...]
      CSV   wide: a 'document' column plus one column per field (one row per document)
            long: columns document, field, value (one row per field)"""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    out: dict[str, dict] = {}
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if isinstance(v, dict)}
        for r in data:
            out[r.get("document") or r.get("name")] = r.get("config") or {k: v for k, v in r.items() if k != "document"}
        return out
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return out
    cols = {c.strip().lower(): c for c in rows[0].keys() if c}
    doc_col = cols.get("document") or cols.get("file") or cols.get("name")
    if not doc_col:
        raise ValueError("The configurations file needs a 'document' column with the document's file name.")
    if {"field", "value"} <= set(cols):
        for r in rows:
            out.setdefault(r[doc_col], {})[r[cols["field"]].strip()] = r[cols["value"]]
    else:
        for r in rows:
            out[r[doc_col]] = {k.strip(): v for k, v in r.items() if k and k != doc_col}
    return out


def import_history(home: Path, system: dict, doc_paths: list[str], config_path: str, user: str = "",
                   do_redact: bool = True) -> dict:
    configs = parse_configs(config_path)
    by_key = {_key(k): (k, v) for k, v in configs.items()}
    matched, invalid, no_config = [], [], []
    used = set()
    redactions: dict[str, int] = {}
    for dp in doc_paths:
        k = _key(dp)
        if k not in by_key:
            no_config.append(Path(dp).name)
            continue
        used.add(k)
        doc = add_document(home, dp, user, do_redact)
        for kk, v in doc["redactions"].items():
            redactions[kk] = redactions.get(kk, 0) + v
        cfg_raw = by_key[k][1]
        unknown = [f for f in cfg_raw if f not in {x["key"] for x in system["fields"]}]
        rec = add_pair(home, system, doc["id"], doc["name"], doc["text"], cfg_raw, f"import:{Path(config_path).name}",
                       user, {"sha256": doc["sha256"]})
        if rec["problems"] or unknown:
            invalid.append({"document": doc["name"], "problems": rec["problems"], "unknown_fields": unknown})
        matched.append(doc["name"])
    no_doc = [by_key[k][0] for k in by_key if k not in used]
    return {"matched": matched, "invalid": invalid, "documents_without_config": no_config,
            "configs_without_document": no_doc, "redactions": redactions}


# --------------------------------------------------------------------------- datasets
def build_dataset(home: Path, datasets_dir: Path, system: dict, name: str, test_fraction: float = 0.15,
                  max_test: int = 100, seed: int = 42, user: str = "", eval_from: Path | None = None,
                  include_problem_pairs: bool = False, review_weight: int = 2) -> dict:
    from ..data import _LINE_SEPS
    pairs = [p for p in list_pairs(home, system["name"]) if include_problem_pairs or not p.get("problems")]
    if len(pairs) < 10:
        raise ValueError(f"Only {len(pairs)} usable pairs for {system.get('title')}. Import at least 10 documents with "
                         "their configurations (or add sample plans) first.")
    rng = random.Random(seed)
    rng.shuffle(pairs)
    if eval_from and (Path(eval_from) / "eval_config.jsonl").exists():
        evals = [json.loads(l) for l in (Path(eval_from) / "eval_config.jsonl").read_text(encoding="utf-8").split("\n")
                 if l.strip()]
        eval_ids = {e["id"] for e in evals}
    else:
        n_test = min(max_test, max(3, int(len(pairs) * test_fraction)))
        # review corrections always go to training; the test set is drawn from the rest
        pool = [p for p in pairs if not p["source"].startswith("review")]
        evals = [{"id": p["id"], "name": p["name"], "text": p["text"], "config": p["config"], "source": p["source"]}
                 for p in pool[:n_test]]
        eval_ids = {e["id"] for e in evals}
    eval_texts = {re.sub(r"\s+", " ", e["text"]) for e in evals}
    train_pairs = [p for p in pairs if p["id"] not in eval_ids and re.sub(r"\s+", " ", p["text"]) not in eval_texts]
    records = [{"messages": build_messages(system, p["name"], p["text"]) +
                [{"role": "assistant", "content": config_json(system, p["config"])}],
                "source": p["source"].split(":")[0], "id": p["id"]} for p in train_pairs]
    # analyst corrections are the most valuable examples: they show exactly where the adapter went wrong
    records += [r for r in records if r["source"] == "review"] * max(0, review_weight - 1)
    rng.shuffle(records)
    n_val = max(1, len(records) // 20) if len(records) >= 20 else 0
    val, train = records[:n_val], records[n_val:]
    out = Path(datasets_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    def dump(fn, rows):
        with open(out / fn, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(_LINE_SEPS.sub(lambda m: f"\\u{ord(m.group()):04x}", json.dumps(r, ensure_ascii=False)) + "\n")

    dump("train.jsonl", train)
    dump("val.jsonl", val)
    dump("eval_config.jsonl", evals)
    dump("eval_mcq.jsonl", [])
    by_source: dict[str, int] = {}
    for r in train:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    clen = lambda r: sum(len(m["content"]) for m in r["messages"])
    lens = sorted(int(clen(r) / 3.2) + 30 for r in train) or [0]     # JSON and numbers tokenise densely
    pct = lambda q: lens[min(len(lens) - 1, int(len(lens) * q))]
    stats = {"task": "payer_config", "system": system["name"], "system_title": system.get("title", system["name"]),
             "train": len(train), "val": len(val), "eval_mcq": 0, "eval_config": len(evals),
             "by_source": by_source, "eval_by_source": {},
             "config": {"system_prompt": None, "test_fraction": test_fraction, "seed": seed},
             "lengths": {"median": pct(0.5), "p95": pct(0.95), "max": lens[-1],
                         "over": {str(n): sum(1 for x in lens if x > n) for n in (512, 1024, 2048, 4096)}},
             "provenance": {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "built_by": user,
                            "documents": [{"name": p["name"], "sha256": p.get("sha256"), "source": p["source"]}
                                          for p in train_pairs if not p["source"].startswith("sample")][:500],
                            "sample_pairs": sum(1 for p in train_pairs if p["source"].startswith("sample")),
                            "test_set_from": str(Path(eval_from).name) if eval_from else None,
                            "skipped_pairs_with_problems": 0 if include_problem_pairs else
                            sum(1 for p in list_pairs(home, system["name"]) if p.get("problems"))}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
