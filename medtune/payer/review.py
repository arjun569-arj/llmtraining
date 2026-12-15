"""Analyst review: check each generated configuration field by field; corrections become training data."""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

from . import payer_home, schema, store


def reviews_dir(home: Path) -> Path:
    d = payer_home(home) / "reviews"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_sets(home: Path) -> list[str]:
    return [p.stem for p in sorted(reviews_dir(home).glob("*.json"), key=lambda p: -p.stat().st_mtime)]


def load_set(home: Path, name: str) -> dict:
    return json.loads((reviews_dir(home) / f"{name}.json").read_text(encoding="utf-8"))


def save_set(home: Path, data: dict):
    p = reviews_dir(home) / f"{data['name']}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def create_set(home: Path, name: str, system: dict, run: str, docs: list[dict], translator, user: str = "",
               progress=None) -> dict:
    """docs: [{id, name, text}]. The active adapter writes a configuration for each one."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:60] or time.strftime("review-%m%d-%H%M")
    if (reviews_dir(home) / f"{name}.json").exists():
        raise ValueError(f"A review batch called '{name}' already exists.")
    items = []
    for i, d in enumerate(docs):
        r = translator.translate(system, d["name"], d["text"])
        r["flags"].pop("_document", None)
        items.append({"i": i, "doc_id": d["id"], "name": d["name"], "text": d["text"], "model": r["config"],
                      "flags": r["flags"], "corrected": None, "changed": [], "reviewer": None, "reviewed_at": None,
                      "note": ""})
        if progress:
            progress((i + 1) / len(docs), f"{i + 1}/{len(docs)} configurations written")
    data = {"name": name, "system": system["name"], "run": run, "created_by": user, "created_at": time.time(),
            "items": items}
    save_set(home, data)
    return data


def save_item(home: Path, set_name: str, i: int, corrected: dict, reviewer: str, note: str = "") -> dict:
    data = load_set(home, set_name)
    system = schema.get_system(home, data["system"])
    fields = {f["key"]: f for f in system["fields"]}
    clean, bad = {}, []
    for k, f in fields.items():
        v, ok = schema.normalize(f, corrected.get(k))
        if not ok:
            if v is None and f.get("required"):
                bad.append(f"{f['label']} ({k}) is required")
            else:
                hint = f" (one of {', '.join(map(str, f['allowed']))})" if f.get("allowed") else f" ({f['type']})"
                bad.append(f"{f['label']} ({k}): “{corrected.get(k)}” is not valid{hint}")
        clean[k] = v if ok else None
    if bad:
        raise ValueError("Fix these values first: " + "; ".join(bad[:6]))
    it = data["items"][i]
    it["corrected"] = clean
    it["changed"] = [k for k in fields if not schema.same(fields[k], it["model"].get(k), clean.get(k))]
    it["reviewer"], it["reviewed_at"], it["note"] = reviewer, time.time(), note
    save_set(home, data)
    return it


def stats(data: dict, system: dict) -> dict:
    fields = {f["key"]: f for f in system["fields"]}
    done = [it for it in data["items"] if it["corrected"] is not None]
    changed = sum(len(it["changed"]) for it in done)
    by_cat: dict[str, int] = {}
    for it in done:
        for k in it["changed"]:
            c = fields.get(k, {}).get("category", "Other")
            by_cat[c] = by_cat.get(c, 0) + 1
    nf = len(done) * len(fields)
    return {"items": len(data["items"]), "reviewed": len(done), "fields_checked": nf, "fields_changed": changed,
            "accepted_share": 1 - changed / nf if nf else None,
            "accepted_unchanged": sum(1 for it in done if not it["changed"]),
            "changes_by_category": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])),
            "reviewers": sorted({it["reviewer"] for it in done if it["reviewer"]})}


def to_training(home: Path, set_names: list[str], user: str = "") -> dict:
    """Reviewed configurations become (document, configuration) pairs, marked as coming from review."""
    n, prefs = 0, []
    for s in set_names:
        data = load_set(home, s)
        system = schema.get_system(home, data["system"])
        for it in data["items"]:
            if it["corrected"] is None:
                continue
            store.add_pair(home, system, it["doc_id"], it["name"], it["text"], it["corrected"], f"review:{s}", user,
                           {"reviewer": it["reviewer"], "changed_fields": it["changed"]})
            n += 1
            if it["changed"]:
                prefs.append({"messages": store.build_messages(system, it["name"], it["text"]),
                              "chosen": store.config_json(system, it["corrected"]),
                              "rejected": store.config_json(system, it["model"]), "source": f"review:{s}"})
    return {"pairs_added": n, "preference_pairs": prefs}


def build_refine_dataset(home: Path, datasets_dir: Path, set_names: list[str], parent_data: Path, name: str,
                         user: str = "") -> dict:
    """Corrections + all earlier pairs, keeping the parent's test documents so accuracy stays comparable.
    Also writes pairs.jsonl (corrected vs model output) for a preference-training round."""
    first = load_set(home, set_names[0])
    system = schema.get_system(home, first["system"])
    added = to_training(home, set_names, user)
    st = store.build_dataset(home, datasets_dir, system, name, user=user, eval_from=parent_data)
    out = Path(datasets_dir) / name
    prefs = added["preference_pairs"]
    random.Random(0).shuffle(prefs)
    n_val = max(1, len(prefs) // 10) if len(prefs) >= 20 else 0
    for fn, rows in (("pairs.jsonl", prefs[n_val:]), ("pairs_val.jsonl", prefs[:n_val])):
        with open(out / fn, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    used = st["by_source"].get("review", 0)
    st["feedback"] = {"review_sets": set_names, "corrections": added["pairs_added"], "corrections_in_training": used,
                      "corrections_on_test_documents": added["pairs_added"] - used,
                      "preference_pairs": len(prefs), "parent_dataset": Path(parent_data).name}
    (out / "stats.json").write_text(json.dumps(st, indent=2))
    return st
