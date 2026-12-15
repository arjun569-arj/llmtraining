"""Field-by-field accuracy against configurations people made, on documents the model never trained on."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import evidence, schema
from .registry import system_of_run


def compare(system: dict, expected: dict, got: dict) -> dict[str, str]:
    """key -> correct | wrong | missing (expected a value, got none) | extra (expected none, got a value)"""
    out = {}
    for f in system["fields"]:
        k = f["key"]
        e, g = expected.get(k), got.get(k)
        if schema.same(f, e, g):
            out[k] = "correct"
        elif g is None:
            out[k] = "missing"
        elif e is None:
            out[k] = "extra"
        else:
            out[k] = "wrong"
    return out


def score(system: dict, results: list[dict]) -> dict:
    fields = {f["key"]: f for f in system["fields"]}
    tot = cor = 0
    by_cat: dict[str, list[int]] = {}
    by_field: dict[str, list[int]] = {}
    types = {"wrong": 0, "missing": 0, "extra": 0}
    examples, perfect, first_ok, fills, review = [], 0, 0, 0, 0
    for r in results:
        st = compare(system, r["expected"], r["got"])
        ok_all = True
        for k, s in st.items():
            c = fields[k].get("category", "Other")
            by_cat.setdefault(c, [0, 0])
            by_field.setdefault(k, [0, 0])
            tot += 1
            by_cat[c][1] += 1
            by_field[k][1] += 1
            if s == "correct":
                cor += 1
                by_cat[c][0] += 1
                by_field[k][0] += 1
            else:
                ok_all = False
                types[s] += 1
                if len(examples) < 40:
                    examples.append({"document": r["name"], "field": k, "label": fields[k]["label"], "type": s,
                                     "expected": schema.display(fields[k], r["expected"].get(k)) or "(empty)",
                                     "got": schema.display(fields[k], r["got"].get(k)) or "(empty)"})
        perfect += ok_all
        first_ok += bool(r.get("first_pass_ok"))
        fills += sum(1 for v in r.get("flags", {}).values() if v.startswith("filled"))
        review += sum(1 for v in r.get("flags", {}).values() if not v.startswith("filled"))
    n = len(results) or 1
    worst = sorted(((k, c / t) for k, (c, t) in by_field.items() if t), key=lambda kv: kv[1])[:8]
    return {"plans": len(results), "fields": tot, "correct": cor, "accuracy": cor / tot if tot else 0.0,
            "plans_all_correct": perfect / n, "first_pass_ok": first_ok / n,
            "second_pass_fields_per_plan": fills / n, "flagged_fields_per_plan": review / n,
            "errors": types, "wrong_fields_per_plan": (tot - cor) / n,
            "unsupported_per_plan": sum(r.get("unsupported", 0) for r in results) / n,
            "by_category": {c: {"n": t, "correct": k, "accuracy": k / t}
                            for c, (k, t) in sorted(by_cat.items(),
                                                    key=lambda kv: schema.categories(system).index(kv[0])
                                                    if kv[0] in schema.categories(system) else 99)},
            "weakest_fields": [{"field": k, "label": fields[k]["label"], "accuracy": a} for k, a in worst if a < 1],
            "examples": examples,
            "seconds_per_plan": round(sum(r.get("seconds", 0) for r in results) / n, 1)}


def run(run_dir: str | Path, home: Path, n: int | None = None, include_base: bool = False,
        progress=None, translator=None) -> dict:
    from .translate import Translator
    run_dir = Path(run_dir)
    sysname, data_dir = system_of_run(run_dir)
    if not sysname:
        raise ValueError("This run was not trained on a payer configuration dataset.")
    system = schema.get_system(home, sysname)
    items = [json.loads(l) for l in (data_dir / "eval_config.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    if n:
        items = items[:int(n)]
    if not items:
        raise ValueError("The dataset has no test documents.")
    t = translator or Translator(run_dir)
    t0 = time.time()
    out = {"tuned": []} | ({"base": []} if include_base else {})
    total = len(items) * (2 if include_base else 1)
    done = 0
    try:
        for it in items:
            for mode in out:
                r = t.translate(system, it["name"], it["text"], use_adapter=(mode == "tuned"))
                r["flags"].pop("_document", None)
                unsupported = sum(1 for e in evidence.check(system, r["config"], it["text"]).values() if not e["found"])
                out[mode].append({"id": it["id"], "name": it["name"], "expected": it["config"], "got": r["config"],
                                  "flags": r["flags"], "first_pass_ok": r["first_pass_ok"], "seconds": r["seconds"],
                                  "unsupported": unsupported})
                done += 1
                if progress:
                    progress(done / total, f"{done}/{total} documents")
    finally:
        if translator is None:
            t.close()
    res = {"system": sysname, "system_title": system.get("title", sysname), "dataset": data_dir.name,
           "documents": len(items), "at": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
           "tuned": score(system, out["tuned"]), "base": score(system, out["base"]) if include_base else None,
           "details": out["tuned"]}
    (run_dir / "payer_eval.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def load(run_dir: str | Path) -> dict | None:
    p = Path(run_dir) / "payer_eval.json"
    return json.loads(p.read_text()) if p.exists() else None
