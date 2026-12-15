"""Benchmark: multiple-choice accuracy of the base model vs the fine-tuned model.

For each question the model sees the question + options and we compare the
probability it assigns to each option letter as the next token. This is fast,
deterministic and does not depend on parsing free-text answers.
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Callable

import torch

from .data import DEFAULT_SYSTEM_PROMPT, format_mcq, read_jsonl
from .modeling import load_for_inference, render_prompt


def _letter_ids(tok, letters):
    ids = {}
    for L in letters:
        cands = set()
        for s in (L, " " + L):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                cands.add(enc[0])
        ids[L] = sorted(cands)
    return ids


@torch.no_grad()
def score_items(model, tok, items, system: str | None, batch_size: int = 8,
                progress: Callable[[float], None] | None = None) -> list[str]:
    device = next(model.parameters()).device
    tok.padding_side = "left"
    preds = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        prompts = []
        for it in batch:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": format_mcq(it["question"], it["options"])}]
            prompts.append(render_prompt(tok, msgs))
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        logits = model(**enc).logits[:, -1, :].float()
        for j, it in enumerate(batch):
            lid = _letter_ids(tok, list(it["options"].keys()))
            scores = {L: max(logits[j, t].item() for t in ts) for L, ts in lid.items() if ts}
            preds.append(max(scores, key=scores.get))
        if progress:
            progress(min(1.0, (i + batch_size) / len(items)))
    return preds


def _summarise(items, preds):
    by_src: dict[str, list[int]] = {}
    for it, p in zip(items, preds):
        by_src.setdefault(it.get("source", "all"), []).append(int(p == it["answer"]))
    out = {s: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for s, v in by_src.items()}
    allv = [int(p == it["answer"]) for it, p in zip(items, preds)]
    out["ALL"] = {"n": len(allv), "accuracy": round(sum(allv) / max(1, len(allv)), 4)}
    return out


def run_eval(run_dir: str | Path, max_items: int | None = None, compare_base: bool = True,
             progress: Callable[[float, str], None] | None = None) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    data_dir = Path(cfg["data_dir"])
    items = read_jsonl(data_dir / "eval_mcq.jsonl")
    if max_items:
        items = items[:max_items]
    if not items and (data_dir / "eval_config.jsonl").exists():
        raise RuntimeError("This is a benefit configuration adapter. Measure it in Benefit configuration → "
                           "Evaluate and report card, which scores it field by field.")
    if not items:
        raise RuntimeError("No evaluation questions. Tick at least one benchmark in the Data tab "
                           "or upload an MCQ file (question, A, B, C, D, answer).")
    stats_path = data_dir / "stats.json"
    system = DEFAULT_SYSTEM_PROMPT
    if stats_path.exists():
        system = json.loads(stats_path.read_text())["config"].get("system_prompt")

    t0 = time.time()
    model, tok, has_adapter = load_for_inference(run_dir)
    result = {"n_items": len(items), "base_model": cfg["base_model"]}

    if compare_base:
        ctx = model.disable_adapter() if has_adapter else contextlib.nullcontext()
        with ctx:
            base_preds = score_items(model, tok, items, system,
                                     progress=(lambda f: progress(f * 0.5, "Scoring base model")) if progress else None)
        result["base"] = _summarise(items, base_preds)
    if has_adapter:
        tuned_preds = score_items(model, tok, items, system,
                                  progress=(lambda f: progress(0.5 + f * 0.5, "Scoring fine-tuned model")) if progress else None)
        result["tuned"] = _summarise(items, tuned_preds)

    # keep examples where the two models disagree: the most useful thing to read
    examples = []
    if compare_base and has_adapter:
        for it, b, t in zip(items, base_preds, tuned_preds):
            if b != t and len(examples) < 50:
                examples.append({"question": it["question"][:300], "answer": it["answer"],
                                 "base": b, "tuned": t, "source": it.get("source")})
    result["disagreements"] = examples
    result["seconds"] = round(time.time() - t0, 1)
    (run_dir / "eval_results.json").write_text(json.dumps(result, indent=2))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
