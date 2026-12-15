"""GPU memory estimate for a training configuration, and automatic settings for the user's GPU.

The estimate is approximate (±25%): weights + LoRA optimizer state + activations + logits + CUDA overhead.
It is meant to answer "will this fit?" before a run, not to replace measuring it.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=32)
def model_shape(model_id: str) -> dict:
    """Layers, hidden size etc. from the model's config (downloads only config.json)."""
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(model_id)
        c = getattr(c, "text_config", None) or c
        h = c.hidden_size
        L = c.num_hidden_layers
        heads = c.num_attention_heads
        kv = getattr(c, "num_key_value_heads", None) or heads
        hd = getattr(c, "head_dim", None) or h // heads
        inter = getattr(c, "intermediate_size", None) or 4 * h
        vocab = c.vocab_size
        tied = bool(getattr(c, "tie_word_embeddings", False))
        attn = h * heads * hd * 2 + h * kv * hd * 2
        params = L * (attn + 3 * h * inter) + vocab * h * (1 if tied else 2)
        return {"params": params, "hidden": h, "layers": L, "vocab": vocab, "known": True}
    except Exception:
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_id.replace("-", " "))
        p = float(m.group(1)) * 1e9 if m else 1.5e9
        h = int(1024 * (p / 0.5e9) ** 0.4)
        return {"params": p, "hidden": h, "layers": max(16, int(24 * (p / 1e9) ** 0.25)), "vocab": 128000,
                "known": False}


def shape_from_params(P: float) -> dict:
    """Typical transformer shape for a parameter count (used when only the size is known)."""
    h = int(896 * (P / 0.5e9) ** 0.42)
    L = max(16, int(24 * (P / 0.5e9) ** 0.18))
    return {"params": P, "hidden": h, "layers": L, "vocab": 152000, "known": False}


def estimate_from_params(P: float, load_4bit: bool, batch: int, seq_len: int, lora_r: int = 16,
                         grad_ckpt: bool = True) -> dict:
    return _estimate(shape_from_params(P), load_4bit, batch, seq_len, lora_r, grad_ckpt)


def estimate_gb(model_id: str, load_4bit: bool, batch: int, seq_len: int, lora_r: int = 16,
                grad_ckpt: bool = True) -> dict:
    return _estimate(model_shape(model_id), load_4bit, batch, seq_len, lora_r, grad_ckpt)


def _estimate(s: dict, load_4bit: bool, batch: int, seq_len: int, lora_r: int, grad_ckpt: bool) -> dict:
    P, h, L, V = s["params"], s["hidden"], s["layers"], s["vocab"]
    weights = P * (0.56 if load_4bit else 2.0)                     # nf4 ≈ 4.5 bits incl. scales; else fp16/bf16
    lora_p = L * 7 * 2 * h * lora_r                               # rough: 7 linear layers per block
    lora_state = lora_p * 16                                      # fp32 weight + grad + 2 Adam moments
    tokens = batch * seq_len
    per_layer = (2 if grad_ckpt else 18) * h * 2                  # bytes per token per layer
    acts = tokens * L * per_layer + tokens * h * 34               # + one recomputed layer when checkpointing
    # vocabulary scores are computed for answer tokens only (see train.py); answers are rarely over ~1,500 tokens
    logits = batch * min(seq_len, 1536) * V * 4 * 3               # fp32 scores, softmax and gradient
    total = (weights + lora_state + acts + logits) / 1e9 + 0.9      # CUDA context / allocator overhead
    return {"total": round(total, 1), "weights": round(weights / 1e9, 1), "activations": round((acts + logits) / 1e9, 1),
            "params_b": round(P / 1e9, 2), "params_label": f"{P / 1e9:.1f}B" if P >= 1e8 else f"{P / 1e6:.0f}M" if P >= 1e6 else f"{P / 1e3:.0f}K",
            "known": s["known"]}


def fit_label(est: float, vram: float | None) -> tuple[str, str]:
    if not vram:
        return "unknown", "No GPU detected, so this can't be checked."
    r = est / vram
    if r <= 0.8:
        return "fits", f"Should fit: about {est} GB of your {vram} GB."
    if r <= 0.95:
        return "tight", f"Tight: about {est} GB of your {vram} GB. Close other GPU programs, or lower the batch size."
    return "no", f"Probably won't fit: about {est} GB needed, your GPU has {vram} GB."


def dataset_profile(data_dir: str | Path) -> dict:
    """Number of examples and the 95th-percentile length in tokens (estimated from characters)."""
    from .data import read_jsonl
    rows = read_jsonl(Path(data_dir) / "train.jsonl")
    lens = sorted((len(r["text"]) if "text" in r else sum(len(m["content"]) for m in r["messages"])) / 3.6 + 30
                  for r in rows) or [256]
    p95 = int(lens[int(len(lens) * 0.95) - 1 if len(lens) > 1 else 0])
    try:   # payer datasets record a denser estimate (JSON and numbers take more tokens per character)
        import json
        p95 = max(p95, int(json.loads((Path(data_dir) / "stats.json").read_text())["lengths"]["p95"]))
    except Exception:
        pass
    return {"n": len(rows), "p95": p95}


def recommend(model_id: str, data_dir: str | Path | None, device: dict, bnb: bool) -> tuple[dict, str]:
    """Settings that fit the GPU and suit the dataset, with a plain explanation."""
    vram = device.get("vram_gb") if device.get("device") == "cuda" else None
    prof = dataset_profile(data_dir) if data_dir and (Path(data_dir) / "train.jsonl").exists() else {"n": 2000, "p95": 600}
    seq = min(8192, max(256, ((int(prof["p95"] * 1.05) + 127) // 128) * 128))
    s = model_shape(model_id)
    use4 = bool(bnb and vram and (s["params"] > 1.2e9 or s["params"] * 2 / 1e9 > 0.4 * vram))
    batch = 1
    for b in (16, 8, 4, 2, 1):
        if vram is None:
            batch = 2
            break
        if estimate_gb(model_id, use4, b, seq)["total"] <= 0.75 * vram:
            batch = b
            break
    else:
        while seq > 512 and estimate_gb(model_id, use4, 1, seq)["total"] > 0.75 * vram:
            seq //= 2
    accum = max(1, 16 // batch)
    n = prof["n"]
    epochs = 3 if n < 1000 else 2 if n < 10000 else 1
    cfg = dict(load_4bit=use4, batch_size=batch, grad_accum=accum, max_seq_len=seq, epochs=float(epochs),
               max_steps=-1, learning_rate=2e-4, lora_r=16, lora_alpha=32,
               early_stopping_patience=3 if n >= 500 else 0)
    est = est0 = estimate_gb(model_id, use4, batch, seq)
    why = [f"{n:,} training examples, 95% of them shorter than about {prof['p95']} tokens → max length {seq}.",
           f"{'4-bit QLoRA' if use4 else 'Full-precision weights'} for a {est0['params_label']} model"
           + (f" on {device.get('name')} ({vram} GB)." if vram else " (no GPU found: CPU settings)."),
           f"Batch {batch} × accumulation {accum} = {batch * accum} examples per update; about {est['total']} GB.",
           f"{epochs} epoch{'s' if epochs > 1 else ''} for this dataset size"
           + (", with early stopping if validation loss stops improving." if cfg["early_stopping_patience"] else ".")]
    if not est["known"]:
        why.append("Model size guessed from its name (config not reachable), so treat the memory figure as rough.")
    return cfg, "\n".join(f"- {w}" for w in why)
