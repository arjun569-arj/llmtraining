"""Model loading and prompt formatting shared by training, evaluation and chat."""
from __future__ import annotations

import json
from pathlib import Path

import torch

# Fallback template for base models that ship without a chat template.
FALLBACK_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ m['content'] }}\n\n"
    "{% elif m['role'] == 'user' %}### Question:\n{{ m['content'] }}\n\n"
    "{% else %}### Answer:\n{{ m['content'] }}{{ eos_token }}\n\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}### Answer:\n{% endif %}"
)

BASE_MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "0.5B · quick test, runs on CPU or any GPU",
    "Qwen/Qwen2.5-1.5B-Instruct": "1.5B · good first real run, free Colab T4",
    "Qwen/Qwen2.5-3B-Instruct": "3B · T4 (16 GB) with 4-bit",
    "meta-llama/Llama-3.2-3B-Instruct": "3B · gated: accept licence on Hugging Face + token",
    "Qwen/Qwen2.5-7B-Instruct": "7B · needs ~16-24 GB GPU with 4-bit (L4/A10/A100)",
    "google/medgemma-4b-it": "4B medical (Google) · gated, experimental here, 16 GB+ GPU",
}


def device_info() -> dict:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "vram_gb": round(p.total_memory / 1e9, 1),
                "bf16": torch.cuda.is_bf16_supported()}
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return {"device": "mps", "name": "Apple Silicon", "vram_gb": None, "bf16": False}
    return {"device": "cpu", "name": "CPU", "vram_gb": None, "bf16": False}


def bnb_available() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def load_tokenizer(model_id: str, token: str | None = None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, token=token or None, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        tok.chat_template = FALLBACK_TEMPLATE
    return tok


def load_model(model_id: str, load_4bit: bool = False, token: str | None = None, for_training: bool = False):
    from transformers import AutoModelForCausalLM
    info = device_info()
    kwargs: dict = {"token": token or None}
    if load_4bit and bnb_available():
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if info["bf16"] else torch.float16)
        kwargs["device_map"] = {"": 0}
    elif info["device"] == "cuda":
        kwargs["dtype"] = torch.bfloat16 if info["bf16"] else torch.float16
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if info["device"] == "mps" and "device_map" not in kwargs:
        model.to("mps")
    if for_training:
        model.config.use_cache = False
    return model


def load_for_inference(run_dir: str | Path | None = None, base_model: str | None = None, token: str | None = None):
    """Load base model (+ LoRA adapter from a run). Returns (model, tokenizer, has_adapter)."""
    adapter = None
    if run_dir:
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        base_model = cfg["base_model"]
        if (run_dir / "adapter" / "adapter_config.json").exists():
            adapter = run_dir / "adapter"
        load_4bit = cfg.get("load_4bit", False)
    else:
        load_4bit = False
    tok = load_tokenizer(str(adapter) if adapter else base_model, token)
    model = load_model(base_model, load_4bit=load_4bit, token=token)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tok, adapter is not None


def render_prompt(tok, messages: list[dict]) -> str:
    """Render all messages except a trailing assistant turn, ending with the generation prompt."""
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # some templates (e.g. Gemma) reject system messages: fold it into the first user turn
        if messages and messages[0]["role"] == "system":
            sys, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
            if rest:
                rest[0]["content"] = f"{sys}\n\n{rest[0]['content']}"
            return tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)
        raise
