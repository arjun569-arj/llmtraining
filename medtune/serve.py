"""Chat with a trained model, and export it."""
from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path

import torch

from .modeling import load_for_inference, load_model, load_tokenizer, render_prompt


class ChatSession:
    """Keeps one model in memory; the LoRA adapter can be switched off to compare with the base."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.model, self.tok, self.has_adapter = load_for_inference(self.run_dir)
        self.tok.padding_side = "left"

    @torch.no_grad()
    def generate(self, messages: list[dict], use_adapter: bool = True, max_new_tokens: int = 384,
                 temperature: float = 0.3, repetition_penalty: float = 1.1, prefix: str = "") -> str:
        """prefix: text the answer must start with (it is part of the prompt and not returned)."""
        prompt = render_prompt(self.tok, messages) + prefix
        return self.complete(prompt, use_adapter, max_new_tokens, temperature, repetition_penalty).strip()

    @torch.no_grad()
    def complete(self, prompt: str, use_adapter: bool = True, max_new_tokens: int = 384, temperature: float = 0.0,
                 repetition_penalty: float = 1.0) -> str:
        """Continue raw prompt text. Greedy when temperature is 0."""
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(next(self.model.parameters()).device)
        ctx = self.model.disable_adapter() if (self.has_adapter and not use_adapter) else contextlib.nullcontext()
        kw = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
        with ctx:
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                                      pad_token_id=self.tok.pad_token_id, **kw)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def merge_and_save(run_dir: str | Path) -> Path:
    """Merge the LoRA adapter into the base weights -> a normal standalone model folder."""
    from peft import PeftModel
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    out = run_dir / "merged"
    base = load_model(cfg["base_model"], load_4bit=False)   # merge needs full-precision weights
    model = PeftModel.from_pretrained(base, str(run_dir / "adapter")).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    load_tokenizer(str(run_dir / "adapter")).save_pretrained(out)
    (out / "medtune_run.json").write_text(json.dumps(cfg, indent=2))
    return out


def zip_folder(folder: str | Path) -> Path:
    folder = Path(folder)
    return Path(shutil.make_archive(str(folder), "zip", root_dir=folder))


def export_to_ollama(run_dir: str | Path, name: str, quant: str = "q4_K_M", progress=None) -> str:
    """Merge the adapter, write a Modelfile (with the system prompt) and register the model with Ollama."""
    import subprocess
    run_dir = Path(run_dir)
    merged = run_dir / "merged"
    if not (merged / "config.json").exists():
        merge_and_save(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    system = ""
    stats = Path(cfg.get("data_dir", "")) / "stats.json"
    if stats.exists():
        system = (json.loads(stats.read_text()).get("config") or {}).get("system_prompt") or ""
    modelfile = merged / "Modelfile"
    q3 = '"' * 3
    lines = ["FROM .", "PARAMETER temperature 0.3"]
    if system:
        lines.append(f"SYSTEM {q3}{system.replace(q3, chr(39) * 3)}{q3}")
    modelfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manual = (f"\n\nTo do it yourself, open a terminal in `{merged}` and run:\n\n"
              f"```\nollama create {name}" + ("" if quant == "none" else f" --quantize {quant}") + "\n```")
    exe = shutil.which("ollama")
    if not exe:
        return ("**Ollama was not found on this computer.** Install it from ollama.com, then click the button again."
                f"\n\nThe merged model and its Modelfile are ready in `{merged}`." + manual)
    if progress:
        progress(0.6, "Creating the Ollama model (this can take several minutes)")
    cmd = [exe, "create", name, "-f", str(modelfile)] + ([] if quant == "none" else ["--quantize", quant])
    try:
        p = subprocess.run(cmd, cwd=merged, capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return "**Ollama took longer than an hour and was stopped.**" + manual
    out = (p.stdout + p.stderr).strip()
    if p.returncode == 0:
        return (f"**Done.** Your model is available in Ollama as `{name}`. Try it with:\n\n```\nollama run {name}\n```\n\n"
                "It also appears in apps that use Ollama, such as Open WebUI, and in Ollama's API at "
                f"`http://localhost:11434` (model name `{name}`).")
    hint = ""
    if "unsupported" in out.lower() or "architecture" in out.lower():
        hint = ("\n\nThis Ollama version cannot import this model architecture directly. Update Ollama, choose a "
                "Llama, Mistral, Gemma or Phi-3 base model, or convert the merged model to GGUF with llama.cpp's "
                "`convert_hf_to_gguf.py` and use `FROM model.gguf` in the Modelfile.")
    return f"**Ollama could not create the model.**\n\n```\n{out[-1500:]}\n```" + hint + manual
