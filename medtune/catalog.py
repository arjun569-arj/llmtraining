"""Model library: which base models suit this GPU, live from Hugging Face, plus search and download.

* sync()      checks the GPU, merges a curated list with models trending on the Hugging Face Hub, estimates the
              training memory of each one and ranks them. Cached in workspace/model_catalog.json.
* search()    any text-generation model on the Hub, with a fit verdict and compatibility notes.
* download()  fetches only what training needs (config, tokenizer, safetensors weights) into the Hugging Face
              cache, so training and chat find it offline afterwards.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path

from .modeling import bnb_available, device_info
from .sizing import estimate_from_params

# Curated picks: good instruction-tuned models that fine-tune well with LoRA. "tier" is a rough quality rank
# (higher = stronger) used only to order models that fit the same GPU.
CURATED = [
    dict(id="Qwen/Qwen2.5-0.5B-Instruct", params=0.49, tier=2, licence="Apache-2.0",
         note="Tiny and fast. For testing the pipeline, CPU runs and very small GPUs."),
    dict(id="Qwen/Qwen3-0.6B", params=0.6, tier=3, licence="Apache-2.0",
         note="Newest small Qwen. Quick experiments."),
    dict(id="meta-llama/Llama-3.2-1B-Instruct", params=1.24, tier=3, licence="Llama 3.2 licence", gated=True,
         note="Small Llama. Exports to Ollama directly."),
    dict(id="Qwen/Qwen2.5-1.5B-Instruct", params=1.54, tier=4, licence="Apache-2.0",
         note="Good first real run; quick to train."),
    dict(id="Qwen/Qwen3-1.7B", params=1.7, tier=5, licence="Apache-2.0",
         note="Strong for its size; hybrid thinking model."),
    dict(id="google/gemma-3-1b-it", params=1.0, tier=3, licence="Gemma terms", gated=True,
         note="Compact Gemma 3 text model. Exports to Ollama directly."),
    dict(id="HuggingFaceTB/SmolLM3-3B", params=3.1, tier=5, licence="Apache-2.0",
         note="Fully open 3B model with long context."),
    dict(id="meta-llama/Llama-3.2-3B-Instruct", params=3.21, tier=5, licence="Llama 3.2 licence", gated=True,
         note="Balanced 3B Llama. Exports to Ollama directly."),
    dict(id="Qwen/Qwen2.5-3B-Instruct", params=3.09, tier=5, licence="Qwen research licence",
         note="Reliable 3B; check the licence for commercial use."),
    dict(id="microsoft/Phi-4-mini-instruct", params=3.84, tier=6, licence="MIT",
         note="Strong reasoning for 3.8B; MIT licence."),
    dict(id="Qwen/Qwen3-4B-Instruct-2507", params=4.0, tier=7, licence="Apache-2.0",
         note="Best quality per GB in this list; a great default."),
    dict(id="google/medgemma-4b-it", params=4.3, tier=6, licence="Health AI Developer Foundations terms",
         gated=True, medical=True, experimental=True,
         note="Medical-tuned by Google (image + text model; text fine-tuning is experimental here)."),
    dict(id="mistralai/Mistral-7B-Instruct-v0.3", params=7.25, tier=6, licence="Apache-2.0",
         note="Proven 7B; exports to Ollama directly."),
    dict(id="Qwen/Qwen2.5-7B-Instruct", params=7.62, tier=7, licence="Apache-2.0",
         note="Strong 7B all-rounder."),
    dict(id="meta-llama/Llama-3.1-8B-Instruct", params=8.03, tier=7, licence="Llama 3.1 licence", gated=True,
         note="Popular 8B; widely supported by serving tools."),
    dict(id="Qwen/Qwen3-8B", params=8.2, tier=8, licence="Apache-2.0",
         note="Top 8B choice; hybrid thinking model."),
    dict(id="Qwen/Qwen2.5-14B-Instruct", params=14.7, tier=8, licence="Apache-2.0",
         note="Large and capable."),
    dict(id="Qwen/Qwen3-14B", params=14.8, tier=9, licence="Apache-2.0", note="Strongest general model in this list."),
    dict(id="google/medgemma-27b-text-it", params=27.0, tier=9, licence="Health AI Developer Foundations terms",
         gated=True, medical=True, note="Google's medical text model; very large."),
]

SKIP_PATTERNS = re.compile(r"gguf|awq|gptq|exl2|mlx|onnx|bnb|4bit|8bit|int4|int8|fp8|nvfp4|-quant|openvino|"
                           r"\bbase\b|reward|embed|abliterat|uncensor", re.I)
NEEDED_FILES = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.tiktoken", "*.txt", "*.jinja"]
SYNC_MAX_AGE = 24 * 3600


def _hub():
    from huggingface_hub import HfApi
    return HfApi()


def _params_from_info(info) -> float | None:
    st = getattr(info, "safetensors", None)
    total = getattr(st, "total", None) if st is not None else None
    if total:
        return total / 1e9
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-z])", info.id.split("/")[-1].replace("-", " ").replace("_", " "))
    return float(m.group(1)) if m else None


def fit_for(params_b: float | None, dev: dict | None = None, bnb: bool | None = None) -> dict:
    """Can this model be fine-tuned here? Uses a comfortable setup: 1,024 tokens, batch 2 (4-bit where possible)."""
    dev = dev or device_info()
    bnb = bnb_available() if bnb is None else bnb
    if not params_b:
        return {"fit": "unknown", "gb": None, "use4": None, "label": "Size unknown"}
    if dev["device"] != "cuda":
        ok = params_b <= 0.7
        return {"fit": "fits" if ok else "no", "gb": None, "use4": False,
                "label": "CPU: slow but works" if ok else "Too large without an NVIDIA GPU"}
    vram = dev["vram_gb"]
    use4 = bnb and params_b * 2 > 0.35 * vram
    gb = estimate_from_params(params_b * 1e9, use4, 2, 1024)["total"]
    gb_min = estimate_from_params(params_b * 1e9, use4 or bnb, 1, 512)["total"]
    if gb <= 0.8 * vram:
        fit = "fits"
    elif gb_min <= 0.92 * vram:
        fit, gb = "tight", gb_min
    else:
        fit = "no"
    label = {"fits": f"Fits: about {gb:.0f} GB", "tight": f"Tight: about {gb:.0f} GB with batch 1, 512 tokens",
             "no": f"Too large: needs about {gb:.0f} GB"}[fit]
    return {"fit": fit, "gb": round(gb, 1), "use4": use4, "label": label + (" in 4-bit" if use4 and fit != "no" else "")}


def downloaded_models() -> dict[str, float]:
    """Models in the Hugging Face cache that have weights: id -> size in GB."""
    out = {}
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_type != "model":
                continue
            files = {f.file_name for rev in repo.revisions for f in rev.files}
            if "config.json" in files and any(n.endswith(".safetensors") for n in files):
                out[repo.repo_id] = round(repo.size_on_disk / 1e9, 2)
    except Exception:
        pass
    return out


def _row(mid: str, params: float | None, source: str, dev: dict, bnb: bool, **extra) -> dict:
    f = fit_for(params, dev, bnb)
    return {"id": mid, "params": params, "source": source, **f, **extra}


def _hub_trending(limit: int = 150, token: str | None = None) -> list:
    api = _hub()
    fields = ["safetensors", "downloads", "likes", "gated", "tags", "createdAt", "pipeline_tag"]
    try:
        models = api.list_models(pipeline_tag="text-generation", sort="trending_score", limit=limit,
                                 expand=fields, token=token)
        return list(models)
    except Exception:
        return list(api.list_models(pipeline_tag="text-generation", sort="downloads", limit=limit,
                                    expand=fields, token=token))


def _usable(info) -> tuple[bool, str]:
    tags = set(getattr(info, "tags", None) or [])
    if "custom_code" in tags:
        return False, "Needs custom code, which the app doesn't run for safety"
    if SKIP_PATTERNS.search(info.id):
        return False, "Quantized or special-purpose copy; use the original model"
    if getattr(info, "safetensors", None) is None and "safetensors" not in tags:
        return False, "No safetensors weights"
    return True, ""


def _rank(r: dict):
    order = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
    usable = r["fit"] in ("fits", "tight")
    return (order[r["fit"]], -r["tier"] if usable else (r["params"] or 99), bool(r.get("gated")), -(r["params"] or 0))


def _best(rows: list[dict]) -> str | None:
    """Strongest curated, non-experimental model that fits comfortably."""
    ok = [r for r in rows if r["fit"] == "fits" and r["source"] == "Curated pick" and not r.get("experimental")]
    return max(ok, key=lambda r: (r["tier"], not r.get("gated"), r["params"] or 0))["id"] if ok else None


def sync(home: Path, online: bool = True, token: str | None = None) -> dict:
    """Rebuild the catalog for the current GPU. Never raises: falls back to the curated list offline."""
    dev, bnb = device_info(), bnb_available()
    rows = [_row(m["id"], m["params"], "Curated pick", dev, bnb, tier=m["tier"], note=m["note"],
                 licence=m["licence"], gated=m.get("gated", False), medical=m.get("medical", False),
                 experimental=m.get("experimental", False)) for m in CURATED]
    known = {r["id"] for r in rows}
    hub_error = None
    if online:
        try:
            for info in _hub_trending(token=token):
                if info.id in known:
                    continue
                ok, _ = _usable(info)
                tags = set(info.tags or [])
                instruct = "conversational" in tags or re.search(r"instruct|chat|-it\b|-it-", info.id, re.I)
                p = _params_from_info(info)
                if not ok or not instruct or not p or not 0.3 <= p <= 75:
                    continue
                dl = info.downloads or 0
                rows.append(_row(info.id, round(p, 2), "Trending on Hugging Face", dev, bnb,
                                 # unvetted: ranked below curated picks of similar size
                                 tier=min(5.5, 0.5 + math.log10(dl + 10) / 2 + min(p, 14) / 6),
                                 note=f"{dl:,} downloads last month, {info.likes or 0:,} likes",
                                 licence=next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "see card"),
                                 gated=bool(info.gated), medical=bool(tags & {"medical", "biology", "clinical"})))
                known.add(info.id)
        except Exception as e:  # offline, proxy, rate limit...
            hub_error = f"{type(e).__name__}: {str(e)[:160]}"
    have = downloaded_models()
    for r in rows:
        r["downloaded"] = r["id"] in have
    order = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
    rows.sort(key=_rank)
    best = _best(rows)
    cat = {"synced_at": time.time(), "online": online and hub_error is None, "hub_error": hub_error,
           "gpu": {k: dev.get(k) for k in ("device", "name", "vram_gb")}, "bnb": bnb, "best": best, "models": rows}
    p = Path(home) / "model_catalog.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cat, indent=2), encoding="utf-8")
    tmp.replace(p)
    return cat


def load(home: Path) -> dict:
    """Cached catalog if it is recent and was built for this GPU; otherwise an instant offline rebuild."""
    p = Path(home) / "model_catalog.json"
    dev = device_info()
    try:
        cat = json.loads(p.read_text(encoding="utf-8"))
        same_gpu = cat["gpu"].get("name") == dev.get("name") and cat["gpu"].get("vram_gb") == dev.get("vram_gb")
        if same_gpu:
            have = downloaded_models()
            for r in cat["models"]:
                r["downloaded"] = r["id"] in have
            return cat
    except Exception:
        pass
    return sync(home, online=False)


def needs_sync(home: Path) -> bool:
    p = Path(home) / "model_catalog.json"
    try:
        cat = json.loads(p.read_text(encoding="utf-8"))
        dev = device_info()
        return (not cat.get("online") or time.time() - cat["synced_at"] > SYNC_MAX_AGE
                or cat["gpu"].get("name") != dev.get("name"))
    except Exception:
        return True


def auto_sync_in_background(home: Path):
    """Called at start-up: refresh from the Hub without delaying the app."""
    if needs_sync(home):
        threading.Thread(target=sync, args=(home,), daemon=True).start()


def search(query: str, token: str | None = None, limit: int = 40) -> list[dict]:
    api = _hub()
    dev, bnb = device_info(), bnb_available()
    have = downloaded_models()
    results = api.list_models(search=query.strip(), pipeline_tag="text-generation", sort="downloads", limit=limit,
                              expand=["safetensors", "downloads", "likes", "gated", "tags", "pipeline_tag"], token=token)
    rows = []
    for info in results:
        ok, why = _usable(info)
        p = _params_from_info(info)
        tags = set(info.tags or [])
        r = _row(info.id, round(p, 2) if p else None, "Search", dev, bnb, downloads=info.downloads or 0,
                 likes=info.likes or 0, gated=bool(info.gated),
                 licence=next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "see card"),
                 usable=ok, problem=why, downloaded=info.id in have,
                 instruct=bool("conversational" in tags or re.search(r"instruct|chat|-it\b", info.id, re.I)))
        if ok and not r["instruct"]:
            r["problem"] = "Base model (not chat-tuned): works, but needs more data to learn your answer style"
        rows.append(r)
    return rows


def download(repo_id: str, token: str | None = None, progress=None) -> str:
    """Download the files training needs. Returns the local folder. progress(fraction, text) is called while it runs."""
    from huggingface_hub import model_info, snapshot_download
    import fnmatch
    info = model_info(repo_id, files_metadata=True, token=token)
    tags = set(info.tags or [])
    if "custom_code" in tags:
        raise RuntimeError("This model needs custom code, which MedTune Studio doesn't run for safety.")
    files = [s for s in (info.siblings or []) if any(fnmatch.fnmatch(s.rfilename.split("/")[-1], pat)
                                                     for pat in NEEDED_FILES)]
    total = sum((s.size or 0) for s in files) or 1
    result: dict = {}

    def run():
        try:
            result["path"] = snapshot_download(repo_id, allow_patterns=NEEDED_FILES, token=token)
        except Exception as e:
            result["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    from huggingface_hub.constants import HF_HUB_CACHE
    blob_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "blobs"
    start = sum(f.stat().st_size for f in blob_dir.glob("*")) if blob_dir.exists() else 0
    while t.is_alive():
        t.join(1.0)
        if progress and blob_dir.exists():
            try:
                done = sum(f.stat().st_size for f in blob_dir.glob("*")) - start
            except OSError:
                continue
            progress(min(0.99, max(done, 0) / total), f"Downloaded {done / 1e9:.2f} of {total / 1e9:.2f} GB")
    if "error" in result:
        e = result["error"]
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
            raise RuntimeError(f"{repo_id} is gated. Accept its licence on its Hugging Face page, then paste a read "
                               "token in the token box and try again.") from e
        raise RuntimeError(f"Download failed: {msg[:300]}") from e
    return result["path"]


GPU_PRESETS = {
    "RTX 3060 / 4060 Ti (12 GB)": 12, "RTX 4060 / 3070 (8 GB)": 8, "RTX 4070 Ti / 4080 (16 GB)": 16,
    "RTX 3090 / 4090 (24 GB)": 24, "RTX 5090 (32 GB)": 32, "Colab T4 (16 GB)": 16, "Cloud L4 / A10 (24 GB)": 24,
    "A100 40 GB": 40, "A100 / H100 80 GB": 80,
}


def rerank(cat: dict, plan: str | None) -> tuple[list[dict], str | None, str]:
    """Rows re-evaluated for a planned GPU (4-bit assumed available). Returns (rows, best, description)."""
    if not plan or plan not in GPU_PRESETS:
        return cat["models"], cat.get("best"), ""
    dev = {"device": "cuda", "name": plan, "vram_gb": GPU_PRESETS[plan]}
    rows = [{**m, **fit_for(m.get("params"), dev, True)} for m in cat["models"]]
    order = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
    rows.sort(key=_rank)
    return rows, _best(rows), plan
