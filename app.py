"""MedTune Studio - web UI.

    python app.py                 # http://localhost:7860
    python app.py --share         # public link (e.g. from Google Colab)
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless Windows cache warning

import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage pings from the web framework
if os.environ.get("MEDTUNE_OFFLINE") == "1":                 # air-gapped: never reach the internet
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import gradio as gr
import pandas as pd

from medtune.data import DEFAULT_SYSTEM_PROMPT, PUBLIC_DATASETS, BuildConfig, build_dataset, read_jsonl
from medtune.modeling import BASE_MODELS, bnb_available, device_info
from medtune import access, audit
from medtune.downloads import deliver
import ui_render

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get("MEDTUNE_HOME", ROOT / "workspace"))
DATASETS_DIR, RUNS_DIR = HOME / "datasets", HOME / "runs"
for d in (DATASETS_DIR, RUNS_DIR):
    d.mkdir(parents=True, exist_ok=True)

STATE = {"proc": None, "run": None, "chat": None, "chat_run": None}

PRESETS = {
    "Quick test (~5 min)": dict(epochs=1.0, max_steps=60, max_seq_len=512),
    "Standard (1 epoch)": dict(epochs=1.0, max_steps=-1, max_seq_len=1024),
    "Thorough (2 epochs)": dict(epochs=2.0, max_steps=-1, max_seq_len=1024),
}


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", s.strip()).strip("-") or time.strftime("%Y%m%d-%H%M")


def list_datasets():
    return sorted([p.name for p in DATASETS_DIR.iterdir() if (p / "train.jsonl").exists()], reverse=True)


def list_runs(only_done=False):
    runs = []
    for p in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (p / "config.json").exists() and (not only_done or (p / "adapter" / "adapter_config.json").exists()):
            runs.append(p.name)
    return runs


def device_banner():
    """Header with the hardware status (warns when an NVIDIA GPU is present but PyTorch can't use it)."""
    d = device_info()
    warn = None
    if d["device"] == "cpu":
        import shutil
        import torch
        if shutil.which("nvidia-smi"):
            build = "a CPU-only build" if torch.version.cuda is None else f"built for CUDA {torch.version.cuda}"
            warn = (f"An NVIDIA GPU is installed, but PyTorch is {build}, so training would run on the CPU. "
                    "Close the app and run <b>setup_windows.bat</b> to fix it.")
    elif d["device"] == "cuda" and not bnb_available():
        d = {**d, "name": d["name"] + " (install bitsandbytes for 4-bit)"}
    from medtune import workspace as ws
    brand = ws.load_branding(HOME)
    return ui_render.header_html(d, warn, brand, ws.logo_data_uri(HOME, brand))


# ----------------------------------------------------------------------------- Data tab
def do_build(name, sysprompt, scrub, weight, eval_n, eval_srcs, files, *counts, progress=gr.Progress(),
             request: gr.Request = None):
    user = access.require(HOME, request, "data")
    logs = []

    def log(msg):
        logs.append(msg)
        progress(min(0.95, len(logs) / 20), desc=msg[:80])

    cfg = BuildConfig(
        public={k: int(n) for k, n in zip(PUBLIC_DATASETS, counts)},
        user_files=[f if isinstance(f, str) else f.name for f in (files or [])],
        eval_sources=list(eval_srcs or []), eval_per_source=int(eval_n),
        system_prompt=sysprompt.strip() or None, user_weight=int(weight), scrub=bool(scrub))
    if not any(cfg.public.values()) and not cfg.user_files:
        raise gr.Error("Choose at least one public dataset or upload a file.")
    out = DATASETS_DIR / slug(name)
    try:
        stats = build_dataset(cfg, out, log=log)
    except Exception as e:
        raise gr.Error(f"Dataset build failed: {e}\n\nIf you are offline, see README → 'Offline data'.")
    preview = []
    for r in read_jsonl(out / "train.jsonl")[:8]:
        if "text" in r:
            preview.append({"source": r["source"], "input": r["text"], "target": "(raw text)",
                            "length": f"{len(r['text']):,} chars"})
        else:
            preview.append({"source": r["source"],
                            "input": next(m["content"] for m in r["messages"] if m["role"] == "user"),
                            "target": r["messages"][-1]["content"],
                            "length": f"answer {len(r['messages'][-1]['content']):,} chars"})
    audit.log(HOME, user, "dataset.build", out.name, train=stats["train"], test=stats["eval_mcq"],
              files=[f["name"] + ":" + f["sha256"][:16] for f in stats["provenance"]["files"]],
              public={k: v for k, v in cfg.public.items() if v}, scrub=cfg.scrub)
    summary = ui_render.dataset_html(out.name, stats)
    choices = list_datasets()
    return ("\n".join(logs), summary, pd.DataFrame(preview),
            gr.update(choices=choices, value=out.name))


# ----------------------------------------------------------------------------- Train tab
def apply_preset(p):
    v = PRESETS[p]
    return v["epochs"], v["max_steps"], v["max_seq_len"]


def fit_check(base_model, use4, bs, seqlen, r, gckpt):
    """Live 'will it fit?' line under the settings."""
    from medtune.sizing import estimate_gb, fit_label
    d = device_info()
    if not base_model:
        return ""
    try:
        est = estimate_gb(base_model.strip(), bool(use4) and bnb_available(), int(bs), int(seqlen), int(r), bool(gckpt))
    except Exception:
        return ""
    kind, msg = fit_label(est["total"], d.get("vram_gb") if d["device"] == "cuda" else None)
    icon = {"fits": "🟢", "tight": "🟠", "no": "🔴"}.get(kind, "⚪")
    return f"{icon} **Estimated GPU memory:** {msg} ({est['params_label']} parameters)"


def recommend_settings(base_model, dataset):
    from medtune.sizing import recommend
    d = device_info()
    cfg, why = recommend(base_model.strip(), DATASETS_DIR / dataset if dataset else None, d, bnb_available())
    return (cfg["load_4bit"], cfg["batch_size"], cfg["grad_accum"], cfg["max_seq_len"], cfg["epochs"],
            cfg["max_steps"], cfg["learning_rate"], cfg["lora_r"], cfg["lora_alpha"], cfg["early_stopping_patience"],
            "**Recommended settings applied:**\n" + why,
            fit_check(base_model, cfg["load_4bit"], cfg["batch_size"], cfg["max_seq_len"], cfg["lora_r"], True))


def start_training(dataset, base_model, hf_token, run_name, use4, r, alpha, lr, epochs, max_steps,
                   bs, ga, seqlen, gckpt=True, sched="cosine", warmup=0.03, wd=0.0, gnorm=1.0, neft=0,
                   lora_drop=0.05, targets="all-linear", dora=False, rslora=False, evals=8, patience=0, seed=42,
                   on_prompt=False, overlen="cut", request: gr.Request = None):
    user = access.require(HOME, request, "train")
    if STATE["proc"] and STATE["proc"].poll() is None:
        raise gr.Error(f"Run '{STATE['run']}' is still training. Stop it first.")
    if not dataset:
        raise gr.Error("Build or choose a dataset first (Data tab).")
    if hf_token.strip():
        os.environ["HF_TOKEN"] = hf_token.strip()   # inherited by the training process, never written to disk
    name = slug(run_name or f"{base_model.split('/')[-1]}-{dataset}-{time.strftime('%m%d-%H%M')}")
    run_dir = RUNS_DIR / name
    if (run_dir / "config.json").exists():
        raise gr.Error(f"A run named '{name}' already exists. Pick another name.")
    run_dir.mkdir(parents=True)
    cfg = dict(base_model=base_model.strip(), data_dir=str(DATASETS_DIR / dataset), load_4bit=bool(use4),
               lora_r=int(r), lora_alpha=int(alpha), learning_rate=float(lr), epochs=float(epochs),
               max_steps=int(max_steps), batch_size=int(bs), grad_accum=int(ga), max_seq_len=int(seqlen),
               gradient_checkpointing=bool(gckpt), lr_scheduler=sched, warmup_ratio=float(warmup),
               weight_decay=float(wd), max_grad_norm=float(gnorm), neftune_alpha=float(neft),
               lora_dropout=float(lora_drop), target_modules=targets, use_dora=bool(dora), use_rslora=bool(rslora),
               evals_per_run=int(evals), early_stopping_patience=int(patience), seed=int(seed),
               train_on_prompt=bool(on_prompt), overlength=overlen)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    out = open(run_dir / "stdout.log", "w")
    STATE["proc"] = subprocess.Popen([sys.executable, "-m", "medtune.train", str(run_dir)], cwd=ROOT,
                                     stdout=out, stderr=subprocess.STDOUT, env=os.environ.copy())
    STATE["run"] = name
    audit.log(HOME, user, "train.start", name, base_model=cfg["base_model"], dataset=dataset, steps=cfg["max_steps"],
              epochs=cfg["epochs"], lora_r=cfg["lora_r"], qlora=cfg["load_4bit"])
    return f"Started **{name}**", gr.update(choices=list_runs(), value=name)


def resume_run(base: Path, run, module: str = "medtune.train"):
    """Continue a stopped, interrupted or failed run from its last checkpoint."""
    if STATE["proc"] and STATE["proc"].poll() is None:
        raise gr.Error(f"'{STATE['run']}' is still training. Wait for it or stop it first.")
    if not run or not (base / run / "config.json").exists():
        raise gr.Error("Choose the run to resume.")
    rd = base / run
    from medtune.train import read_status, write_status
    st = read_status(rd)
    if st.get("state") == "done":
        raise gr.Error("This run already finished. Start a new run to train further.")
    if not list((rd / "checkpoints").glob("checkpoint-*")):
        raise gr.Error("No checkpoint was saved for this run yet (they are written every ~5% of the steps). "
                       "Start it again as a new run.")
    (rd / "STOP").unlink(missing_ok=True)
    write_status(rd, state="loading", message="Resuming from the last checkpoint", eta_seconds=None)
    out = open(rd / "stdout.log", "a")
    STATE["proc"] = subprocess.Popen([sys.executable, "-m", module, str(rd)], cwd=ROOT,
                                     stdout=out, stderr=subprocess.STDOUT, env=os.environ.copy())
    STATE["run"] = run
    return f"Resuming **{run}** from its last checkpoint."


def stop_training(run, request: gr.Request = None):
    user = access.require(HOME, request, "train")
    if run:
        (RUNS_DIR / run / "STOP").touch()
        audit.log(HOME, user, "train.stop", run)
    return "Stop requested. The current step finishes, then the adapter and a checkpoint are saved; use Resume to continue later."


def poll(run):
    import viz3d
    html_, tail = poll_run(RUNS_DIR, run)
    rd = RUNS_DIR / run if run else None
    ours = STATE["run"] == run and STATE["proc"] is not None
    data = viz3d.data_json(rd, alive=ours and STATE["proc"].poll() is None,
                           crashed=ours and STATE["proc"].poll() not in (None, 0))
    return html_, tail, data


def poll_run(base: Path, run):
    """Training monitor HTML and the technical log for a run folder (LLM or NLP)."""
    if not run or not (base / run).exists():
        return ui_render.monitor_html(None), ""
    rd = base / run
    ours = STATE["run"] == run and STATE["proc"] is not None
    crashed = ours and STATE["proc"].poll() not in (None, 0)
    alive = ours and STATE["proc"].poll() is None
    tail = ""
    if (rd / "stdout.log").exists():
        raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", (rd / "stdout.log").read_text(errors="replace"))
        lines = [l.split("\r")[-1] for l in raw.splitlines()]           # keep last tqdm refresh per line
        tail = "\n".join(l for l in lines if l.strip() and "warn" not in l.lower())[-3000:]
    return ui_render.monitor_html(rd, crashed, alive), tail


# ----------------------------------------------------------------------------- Evaluate tab
def do_eval(run, n, progress=gr.Progress(), request: gr.Request = None):
    user = access.require(HOME, request, "evaluate")
    if not run:
        raise gr.Error("Choose a finished run.")
    from medtune.evaluate import run_eval
    try:
        res = run_eval(RUNS_DIR / run, max_items=int(n), progress=lambda f, d: progress(f, desc=d))
    except Exception as e:
        raise gr.Error(str(e))
    rows, chart = [], []
    for src in res.get("tuned", res.get("base", {})):
        b = res.get("base", {}).get(src, {}).get("accuracy")
        t = res.get("tuned", {}).get(src, {}).get("accuracy")
        n_ = (res.get("tuned") or res.get("base"))[src]["n"]
        rows.append({"benchmark": src, "questions": n_,
                     "base": f"{b:.1%}" if b is not None else "-", "fine-tuned": f"{t:.1%}" if t is not None else "-",
                     "change": f"{(t - b) * 100:+.1f} pts" if None not in (b, t) else "-"})
        if b is not None:
            chart.append({"benchmark": src, "model": "base", "accuracy": b * 100})
        if t is not None:
            chart.append({"benchmark": src, "model": "fine-tuned", "accuracy": t * 100})
    audit.log(HOME, user, "evaluate.benchmark", run, questions=res["n_items"],
              accuracy=res.get("tuned", {}).get("ALL", {}).get("accuracy"))
    allr = res.get("tuned", {}).get("ALL", {})
    allb = res.get("base", {}).get("ALL", {})
    head = (f"### {allb.get('accuracy', 0):.1%} → {allr.get('accuracy', 0):.1%} overall "
            f"on {res['n_items']} questions ({res['seconds']}s)\nChance level is 25% for 4-option questions, 33% for PubMedQA.")
    return ui_render.eval_html(res), pd.DataFrame(rows), pd.DataFrame(res.get("disagreements", []))


# ----------------------------------------------------------------------------- Chat tab
def load_chat(run, progress=gr.Progress(), request: gr.Request = None):
    user = access.require(HOME, request, "chat")
    if not run:
        raise gr.Error("Choose a finished run.")
    from medtune.serve import ChatSession
    if STATE["chat"]:
        STATE["chat"].close()
    if STATE.get("payer_tr"):                    # one model in GPU memory at a time
        STATE["payer_tr"][1].close()
        STATE["payer_tr"] = None
    progress(0.3, desc="Loading model")
    STATE["chat"], STATE["chat_run"] = ChatSession(RUNS_DIR / run), run
    audit.log(HOME, user, "chat.load", run)
    return f"Loaded **{run}**. Left: original base model · Right: your fine-tuned model.", [], []


def chat(msg, hist_base, hist_tuned, sysprompt, temp, max_tokens, request: gr.Request = None):
    user = access.require(HOME, request, "chat")
    s = STATE["chat"]
    if not s:
        raise gr.Error("Load a run first.")
    if not msg.strip():
        return "", hist_base, hist_tuned
    def text_of(c):  # Gradio 6 may hand content back as a list of parts
        if isinstance(c, list):
            return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        return c if isinstance(c, str) else str(c)

    def ask(hist, use_adapter):
        msgs = ([{"role": "system", "content": sysprompt}] if sysprompt.strip() else []) + \
               [{"role": m["role"], "content": text_of(m["content"])} for m in hist] + \
               [{"role": "user", "content": msg}]
        reply = s.generate(msgs, use_adapter=use_adapter, temperature=temp, max_new_tokens=int(max_tokens))
        return hist + [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]
    audit.log(HOME, user, "chat.message", STATE.get("chat_run", ""), chars=len(msg))   # length only, never the text
    return "", ask(hist_base, False), ask(hist_tuned, True)


# ----------------------------------------------------------------------------- Export tab
def export_adapter(run, request: gr.Request = None):
    user = access.require(HOME, request, "export")
    from medtune.serve import zip_folder
    if not run:
        raise gr.Error("Choose a finished run.")
    out = zip_folder(RUNS_DIR / run / "adapter")
    audit.log(HOME, user, "export.adapter", run)
    return deliver(out)


def make_report(run, owner, users, approval, approved_by, intended_use, out_of_scope, limitations,
                request: gr.Request = None):
    user = access.require(HOME, request, "export")
    from medtune.report import generate
    if not run:
        raise gr.Error("Choose a run.")
    from medtune import workspace as ws
    brand = ws.load_branding(HOME)
    meta = dict(owner=owner or brand["org"], logo=ws.logo_data_uri(HOME, brand), accent=brand["accent"],
                users=users, approval=approval, approved_by=approved_by, intended_use=intended_use,
                out_of_scope=out_of_scope, limitations=limitations)
    path, page = generate(RUNS_DIR / run, HOME, meta)
    audit.log(HOME, user, "export.report_card", run, approval=approval)
    # preview inside the app: isolated in an iframe so the report's styles don't touch the app
    import html as _h
    frame = (f'<iframe srcdoc="{_h.escape(page)}" style="width:100%;height:900px;border:1px solid #DDE3E7;'
             f'border-radius:6px;background:#E9EDF0" title="Report card preview"></iframe>')
    return deliver(path), frame


def export_ollama(run, name, quant, progress=gr.Progress(), request: gr.Request = None):
    user = access.require(HOME, request, "export")
    from medtune.serve import export_to_ollama
    if not run:
        raise gr.Error("Choose a finished run.")
    audit.log(HOME, user, "export.ollama", run, name=name, quant=quant)
    progress(0.1, desc="Merging the adapter into the base model")
    return export_to_ollama(RUNS_DIR / run, slug(name or run).lower(), quant,
                            progress=lambda f, d: progress(f, desc=d))


def export_merged(run, progress=gr.Progress(), request: gr.Request = None):
    user = access.require(HOME, request, "export")
    from medtune.serve import merge_and_save
    if not run:
        raise gr.Error("Choose a finished run.")
    audit.log(HOME, user, "export.merged", run)
    progress(0.2, desc="Merging adapter into base weights")
    out = merge_and_save(RUNS_DIR / run)
    return (f"Saved a standalone model to `{out}`. Load it like any Hugging Face model:\n\n"
            f"```python\nfrom transformers import pipeline\npipe = pipeline('text-generation', model=r'{out}')\n```")


# ----------------------------------------------------------------------------- layout
CSS = """
.gradio-container {max-width: 1180px !important; margin: auto}
#hero h1 {margin-bottom: 0}
.disclaimer {font-size: 0.85em; opacity: 0.8}
"""


def build_ui():
    refresh_runs = lambda: gr.update(choices=list_runs())
    refresh_done = lambda: gr.update(choices=list_runs(only_done=True))

    with gr.Blocks(title="MedTune Studio") as ui:
        header = gr.HTML(device_banner())

        with gr.Tab("Overview"):
            import home_ui
            home = home_ui.build(HOME, list_datasets, device_banner)

        with gr.Tab("Benefit configuration"):
            import payer_ui
            payer = payer_ui.build(STATE, HOME, RUNS_DIR, DATASETS_DIR, slug)
        with gr.Tab("1 · Data"):
            from medtune.recipes import RECIPES
            with gr.Group():
                with gr.Row(equal_height=True):
                    recipe = gr.Dropdown(["Custom (choose everything yourself)"] + list(RECIPES),
                                         value="Custom (choose everything yourself)", scale=3,
                                         label="Start from a solution template")
                    recipe_btn = gr.Button("Apply template", scale=1)
            recipe_md = gr.Markdown(elem_classes="mt-recipe")
            gr.Markdown("**Public medical datasets**: choose how many examples to take from each (0 = skip).")
            counts = []
            with gr.Row():
                for i, (k, d) in enumerate(PUBLIC_DATASETS.items()):
                    with gr.Column(min_width=320):
                        counts.append(gr.Slider(0, 50000, step=500, value=2000 if k in ("medmcqa", "medquad") else 0,
                                                label=d.name, info=f"{d.description} · Licence: {d.license}"))
            gr.Markdown("**Your own domain data** — Q&A pairs, task examples (instruction + input → output), "
                        "conversations, test MCQs, or documents. Open the guide below for examples and templates, "
                        "then use *Check my files* to see exactly how the app reads them before you build.")
            import format_guide
            format_guide.build_guide()
            with gr.Row():
                with gr.Column():
                    files = gr.File(file_count="multiple", file_types=[".csv", ".tsv", ".jsonl", ".json", ".txt", ".md", ".pdf"],
                                    label="Upload files")
                    check_btn = gr.Button("Check my files")
                with gr.Column():
                    weight = gr.Slider(1, 10, step=1, value=3, label="Weight of your data",
                                       info="Repeat your examples N times so a small domain set isn't drowned out")
                    scrub = gr.Checkbox(True, label="Mask obvious identifiers (emails, phones, Aadhaar/SSN-like IDs, MRNs, dates)",
                                        info="Basic pattern masking only, not certified de-identification")
            check_md = gr.Markdown()
            check_df = gr.Dataframe(label="How the model will see your examples", interactive=False, wrap=True,
                                    column_widths=["15%", "11%", "42%", "32%"])
            with gr.Row():
                eval_srcs = gr.CheckboxGroup([(PUBLIC_DATASETS[k].name, k) for k in ("medmcqa", "medqa", "pubmedqa")],
                                             value=["medmcqa", "medqa"], label="Benchmarks to hold out for evaluation")
                eval_n = gr.Slider(50, 1000, step=50, value=200, label="Questions per benchmark")
            sysprompt = gr.Textbox(DEFAULT_SYSTEM_PROMPT, lines=2, label="System prompt baked into every example")
            ds_name = gr.Textbox(value="medical-v1", label="Dataset name")
            build_btn = gr.Button("Build dataset", variant="primary")
            ds_summary = gr.HTML()
            ds_preview = gr.Dataframe(label="First training examples", interactive=False, wrap=True)
            with gr.Accordion("Build log", open=False):
                ds_log = gr.Textbox(show_label=False, lines=8)

        with gr.Tab("2 · Train"):
            with gr.Row():
                dataset = gr.Dropdown(list_datasets(), value=(list_datasets() or [None])[0], label="Dataset",
                                      allow_custom_value=True)
                base_model = gr.Dropdown([(f"{k} — {v}", k) for k, v in BASE_MODELS.items()],
                                         value="Qwen/Qwen2.5-0.5B-Instruct", allow_custom_value=True,
                                         label="Base model (sorted for your GPU; or paste any Hugging Face model ID)")
            import model_ui
            lib_load = model_ui.build(HOME, base_model)
            with gr.Row():
                preset = gr.Radio(list(PRESETS), value="Quick test (~5 min)", label="Preset")
                run_name = gr.Textbox(label="Run name (optional)")
                hf_token = gr.Textbox(type="password", label="Hugging Face token (only for gated models)")
            with gr.Row(equal_height=True):
                rec_btn = gr.Button("Recommend settings for my GPU and data", scale=1)
                fit_md = gr.Markdown(elem_classes="mt-fit")
            rec_md = gr.Markdown()
            with gr.Accordion("Training length and speed", open=False):
                with gr.Row():
                    epochs = gr.Number(1.0, label="Epochs", info="Passes over the training data")
                    max_steps = gr.Number(60, precision=0, label="Max steps", info="-1 = use epochs instead")
                    bs = gr.Slider(1, 32, step=1, value=4, label="Batch size", info="Examples per GPU step")
                    ga = gr.Slider(1, 32, step=1, value=4, label="Gradient accumulation",
                                   info="Steps per update; batch × this = effective batch")
                with gr.Row():
                    seqlen = gr.Slider(256, 8192, step=128, value=512, label="Max sequence length (tokens)",
                                       info="Longer examples are cut")
                    use4 = gr.Checkbox(True, label="4-bit QLoRA (GPU only)", info="Uses ~70% less GPU memory")
                    gckpt = gr.Checkbox(True, label="Gradient checkpointing", info="Less memory, ~25% slower")
                    overlen = gr.Radio([("Cut them (keep the beginning)", "cut"), ("Skip them", "skip")], value="cut",
                                       label="Examples longer than the max length",
                                       info="Cut answers lose their endings; skipping keeps only complete examples")
            with gr.Accordion("Learning rate and optimiser", open=False):
                with gr.Row():
                    lr = gr.Number(2e-4, label="Learning rate", info="1e-4 to 3e-4 is typical for LoRA")
                    sched = gr.Dropdown([("Cosine (recommended)", "cosine"), ("Linear", "linear"),
                                         ("Constant after warm-up", "constant_with_warmup")],
                                        value="cosine", label="Learning-rate schedule")
                    warmup = gr.Slider(0, 0.2, step=0.01, value=0.03, label="Warm-up (fraction of steps)")
                with gr.Row():
                    wd = gr.Slider(0, 0.1, step=0.01, value=0.0, label="Weight decay", info="Mild regularisation")
                    gnorm = gr.Slider(0.1, 5, step=0.1, value=1.0, label="Gradient clipping (max norm)")
                    neft = gr.Slider(0, 15, step=1, value=0, label="NEFTune noise",
                                     info="0 = off; 5 often improves chat answers on small datasets")
            with gr.Accordion("LoRA adapter", open=False):
                with gr.Row():
                    lora_r = gr.Slider(4, 128, step=4, value=16, label="Rank (r)", info="Adapter capacity; 8-32 is typical")
                    lora_alpha = gr.Slider(4, 256, step=4, value=32, label="Alpha", info="Usually 2 × rank")
                    lora_drop = gr.Slider(0, 0.3, step=0.01, value=0.05, label="Dropout")
                with gr.Row():
                    targets = gr.Radio([("All linear layers (recommended)", "all-linear"),
                                        ("Attention only (smaller, faster)", "attention")],
                                       value="all-linear", label="Layers to adapt")
                    dora = gr.Checkbox(False, label="DoRA", info="Often slightly better quality, ~20% slower")
                    rslora = gr.Checkbox(False, label="rsLoRA scaling", info="Helps at rank 64+")
            with gr.Accordion("Validation, stopping and data", open=False):
                with gr.Row():
                    evals = gr.Slider(2, 40, step=1, value=8, label="Validation checks per run")
                    patience = gr.Slider(0, 10, step=1, value=0, label="Early stopping patience",
                                         info="Stop after this many checks without improvement (0 = off)")
                    seed = gr.Number(42, precision=0, label="Random seed", info="Same seed + data = repeatable run")
                    on_prompt = gr.Checkbox(False, label="Also learn the question text",
                                            info="Off: learn answers only (recommended)")
            with gr.Row():
                start_btn = gr.Button("Start training", variant="primary")
                stop_btn = gr.Button("Stop (saves a checkpoint)", variant="stop")
                resume_btn = gr.Button("Resume selected run")
            with gr.Row():
                watch = gr.Dropdown(list_runs(), value=(list_runs() or [None])[0], label="Watching run",
                                    allow_custom_value=True)
                refresh_btn = gr.Button("↻", scale=0, min_width=50)
            train_msg = gr.Markdown()
            with gr.Tabs():
                with gr.Tab("Monitor"):
                    status = gr.HTML(ui_render.monitor_html(None))
                with gr.Tab("3D view") as tab3d:
                    view3d = gr.HTML('<div class="mt-empty">Opening the 3D view…</div>')
            data3d = gr.Textbox(elem_id="mt3d-data", show_label=False, container=False, lines=1)
            with gr.Accordion("Technical log", open=False):
                log_tail = gr.Textbox(show_label=False, lines=10)
            timer = gr.Timer(2.0)

        with gr.Tab("3 · Evaluate"):
            gr.Markdown("Multiple-choice accuracy on held-out benchmark questions (plus your own MCQ file, if uploaded), "
                        "base model vs your fine-tuned model.")
            with gr.Row():
                ev_run = gr.Dropdown(list_runs(True), label="Run", allow_custom_value=True)
                ev_refresh = gr.Button("↻", scale=0, min_width=50)
                ev_n = gr.Slider(20, 3000, step=20, value=400, label="Max questions")
            ev_btn = gr.Button("Run evaluation", variant="primary")
            ev_head = gr.HTML()
            with gr.Accordion("Exact numbers", open=False):
                ev_table = gr.Dataframe(interactive=False)
            ev_dis = gr.Dataframe(label="Questions where the two models disagree", interactive=False, wrap=True)

        with gr.Tab("4 · Chat"):
            with gr.Row():
                ch_run = gr.Dropdown(list_runs(True), label="Run", allow_custom_value=True)
                ch_refresh = gr.Button("↻", scale=0, min_width=50)
                ch_load = gr.Button("Load model", variant="primary")
            ch_status = gr.Markdown()
            with gr.Row():
                bot_base = gr.Chatbot(label="Base model", height=420)
                bot_tuned = gr.Chatbot(label="Fine-tuned model", height=420)
            msg = gr.Textbox(placeholder="Ask a question from your domain…", label="Message")
            with gr.Accordion("Generation settings", open=False):
                ch_sys = gr.Textbox(DEFAULT_SYSTEM_PROMPT, label="System prompt", lines=2)
                temp = gr.Slider(0, 1.2, value=0.3, step=0.05, label="Temperature")
                max_tok = gr.Slider(32, 1024, value=384, step=32, label="Max new tokens")
            clear = gr.Button("Clear")

        with gr.Tab("5 · Review"):
            import review_ui
            review_load = review_ui.build(STATE, HOME, RUNS_DIR, DATASETS_DIR, list_runs, slug)

        with gr.Tab("6 · Export & report card"):
            with gr.Row():
                ex_run = gr.Dropdown(list_runs(True), label="Run", allow_custom_value=True)
                ex_refresh = gr.Button("↻", scale=0, min_width=50)
            gr.Markdown("**Model report card**: a printable summary of how this model was made, how it scored, what "
                        "clinicians found, and what still needs attention. Bring it to the committee that approves use.")
            with gr.Row():
                rc_owner = gr.Textbox(label="Owner (team or organisation)")
                rc_users = gr.Textbox(label="Intended users", value="Clinicians and clinical staff")
                rc_approval = gr.Dropdown(["Research only", "Internal pilot", "Approved for clinical use"],
                                          value="Research only", label="Approval status")
                rc_by = gr.Textbox(label="Approved by (name, role)")
            with gr.Row():
                rc_use = gr.Textbox(lines=3, label="Intended use",
                                    value="Draft answers to staff questions about our clinic's protocols, for review "
                                          "by a clinician before use.")
                rc_out = gr.Textbox(lines=3, label="Out of scope",
                                    value="Diagnosis or treatment decisions without clinician review. Direct use by "
                                          "patients. Emergencies.")
            rc_lim = gr.Textbox(lines=2, label="Additional limitations (one per line, optional)")
            rc_btn = gr.Button("Generate report card", variant="primary")
            rc_file = gr.File(label="Report card (open in a browser, then Print → Save as PDF)")
            rc_view = gr.HTML()
            gr.Markdown("---\n**Export the model** to use it outside MedTune Studio.")
            with gr.Row():
                ex_adapter = gr.Button("Download LoRA adapter (small, .zip)")
                ex_merge = gr.Button("Merge into a standalone model")
            ex_file = gr.File(label="Adapter")
            ex_msg = gr.Markdown()
            with gr.Group():
                with gr.Row(equal_height=True):
                    ol_name = gr.Textbox(label="Ollama model name", placeholder="clinic-assistant")
                    ol_q = gr.Dropdown([("q4_K_M: small and fast (recommended)", "q4_K_M"),
                                        ("q5_K_M: a little more accurate", "q5_K_M"), ("q8_0: near full quality", "q8_0"),
                                        ("No quantization (full size)", "none")], value="q4_K_M", label="Size / quality")
                    ol_btn = gr.Button("Export to Ollama", variant="primary")
            ol_msg = gr.Markdown()
            gr.Markdown("To serve the merged model: `vllm serve <folder>`, or convert to GGUF with llama.cpp "
                        "for Ollama / LM Studio. See README.")

        with gr.Tab("7 · Clinical NLP"):
            import nlp_ui
            nlp_load = nlp_ui.build(STATE, poll_run, slug, HOME, list_runs, resume_run)

        gr.Markdown("Research and prototyping tool. A model trained here is not a medical device and must not be "
                    "used for diagnosis or treatment without clinical validation and regulatory review.",
                    elem_classes="disclaimer")

        # wiring
        build_btn.click(do_build, [ds_name, sysprompt, scrub, weight, eval_n, eval_srcs, files, *counts],
                        [ds_log, ds_summary, ds_preview, dataset])
        check_btn.click(format_guide.check_files, [files, sysprompt], [check_md, check_df])
        preset.change(apply_preset, preset, [epochs, max_steps, seqlen])
        start_btn.click(start_training, [dataset, base_model, hf_token, run_name, use4, lora_r, lora_alpha, lr,
                                         epochs, max_steps, bs, ga, seqlen, gckpt, sched, warmup, wd, gnorm, neft,
                                         lora_drop, targets, dora, rslora, evals, patience, seed, on_prompt, overlen],
                        [train_msg, watch])
        fit_inputs = [base_model, use4, bs, seqlen, lora_r, gckpt]
        for comp in fit_inputs:
            comp.change(fit_check, fit_inputs, fit_md)
        rec_btn.click(recommend_settings, [base_model, dataset],
                      [use4, bs, ga, seqlen, epochs, max_steps, lr, lora_r, lora_alpha, patience, rec_md, fit_md])
        stop_btn.click(stop_training, watch, train_msg)
        def resume_main(r, request: gr.Request = None):
            user = access.require(HOME, request, "train")
            msg = resume_run(RUNS_DIR, r, "medtune.train")
            audit.log(HOME, user, "train.resume", r)
            return msg
        resume_btn.click(resume_main, watch, train_msg)
        refresh_btn.click(refresh_runs, None, watch)
        timer.tick(poll, watch, [status, log_tail, data3d])
        watch.change(poll, watch, [status, log_tail, data3d])
        import viz3d
        tab3d.select(lambda: viz3d.iframe_html(), None, view3d)
        for btn, dd in ((ev_refresh, ev_run), (ch_refresh, ch_run), (ex_refresh, ex_run)):
            btn.click(refresh_done, None, dd)
        ev_btn.click(do_eval, [ev_run, ev_n], [ev_head, ev_table, ev_dis])
        ch_load.click(load_chat, ch_run, [ch_status, bot_base, bot_tuned])
        msg.submit(chat, [msg, bot_base, bot_tuned, ch_sys, temp, max_tok], [msg, bot_base, bot_tuned])
        clear.click(lambda: ([], []), None, [bot_base, bot_tuned])
        ex_adapter.click(export_adapter, ex_run, ex_file)
        ex_merge.click(export_merged, ex_run, ex_msg)
        rc_btn.click(make_report, [ex_run, rc_owner, rc_users, rc_approval, rc_by, rc_use, rc_out, rc_lim],
                     [rc_file, rc_view])
        # refresh lists when the page is (re)opened, so new datasets/runs always show up
        ui.load(lambda: (gr.update(choices=list_datasets()), gr.update(choices=list_runs()),
                         *(gr.update(choices=list_runs(True)) for _ in range(3))),
                None, [dataset, watch, ev_run, ch_run, ex_run])
        ui.load(*nlp_load)
        ui.load(*payer["load"])
        payer["dataset_built"].then(lambda: gr.update(choices=list_datasets()), None, dataset)
        ui.load(*review_load)
        ui.load(*lib_load)

        def apply_recipe(name):
            if name not in RECIPES:
                return (*[gr.update()] * len(counts), gr.update(), gr.update(), gr.update(), gr.update(),
                        "Choose datasets and settings yourself below.")
            r = RECIPES[name]
            vals = [r["public"].get(k, 0) for k in PUBLIC_DATASETS]
            from medtune import catalog
            cat = catalog.load(HOME)
            row = next((m for m in cat["models"] if m["id"] == r["model"]), None)
            model, why = r["model"], "already selected in 2 · Train"
            if row and row["fit"] == "no" and cat.get("best"):
                model, why = cat["best"], f"the suggested {r['model']} is too large for your GPU, so the best pick that fits is selected in 2 · Train"
            md = (f"**{name}**: {r['summary']}\n\n**Add your own data:** {r['yours']}\n\n"
                  f"Base model: `{model}` ({why}).")
            return (*vals, r["evals"], r["system"], slug(name.lower())[:40], model, md)
        recipe_btn.click(apply_recipe, recipe, [*counts, eval_srcs, sysprompt, ds_name, base_model, recipe_md])

        save_fn, save_in, save_out = home["save"]
        home["save_btn"].click(save_fn, save_in, [header, save_out])
        ui.load(lambda: (device_banner(), *home["render"](None)), None,
                [header, home["journey"], home["board"], home["pick"]])
        ol_btn.click(export_ollama, [ex_run, ol_name, ol_q], ol_msg)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link (Colab)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MEDTUNE_PORT", 7860)))
    ap.add_argument("--host", default=os.environ.get("MEDTUNE_HOST", "127.0.0.1"),
                    help="use 0.0.0.0 to let other computers on your network open the app (turn on login first)")
    ap.add_argument("--ssl-cert", default=os.environ.get("MEDTUNE_SSL_CERT"),
                    help="serve HTTPS with this certificate (PEM), e.g. on a cloud server without a proxy")
    ap.add_argument("--ssl-key", default=os.environ.get("MEDTUNE_SSL_KEY"), help="the certificate's private key (PEM)")
    a = ap.parse_args()
    if bool(a.ssl_cert) != bool(a.ssl_key):
        sys.exit("Give both --ssl-cert and --ssl-key (or neither).")
    from medtune import workspace as ws
    from medtune import catalog
    if os.environ.get("MEDTUNE_OFFLINE") != "1":
        catalog.auto_sync_in_background(HOME)   # check the GPU and refresh the model list from Hugging Face
    if not ws.list_users(HOME) and os.environ.get("MEDTUNE_ADMIN_USER") and os.environ.get("MEDTUNE_ADMIN_PASSWORD"):
        ws.add_user(HOME, os.environ["MEDTUNE_ADMIN_USER"], os.environ["MEDTUNE_ADMIN_PASSWORD"], "admin")
        audit.log(HOME, "system", "user.add", os.environ["MEDTUNE_ADMIN_USER"], role="admin", via="environment")
        print(f"Created admin user '{os.environ['MEDTUNE_ADMIN_USER']}' from the environment. Change its password "
              "by removing and re-adding it once you are signed in, and remove MEDTUNE_ADMIN_PASSWORD.")
    if os.environ.get("MEDTUNE_REQUIRE_LOGIN") == "1" and not ws.list_users(HOME):
        sys.exit("MEDTUNE_REQUIRE_LOGIN=1 but no users exist. Set MEDTUNE_ADMIN_USER and MEDTUNE_ADMIN_PASSWORD "
                 "for the first start, then remove the password variable.")
    auth = None
    if ws.list_users(HOME):
        def auth(u, p):                          # reads users.json live, so new users work at once
            ok = ws.check_login(HOME, u, p)
            audit.log(HOME, u, "login" if ok else "login.failed")
            return ok
        print(f"Login required ({len(ws.list_users(HOME))} user(s)).")
    elif a.share or a.host not in ("127.0.0.1", "localhost"):
        if os.environ.get("MEDTUNE_ALLOW_OPEN") != "1" and not a.share:
            sys.exit("Refusing to listen on {} without login: anyone who finds the address could use the app and its "
                     "data. Add an admin first (python -m medtune.users add NAME --role admin), or set "
                     "MEDTUNE_ALLOW_OPEN=1 for a throwaway demo with no real data.".format(a.host))
        print("WARNING: the app is reachable by others but login is off. Add a user in Overview → Branding and "
              "access, then restart. Never use real patient data without login.")
    if a.host not in ("127.0.0.1", "localhost") and not a.ssl_cert and os.environ.get("MEDTUNE_BEHIND_PROXY") != "1":
        print("WARNING: serving plain HTTP to other machines: passwords and documents travel unencrypted. Use "
              "--ssl-cert/--ssl-key, or put an HTTPS proxy in front and set MEDTUNE_BEHIND_PROXY=1.")
    tls = dict(ssl_certfile=a.ssl_cert, ssl_keyfile=a.ssl_key, ssl_verify=False) if a.ssl_cert else {}
    build_ui().queue().launch(server_name=a.host, server_port=a.port, share=a.share, auth=auth,
                              auth_message="Sign in to MedTune Studio",
                              theme=ui_render.theme(), css=CSS + ui_render.CSS, **tls)
