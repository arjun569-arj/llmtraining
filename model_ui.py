"""Model library in the Train tab: GPU-ranked recommendations (auto-synced), Hub search and download."""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

import ui_render
from medtune import catalog

ICON = {"fits": "🟢", "tight": "🟠", "no": "🔴", "unknown": "⚪"}
DETECTED = "This computer (detected)"


def dropdown_choices(cat: dict) -> list[tuple[str, str]]:
    """Base-model dropdown: models that can train here first, labelled with the fit verdict."""
    rows = [m for m in cat["models"] if m["fit"] != "no"] + [m for m in cat["models"] if m["fit"] == "no"][:3]
    out = []
    for m in rows:
        star = " ★ best pick" if m["id"] == cat.get("best") else ""
        size = f"{m['params']:.1f}B" if m.get("params") else "?"
        out.append((f"{ICON[m['fit']]} {m['id']}, {size}, {m['label'].lower()}{star}", m["id"]))
    return out


def build(HOME: Path, base_model: gr.Dropdown):
    state = {"search": []}

    def token(t):
        t = (t or "").strip() or os.environ.get("HF_TOKEN") or None
        if t:
            os.environ["HF_TOKEN"] = t
        return t

    def show(cat, which, plan=None):
        rows, best, planned = catalog.rerank(cat, None if plan == DETECTED else plan)
        rows = rows if which == "All models" else [m for m in rows if m["fit"] in ("fits", "tight")]
        head = ui_render.library_head(cat) if not planned else (
            f'<div class="mt-libhead">Planning view for <b>{planned}</b>: what you could fine-tune on that GPU with '
            f'4-bit training.' + (f" Best pick: <b>{best}</b>." if best else "") + "</div>")
        return (head, ui_render.model_table(rows, best),
                gr.update(choices=[m["id"] for m in rows], value=best if any(m["id"] == best for m in rows) else None),
                gr.update(choices=dropdown_choices(cat)))

    def refresh(which, plan=None):
        return show(catalog.load(HOME), which, plan)

    def sync_now(which, tok, plan=None, progress=gr.Progress()):
        progress(0.3, desc="Checking the GPU and asking Hugging Face for current models")
        cat = catalog.sync(HOME, online=True, token=token(tok))
        if cat.get("hub_error"):
            gr.Warning("Couldn't reach Hugging Face, so the built-in list is shown. Check the internet connection.")
        return show(cat, which, plan)

    def do_search(q, tok):
        if not (q or "").strip():
            raise gr.Error("Type part of a model name, for example: qwen3, llama 3.2, phi-4, medical.")
        try:
            rows = catalog.search(q, token=token(tok))
        except Exception as e:
            raise gr.Error(f"Search failed: {str(e)[:200]}. Check the internet connection.")
        state["search"] = rows
        usable = [r["id"] for r in rows if r["usable"]]
        return (ui_render.model_table(rows, show_problem=True),
                gr.update(choices=usable, value=usable[0] if usable else None),
                f"{len(rows)} results, {len(usable)} usable for training." if rows else "No models found.")

    def downloaded():
        have = catalog.downloaded_models()
        cat = catalog.load(HOME)
        info = {m["id"]: m for m in cat["models"]}
        rows = []
        for mid, gb in sorted(have.items()):
            m = info.get(mid) or {"id": mid, "params": None, "fit": "unknown", "label": "Not in the catalog"}
            if m["fit"] == "unknown" and m.get("params") is None:
                m = {**m, **catalog.fit_for(None)}
            rows.append({**m, "id": mid, "note": f"{gb:.1f} GB on disk", "downloaded": True})
        return (ui_render.model_table(rows) if rows else
                '<div class="mt-empty">Nothing downloaded yet. Models download automatically the first time you '
                'train with them, or use the Download button.</div>',
                gr.update(choices=list(sorted(have)), value=None))

    def do_download(mid, tok, progress=gr.Progress()):
        if not mid:
            raise gr.Error("Pick a model first.")
        progress(0.01, desc=f"Starting download of {mid}")
        try:
            path = catalog.download(mid, token=token(tok), progress=lambda f, d: progress(f, desc=d))
        except Exception as e:
            raise gr.Error(str(e))
        return f"**{mid}** is downloaded and ready (stored in `{path}`). Click **Use for training** to select it."

    def use(mid):
        if not mid:
            raise gr.Error("Pick a model first.")
        cat = catalog.load(HOME)
        choices = dropdown_choices(cat)
        row = next((m for m in cat["models"] if m["id"] == mid), None)
        if mid not in [v for _, v in choices]:
            choices = [(f"{mid} (chosen in the model library)", mid)] + choices
        msg = f"Selected **{mid}** as the base model below."
        if row and row["fit"] == "no":
            msg += (f" Note: it is too large for this computer ({row['label'].lower()}), so train it on a bigger GPU "
                    "(for example on a server or in the cloud).")
        return gr.update(choices=choices, value=mid), msg

    with gr.Accordion("Model library: recommended for your GPU, search and download", open=False) as acc:
        with gr.Row(equal_height=True):
            tok = gr.Textbox(type="password", label="Hugging Face token (optional; needed for gated models)", scale=3)
            sync_btn = gr.Button("Sync now", scale=1)
        with gr.Tabs():
            with gr.Tab("Recommended for your GPU"):
                head = gr.HTML()
                with gr.Row():
                    which = gr.Radio(["Fits my GPU", "All models"], value="Fits my GPU", show_label=False, scale=2)
                    plan = gr.Dropdown([DETECTED] + list(catalog.GPU_PRESETS), value=DETECTED, scale=2,
                                       label="Plan for a different GPU")
                table = gr.HTML()
                with gr.Row(equal_height=True):
                    pick = gr.Dropdown([], label="Model", allow_custom_value=True, scale=3)
                    use_btn = gr.Button("Use for training", variant="primary", scale=1)
                    dl_btn = gr.Button("Download now", scale=1)
            with gr.Tab("Search Hugging Face"):
                with gr.Row(equal_height=True):
                    q = gr.Textbox(label="Search", placeholder="qwen3, llama 3.2, phi-4, medgemma, medical…", scale=3)
                    q_btn = gr.Button("Search", scale=1)
                q_msg = gr.Markdown()
                q_table = gr.HTML()
                with gr.Row(equal_height=True):
                    q_pick = gr.Dropdown([], label="Model", allow_custom_value=True, scale=3)
                    q_use = gr.Button("Use for training", variant="primary", scale=1)
                    q_dl = gr.Button("Download now", scale=1)
            with gr.Tab("Downloaded"):
                d_table = gr.HTML()
                with gr.Row(equal_height=True):
                    d_pick = gr.Dropdown([], label="Model", allow_custom_value=True, scale=3)
                    d_use = gr.Button("Use for training", variant="primary", scale=1)
                    d_refresh = gr.Button("↻ Refresh", scale=1)
        lib_msg = gr.Markdown()

    which.change(refresh, [which, plan], [head, table, pick, base_model])
    plan.change(refresh, [which, plan], [head, table, pick, base_model])
    sync_btn.click(sync_now, [which, tok, plan], [head, table, pick, base_model])
    use_btn.click(use, pick, [base_model, lib_msg])
    dl_btn.click(do_download, [pick, tok], lib_msg).then(refresh, [which, plan], [head, table, pick, base_model])
    q_btn.click(do_search, [q, tok], [q_table, q_pick, q_msg])
    q.submit(do_search, [q, tok], [q_table, q_pick, q_msg])
    q_use.click(use, q_pick, [base_model, lib_msg])
    q_dl.click(do_download, [q_pick, tok], lib_msg)
    d_refresh.click(downloaded, None, [d_table, d_pick])
    d_use.click(use, d_pick, [base_model, lib_msg])
    return (lambda: (*refresh("Fits my GPU"), *downloaded()), None, [head, table, pick, base_model, d_table, d_pick])
