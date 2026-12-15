"""Visual components rendered as HTML: theme, training monitor (ECG strip), evaluation and dataset summaries."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

import gradio as gr

# ----------------------------------------------------------------------------- theme
def theme():
    teal = gr.themes.Color(c50="#EAF5F4", c100="#CFE9E7", c200="#A3D5D1", c300="#6FBBB6", c400="#3E9D98",
                           c500="#0F7C78", c600="#0C6966", c700="#0A5552", c800="#08423F", c900="#06302E",
                           c950="#041F1E")
    return gr.themes.Base(
        primary_hue=teal, secondary_hue="slate", neutral_hue="slate",
        font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_sm,
    ).set(
        body_background_fill="#F5F7F8", body_background_fill_dark="#10171D",
        block_background_fill="#FFFFFF", block_background_fill_dark="#18212A",
        block_border_color="#DDE3E7", block_border_color_dark="#2A3642",
        block_label_text_weight="600", block_title_text_weight="600",
        button_primary_background_fill="#0F7C78", button_primary_background_fill_hover="#0C6966",
        button_primary_text_color="#FFFFFF",
        button_cancel_background_fill="#FFFFFF", button_cancel_border_color="#B4233C",
        button_cancel_text_color="#B4233C",
    )


CSS = """
:root { --ink:#1B2A3A; --ink-soft:#5A6B7B; --teal:#0F7C78; --crimson:#B4233C; --ok:#2E7D4F;
        --paper:#FFF8F8; --grid-minor:#F7DDE0; --grid-major:#EDB9BF; --trace:#1B2A3A; --val:#0F7C78;
        --rule:#DDE3E7; --chip:#EEF2F4; }
.dark { --ink:#E6EDF3; --ink-soft:#9AAAB8; --paper:#141C24; --grid-minor:#222D38; --grid-major:#33414F;
        --trace:#E6EDF3; --val:#4FD1C5; --rule:#2A3642; --chip:#22303C; --crimson:#F0657D; --ok:#5CC98A; }
.gradio-container { max-width: 1180px !important; margin: auto; font-variant-numeric: tabular-nums; }

/* header */
.mt-head { display:flex; align-items:flex-end; justify-content:space-between; gap:16px; flex-wrap:wrap;
           padding: 6px 0 14px; border-bottom: 2px solid var(--ink); margin-bottom: 4px; }
.mt-head h1 { margin:0; font-size: 30px; line-height:1.1; font-weight: 800; letter-spacing:-0.02em; color:var(--ink); }
.mt-head p { margin:4px 0 0; color: var(--ink-soft); font-size: 15px; max-width: 62ch; }
.mt-hw { font-size: 13px; color: var(--ink); background: var(--chip); padding: 6px 10px; border-radius: 4px; }
.mt-hw.warn { background: #FDECEE; color: #8A1C2F; border: 1px solid #F3B9C2; }
.dark .mt-hw.warn { background:#3A1820; color:#F7B3BF; border-color:#6B2B39; }
.mt-hw b { font-weight: 700; }

/* training monitor */
.mt-mon { border: 1px solid var(--rule); border-radius: 6px; background: var(--paper); padding: 16px 18px 14px; color: var(--ink); }
.mt-top { display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; }
.mt-run { font-size: 18px; font-weight: 700; }
.mt-pill { display:inline-block; font-size:12px; font-weight:700; padding:2px 9px; border-radius: 999px; margin-left:8px;
           vertical-align: 2px; border:1px solid currentColor; }
.mt-pill.training, .mt-pill.evaluating { color: var(--val); }
.mt-pill.done { color: var(--ok); }
.mt-pill.error { color: var(--crimson); }
.mt-pill.loading, .mt-pill.starting { color: var(--ink-soft); }
.mt-pill.stopped, .mt-pill.interrupted { color: #9A5B00; } .dark .mt-pill.stopped, .dark .mt-pill.interrupted { color:#F0B35A; }
.mt-note.pause { border-color: #C98A1B; background: rgba(201,138,27,.09); }
.mt-when { font-size: 14px; color: var(--ink-soft); }
.mt-when b { color: var(--ink); font-weight: 700; }
.mt-bar { height: 6px; background: var(--grid-minor); border-radius: 3px; margin: 10px 0 12px; overflow: hidden; }
.mt-bar > i { display:block; height:100%; background: var(--val); border-radius: 3px; transition: width .6s ease; }
.mt-strip { width:100%; height:auto; display:block; }
.mt-strip text { font-size: 11px; fill: var(--ink-soft); font-family: inherit; }
.mt-vitals { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0; margin-top: 10px;
             border-top: 1px solid var(--grid-major); }
.mt-vital { padding: 10px 12px 2px 0; }
.mt-vital .k { font-size: 12.5px; color: var(--ink-soft); }
.mt-vital .v { font-size: 22px; font-weight: 700; line-height: 1.25; }
.mt-vital .s { font-size: 12.5px; color: var(--ink-soft); }
.mt-vital .s.good { color: var(--ok); } .mt-vital .s.bad { color: var(--crimson); }
.mt-note { margin-top: 12px; padding: 10px 12px; border-left: 3px solid var(--crimson); background: rgba(180,35,60,.06);
           font-size: 14px; }
.mt-note.info { border-color: var(--val); background: rgba(15,124,120,.07); }
.mt-empty { padding: 28px 0; text-align:center; color: var(--ink-soft); }
@keyframes mt-beat { 0%,100% { r: 3.5; opacity: 1 } 50% { r: 6; opacity: .45 } }
.mt-live { animation: mt-beat 1.4s ease-in-out infinite; }
@media (prefers-reduced-motion: reduce) { .mt-live { animation: none } .mt-bar > i { transition: none } }

/* comparison (evaluate) */
.mt-cmp { color: var(--ink); }
.mt-cmp h3 { font-size: 19px; font-weight: 700; margin: 0 0 4px; line-height:1.35; max-width: 70ch; }
.mt-cmp .sub { color: var(--ink-soft); font-size: 14px; margin-bottom: 14px; }
.mt-row { display:grid; grid-template-columns: 210px 1fr 110px; gap: 12px; align-items:center; padding: 9px 0;
          border-top: 1px solid var(--rule); }
.mt-row .name { font-weight: 600; font-size: 14px; } .mt-row .name small { display:block; font-weight:400; color:var(--ink-soft); }
.mt-bars { display:flex; flex-direction:column; gap: 4px; }
.mt-b { display:flex; align-items:center; gap:8px; font-size: 13px; }
.mt-b > i { height: 12px; border-radius: 2px; display:block; min-width: 2px; }
.mt-b.base > i { background: #B8C4CE; } .dark .mt-b.base > i { background:#4A5A69; }
.mt-b.tuned > i { background: var(--val); }
.mt-b span { color: var(--ink-soft); white-space:nowrap; } .mt-b.tuned span { color: var(--ink); font-weight:600; }
.mt-delta { font-weight: 700; font-size: 15px; text-align:right; padding-right: 6px; white-space: nowrap; }
.mt-delta.up { color: var(--ok); } .mt-delta.down { color: var(--crimson); } .mt-delta.flat { color: var(--ink-soft); }
.mt-legend { font-size: 13px; color: var(--ink-soft); margin-top: 8px; }
.mt-legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin: 0 5px 0 12px; vertical-align:-1px; }

/* dataset composition */
.mt-ds h3 { font-size: 18px; font-weight:700; margin: 0 0 2px; color: var(--ink); }
.mt-ds .sub { color: var(--ink-soft); font-size: 14px; margin-bottom: 10px; }
.mt-comp { display:flex; height: 14px; border-radius: 3px; overflow:hidden; background: var(--chip); }
.mt-comp i { display:block; height:100%; }
.mt-keys { display:flex; flex-wrap:wrap; gap: 6px 16px; margin-top: 8px; font-size: 13px; color: var(--ink); }
.mt-keys i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }

@media (max-width: 640px) {
  .mt-row { grid-template-columns: 1fr 70px; } .mt-row .mt-bars { grid-column: 1 / -1; grid-row: 2; }
  .mt-head h1 { font-size: 24px; }
}
.disclaimer { font-size: 13px; color: var(--ink-soft); }
"""

SOURCE_COLORS = ["#0F7C78", "#1B2A3A", "#6FA8DC", "#C9A227", "#8E6BB5", "#D8737F", "#5B8C5A", "#9AAAB8"]


def header_html(dev: dict, cpu_torch_with_gpu: str | None = None, brand: dict | None = None,
                logo_uri: str | None = None) -> str:
    if cpu_torch_with_gpu:
        hw = f'<div class="mt-hw warn">{cpu_torch_with_gpu}</div>'
    elif dev["device"] == "cuda":
        hw = f'<div class="mt-hw">Training on <b>{html.escape(dev["name"])}</b>, {dev["vram_gb"]} GB</div>'
    elif dev["device"] == "mps":
        hw = '<div class="mt-hw">Training on <b>Apple Silicon</b>. Small models only.</div>'
    else:
        hw = ('<div class="mt-hw warn">No GPU found: training runs on the CPU, fine only for the quick test '
              'with the 0.5B model.</div>')
    brand = brand or {}
    accent = brand.get("accent") or "#0F7C78"
    style = ""
    if accent.lower() != "#0f7c78":
        # re-colour the app with the organisation's accent (buttons, progress, chart traces)
        style = (f"<style>:root, .dark, .gradio-container {{ --val:{accent}; --teal:{accent}; "
                 f"--button-primary-background-fill:{accent}; --button-primary-background-fill-hover:{accent}; "
                 f"--button-primary-border-color:{accent}; --color-accent:{accent}; --slider-color:{accent}; "
                 f"--checkbox-background-color-selected:{accent}; --checkbox-border-color-selected:{accent}; }}</style>")
    logo = f'<img class="mt-logo" src="{logo_uri}" alt="{html.escape(brand.get("org", ""))} logo">' if logo_uri else ""
    sub = (f"Healthcare AI workspace for {html.escape(brand['org'])}. Teach an open model your clinical and payer "
           f"work, then check that it actually got better.") if brand.get("org") else \
        "Teach an open model your clinical and payer work, then check that it actually got better."
    return (f'{style}<div class="mt-head"><div class="mt-brand">{logo}<div><h1>MedTune Studio</h1><p>{sub}</p></div></div>'
            f'{hw}</div>')


# ----------------------------------------------------------------------------- training monitor
ERROR_HINTS = [
    (("out of memory", "cuda oom", "outofmemory"),
     "The GPU ran out of memory. Lower the batch size or max sequence length, keep 4-bit QLoRA on, or pick a smaller model."),
    (("gated", "401", "403", "access to model", "restricted"),
     "This model is gated. Accept its licence on its Hugging Face page and paste a read token in the Train tab."),
    (("connection", "max retries", "offline", "name resolution", "timed out"),
     "Could not reach Hugging Face. Check the internet connection or proxy, then start the run again."),
    (("no training data", "build a dataset", "no ner training data", "no text to pretrain"),
     "There is no training data. Build a dataset in the Data tab (or upload files) and try again."),
    (("bitsandbytes",),
     "4-bit training is unavailable. Turn off 4-bit QLoRA in Advanced settings, or reinstall with setup_windows.bat."),
]


def _fmt_dur(sec) -> str:
    if sec is None:
        return "—"
    sec = int(sec)
    if sec < 90:
        return f"{sec} s"
    if sec < 3600:
        return f"{round(sec / 60)} min"
    return f"{sec // 3600} h {round(sec % 3600 / 60)} min"


def _fmt_num(x, digits=3):
    if x is None:
        return "—"
    if abs(x) < 1e-3 and x != 0:
        return f"{x:.1e}"
    return f"{x:.{digits}g}"


def _strip_svg(train_pts, val_pts, live: bool) -> str:
    W, H, L, B, T, R = 960, 230, 46, 24, 10, 26
    pw, ph = W - L - R, H - T - B
    grid = (f'<defs><pattern id="mtg1" width="10" height="10" patternUnits="userSpaceOnUse">'
            f'<path d="M10 0H0V10" fill="none" stroke="var(--grid-minor)" stroke-width="1"/></pattern>'
            f'<pattern id="mtg5" width="50" height="50" patternUnits="userSpaceOnUse">'
            f'<rect width="50" height="50" fill="url(#mtg1)"/>'
            f'<path d="M50 0H0V50" fill="none" stroke="var(--grid-major)" stroke-width="1.2"/></pattern></defs>'
            f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="url(#mtg5)"/>')
    if not train_pts and not val_pts:
        return (f'<svg class="mt-strip" viewBox="0 0 {W} {H}" role="img" aria-label="Loss chart, waiting for data">{grid}'
                f'<text x="{L + pw / 2}" y="{T + ph / 2}" text-anchor="middle" style="font-size:14px">'
                f'Waiting for the first loss reading…</text></svg>')
    pts = train_pts + val_pts
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = min(xs), max(max(xs), min(xs) + 1)
    y0, y1 = min(ys), max(ys)
    pad = (y1 - y0) * 0.08 or 0.1
    y0, y1 = y0 - pad, y1 + pad
    sx = lambda x: L + (x - x0) / (x1 - x0) * pw
    sy = lambda y: T + (1 - (y - y0) / (y1 - y0)) * ph
    out = [f'<svg class="mt-strip" viewBox="0 0 {W} {H}" role="img" aria-label="Training and validation loss over steps">', grid]
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        out.append(f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    for i in range(6):
        v = x0 + (x1 - x0) * i / 5
        out.append(f'<text x="{sx(v):.1f}" y="{H - 6}" text-anchor="middle">{int(round(v))}</text>')
    if train_pts:
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in train_pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="var(--trace)" stroke-width="1.8" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        lx, ly = train_pts[-1]
        cls = ' class="mt-live"' if live else ""
        out.append(f'<circle{cls} cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="3.5" fill="var(--trace)"/>')
    if val_pts:
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in val_pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="var(--val)" stroke-width="2" stroke-dasharray="5 4"/>')
        out += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="var(--val)"/>' for x, y in val_pts]
    out.append(f'<line x1="{L + 10}" y1="{T + 13}" x2="{L + 30}" y2="{T + 13}" stroke="var(--trace)" stroke-width="2"/>'
               f'<text x="{L + 36}" y="{T + 17}" style="fill:var(--ink);font-weight:600">Training loss</text>')
    if val_pts:
        out.append(f'<line x1="{L + 140}" y1="{T + 13}" x2="{L + 160}" y2="{T + 13}" stroke="var(--val)" '
                   f'stroke-width="2" stroke-dasharray="5 4"/>'
                   f'<text x="{L + 166}" y="{T + 17}" style="fill:var(--ink);font-weight:600">Validation loss</text>')
    out.append("</svg>")
    return "".join(out)


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def monitor_html(run_dir: Path, crashed: bool = False, alive: bool = False) -> str:
    """The training monitor for an LLM or NLP run folder."""
    if not run_dir or not run_dir.exists():
        return ('<div class="mt-mon"><div class="mt-empty">No run selected. Start a run above, '
                'or pick an earlier one to see how it went.</div></div>')
    from medtune.train import read_status
    st = read_status(run_dir) or {"state": "starting"}
    events = _read_jsonl(run_dir / "log.jsonl")
    ckpts = sorted(int(p.name.split("-")[-1]) for p in (run_dir / "checkpoints").glob("checkpoint-*")
                   if p.name.split("-")[-1].isdigit()) if (run_dir / "checkpoints").exists() else []
    state = st.get("state", "starting")
    # a run whose process died (crash, closed window, power cut, sleep) is shown as interrupted
    stale = time.time() - st.get("updated", time.time()) > 600
    if state in ("starting", "loading", "training", "evaluating") and not alive and (crashed or stale):
        state = "interrupted"
    st = {**st, "state": state}
    label = {"starting": "Starting", "loading": "Preparing", "training": "Training", "evaluating": "Evaluating",
             "done": "Finished", "error": "Failed", "stopped": "Stopped", "interrupted": "Interrupted"}.get(state, state.title())

    train_d, val_d, lrs, setup, times = {}, {}, [], {}, []
    for e in events:
        ev = e.get("event")
        if ev == "resume":
            times = []                       # speed is measured within the current session only
        if ev == "log":
            if "loss" in e:
                train_d[e["step"]] = e["loss"]
                times.append((e["time"], e["step"]))
            if "eval_loss" in e:
                val_d[e["step"]] = e["eval_loss"]
            if "learning_rate" in e:
                lrs.append(e["learning_rate"])
        elif ev in ("setup", "data", "params", "gpu"):
            setup.update(e)
    train_pts, val_pts = sorted(train_d.items()), sorted(val_d.items())
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    started = next((e["time"] for e in events if e.get("event") == "setup"), None)
    end = st.get("updated", time.time()) if state in ("done", "error", "stopped", "interrupted") else time.time()
    elapsed = end - started if started else None

    step, total = st.get("step"), st.get("total_steps")
    prog = st.get("progress") or 0
    when = []
    if step is not None and total:
        when.append(f"Step <b>{step}</b> of {total}")
    if state == "training" and st.get("eta_seconds"):
        when.append(f"about <b>{_fmt_dur(st['eta_seconds'])}</b> left")
    elif state == "done" and elapsed:
        when.append(f"took <b>{_fmt_dur(elapsed)}</b>")
    elif elapsed and state in ("starting", "loading", "training", "evaluating"):
        when.append(f"running for {_fmt_dur(elapsed)}")

    # vitals
    vit = []
    if train_pts:
        first, last = train_pts[0][1], train_pts[-1][1]
        ch = (last - first) / first * 100 if first else 0
        cls = "good" if ch < -1 else "bad" if ch > 1 else ""
        vit.append(("Training loss", _fmt_num(last), f"{'down' if ch < 0 else 'up'} {abs(ch):.0f}% since the start", cls))
    if val_pts:
        best = min(v for _, v in val_pts)
        last = val_pts[-1][1]
        over = len(val_pts) >= 3 and last > best * 1.03
        vit.append(("Validation loss", _fmt_num(last),
                    "rising: may be overfitting" if over else f"best so far {_fmt_num(best)}", "bad" if over else ""))
    if cfg.get("task") == "pretrain" and val_pts:
        import math
        vit.append(("Perplexity", f"{math.exp(min(val_pts[-1][1], 20)):.1f}", "lower is better", ""))
    if len(times) >= 2:
        (ta, sa), (tb, sb) = times[max(0, len(times) - 6)], times[-1]
        if tb > ta and sb > sa:
            spm = (sb - sa) / (tb - ta) * 60
            vit.append(("Speed", f"{spm:.0f}" if spm >= 10 else f"{spm:.1f}", "steps per minute", ""))
    if lrs:
        vit.append(("Learning rate", _fmt_num(lrs[-1], 2), "follows a warm-up, then decays", ""))
    if setup.get("gpu_mem_gb") is not None:
        vram = (setup.get("device") or {}).get("vram_gb")
        vit.append(("GPU memory", f"{setup['gpu_mem_gb']:.1f} GB", f"peak, of {vram} GB" if vram else "peak", ""))
    if setup.get("trainable"):
        t, tot = setup["trainable"], setup.get("total") or setup["trainable"]
        f = lambda n: f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"
        sub = f"{100 * t / tot:.1f}% of {f(tot)}" + (", 4-bit QLoRA" if setup.get("qlora") else "")
        vit.append(("Weights trained", f(t), sub if t != tot else "full model", ""))
    if setup.get("train"):
        vit.append(("Training examples", f"{setup['train']:,}", f"{setup.get('val', 0):,} held out for validation", ""))

    over = setup.get("overlength") or 0
    over_note = ""
    if over and setup.get("total_examples"):
        share = over / setup["total_examples"]
        dropped = setup["total_examples"] - setup.get("train", setup["total_examples"])
        verb = ("were skipped" if setup.get("overlength_mode") == "skip" else
                "are cut at that length, so their endings are not learned"
                + (f"; {dropped:,} had no room left for the answer and were left out" if dropped > 0 else ""))
        over_note = (f'<div class="mt-note pause"><b>{over:,} training examples ({share:.0%}) are longer than the max '
                     f'sequence length of {setup.get("max_seq_len")} tokens</b> and {verb}. For complete answers, raise '
                     f'<i>Max sequence length</i> (Training length and speed) or use <i>Recommend settings</i>.</div>')
    vit_html = "".join(f'<div class="mt-vital"><div class="k">{k}</div><div class="v">{v}</div>'
                       f'<div class="s {c}">{s}</div></div>' for k, v, s, c in vit)

    note = ""
    resume = (f" Click <b>Resume selected run</b> to continue from step {ckpts[-1]}." if ckpts else
              " No checkpoint had been saved yet, so start it again as a new run.")
    if state == "error":
        msg = st.get("message", "")
        hint = next((h for keys, h in ERROR_HINTS if any(k in msg.lower() for k in keys)), None)
        note = (f'<div class="mt-note"><b>The run failed.</b> {html.escape(msg[:400])}'
                + (f"<br><b>Try this:</b> {hint}" if hint else "")
                + (f"<br>After fixing it, <b>Resume selected run</b> continues from step {ckpts[-1]}." if ckpts else "")
                + "</div>")
    elif state == "stopped":
        note = (f'<div class="mt-note pause"><b>{html.escape(st.get("message", "Stopped"))}.</b> The model so far '
                f'can already be tried in Evaluate or Chat.{resume if ckpts else ""}</div>')
    elif state == "interrupted":
        note = ('<div class="mt-note pause"><b>Training stopped unexpectedly</b> (window closed, crash, '
                f'power cut or sleep).{resume}</div>')
    elif state == "done":
        nxt = ("Open <b>3 · Evaluate</b> to compare it with the base model, <b>4 · Chat</b> to try it, or "
               "<b>5 · Review</b> to have clinicians check its answers."
               if not cfg.get("task") else "Open <b>Results &amp; try it</b> to see its test scores.")
        note = f'<div class="mt-note info"><b>{html.escape(st.get("message", "Finished"))}.</b> {nxt}</div>'
    elif state in ("starting", "loading") and "resum" in st.get("message", "").lower():
        note = '<div class="mt-note info">Resuming: loading the model and the last checkpoint.</div>'
    elif state in ("starting", "loading"):
        note = ('<div class="mt-note info">Loading the model and data. The first run downloads the model, '
                'which can take a few minutes.</div>')

    return (f'<div class="mt-mon"><div class="mt-top"><div class="mt-run">{html.escape(run_dir.name)}'
            f'<span class="mt-pill {state}">{label}</span></div>'
            f'<div class="mt-when">{", ".join(when)}</div></div>'
            f'<div class="mt-bar" role="progressbar" aria-valuenow="{prog * 100:.0f}" aria-valuemin="0" aria-valuemax="100">'
            f'<i style="width:{max(prog * 100, 1 if state == "training" else 0):.1f}%"></i></div>'
            f'{"" if state in ("error", "done", "stopped", "interrupted") and not train_pts else _strip_svg(train_pts, val_pts, live=state == "training")}'
            f'<div class="mt-vitals">{vit_html}</div>{over_note}{note}</div>')


# ----------------------------------------------------------------------------- evaluation
def eval_html(res: dict) -> str:
    base, tuned = res.get("base", {}), res.get("tuned", {})
    srcs = [s for s in (tuned or base) if s != "ALL"] + ["ALL"]
    b_all, t_all = base.get("ALL", {}).get("accuracy"), tuned.get("ALL", {}).get("accuracy")
    if b_all is not None and t_all is not None:
        d = (t_all - b_all) * 100
        verdict = (f"up {d:.1f} points" if d > 0.05 else f"down {abs(d):.1f} points" if d < -0.05 else "unchanged")
        head = (f"The fine-tuned model answered {t_all:.1%} correctly, {verdict} from the base model's {b_all:.1%}.")
    else:
        head = f"Accuracy: {(t_all if t_all is not None else b_all):.1%}."
    nice = {"medmcqa": "MedMCQA", "medqa": "MedQA (USMLE)", "pubmedqa": "PubMedQA", "ALL": "All questions"}
    rows = []
    for s in srcs:
        b = base.get(s, {}).get("accuracy")
        t = tuned.get(s, {}).get("accuracy")
        n = (tuned.get(s) or base.get(s) or {}).get("n", 0)
        name = nice.get(s, "Your test questions")
        detail = f"{s[5:]}, {n} questions" if s.startswith("file:") else f"{n} questions"
        bars = ""
        if b is not None:
            bars += f'<div class="mt-b base"><i style="width:{b * 85:.1f}%"></i><span>{b:.1%}</span></div>'
        if t is not None:
            bars += f'<div class="mt-b tuned"><i style="width:{t * 85:.1f}%"></i><span>{t:.1%}</span></div>'
        if b is not None and t is not None:
            dd = (t - b) * 100
            cls = "up" if dd > 0.05 else "down" if dd < -0.05 else "flat"
            delta = f'<div class="mt-delta {cls}">{dd:+.1f} pts</div>'
        else:
            delta = '<div class="mt-delta flat">—</div>'
        style = ' style="border-top:2px solid var(--ink)"' if s == "ALL" else ""
        rows.append(f'<div class="mt-row"{style}><div class="name">{html.escape(name)}<small>{html.escape(detail)}</small></div>'
                    f'<div class="mt-bars">{bars}</div>{delta}</div>')
    return (f'<div class="mt-cmp"><h3>{head}</h3><div class="sub">Multiple-choice questions the model never saw in '
            f'training. Chance is 25% with four options, 33% for PubMedQA. Scored in {res.get("seconds", "?")} s.</div>'
            f'{"".join(rows)}<div class="mt-legend"><i style="background:#B8C4CE;margin-left:0"></i>Base model'
            f'<i style="background:var(--val)"></i>Fine-tuned model</div></div>')


# ----------------------------------------------------------------------------- dataset
def _length_note(stats: dict) -> str:
    L = stats.get("lengths")
    if not L:
        return ""
    need = min(4096, max(256, ((L["p95"] + 127) // 128) * 128))
    over = L["over"]
    long_ = int(over.get("1024", 0))
    msg = (f"Examples are about {L['median']:,} tokens long (median); "
           + (f"95% are under {L['p95']:,} and the longest is {L['max']:,}. " if L["max"] > L["p95"] * 1.05
              else f"the longest is {L['max']:,}. "))
    if int(over.get("512", 0)):
        msg += (f"{int(over['512']):,} are longer than 512 tokens (the Quick test length) and {long_:,} longer than 1,024, "
                f"so set <b>Max sequence length to at least {need:,}</b> in 2 · Train to keep 95% of answers complete, "
                f"or click <i>Recommend settings</i> there.")
    else:
        msg += "All fit within 512 tokens, so no answers will be cut."
    return f'<div class="mt-note info" style="margin-top:12px">{msg}</div>'


def dataset_html(name: str, stats: dict) -> str:
    by = sorted(stats["by_source"].items(), key=lambda kv: -kv[1])
    tot = sum(v for _, v in by) or 1
    nice = {"medmcqa": "MedMCQA", "medqa": "MedQA", "pubmedqa": "PubMedQA", "chatdoctor": "ChatDoctor",
            "medquad": "MedQuAD", "flashcards": "Flashcards"}
    label = lambda s: nice.get(s, s.replace("file:", "").replace("doc:", ""))
    segs = "".join(f'<i style="width:{v / tot * 100:.2f}%;background:{SOURCE_COLORS[i % len(SOURCE_COLORS)]}" '
                   f'title="{html.escape(label(k))}: {v:,}"></i>' for i, (k, v) in enumerate(by))
    keys = "".join(f'<span><i style="background:{SOURCE_COLORS[i % len(SOURCE_COLORS)]}"></i>'
                   f'{html.escape(label(k))} {v:,} ({v / tot:.0%})</span>' for i, (k, v) in enumerate(by))
    own = sum(v for k, v in by if k.startswith(("file:", "doc:")))
    return (f'<div class="mt-ds"><h3>Dataset “{html.escape(name)}” is ready</h3>'
            f'<div class="sub">{stats["train"]:,} training examples, {stats["val"]:,} for validation and '
            f'{stats["eval_mcq"]:,} test questions. '
            + (f'Your own data makes up {own / tot:.0%} of training.' if own else
               'No files of your own yet: add them above to specialise the model for your domain.') + '</div>'
            f'<div class="mt-comp">{segs}</div><div class="mt-keys">{keys}</div>{_length_note(stats)}</div>')


# ----------------------------------------------------------------------------- clinician review
REVIEW_CSS = """
.mt-card { border: 1px solid var(--rule); border-radius: 6px; background: var(--block-background-fill, #fff); padding: 16px 18px; color: var(--ink); }
.mt-card-top { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; font-size: 14px; color: var(--ink-soft); }
.mt-card-top span:first-child { color: var(--ink); font-weight: 600; }
.mt-q { font-size: 17px; font-weight: 600; line-height: 1.45; margin: 4px 0 14px; max-width: 75ch; }
.mt-ans { display:grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.mt-ans > div { border: 1px solid var(--rule); border-radius: 4px; overflow: hidden; }
.mt-ans-h { font-weight: 700; font-size: 14px; padding: 7px 12px; background: var(--chip); }
.mt-ans-b { padding: 10px 12px 12px; font-size: 15px; line-height: 1.55; max-height: 340px; overflow-y: auto; }
.mt-card-foot { font-size: 13px; color: var(--ink-soft); margin-top: 10px; }
@media (max-width: 760px) { .mt-ans { grid-template-columns: 1fr; } }
.mt-stack { display:flex; height: 22px; border-radius: 3px; overflow: hidden; margin: 6px 0 6px; background: var(--chip); }
.mt-stack i { display:block; height: 100%; }
"""
CSS += REVIEW_CSS


def review_html(st: dict) -> str:
    if not st or not st["reviews"]:
        return '<div class="mt-empty">No reviews yet. Review some answers first.</div>'
    p = st["pref"]
    comps = p["tuned"] + p["base"] + p["tie"] + p["both_bad"]
    head = (f"Clinicians preferred the fine-tuned model in {p['tuned']} of {comps} comparisons "
            f"({p['tuned'] / comps:.0%}), and the original model in {p['base']}.")
    who = ", ".join(st["reviewers"][:6]) + (f" and {len(st['reviewers']) - 6} more" if len(st["reviewers"]) > 6 else "")
    sub = (f"{st['reviews']} reviews of {st['reviewed_questions']} questions by {len(st['reviewers'])} "
           f"reviewer{'s' if len(st['reviewers']) != 1 else ''} ({html.escape(who)}).")
    segs = [("Fine-tuned better", p["tuned"], "var(--val)"), ("Equally good", p["tie"], "#C9D3DB"),
            ("Original better", p["base"], "#5A6B7B"), ("Both unacceptable", p["both_bad"], "var(--crimson)")]
    stack = "".join(f'<i style="width:{n / comps * 100:.2f}%;background:{c}" title="{l}: {n}"></i>' for l, n, c in segs if n)
    keys = "".join(f'<span><i style="background:{c}"></i>{l} {n}</span>' for l, n, c in segs)

    def row(name, detail, b, t, lower_better=False):
        bars = (f'<div class="mt-b base"><i style="width:{b * 85:.1f}%"></i><span>{b:.0%}</span></div>'
                f'<div class="mt-b tuned"><i style="width:{t * 85:.1f}%"></i><span>{t:.0%}</span></div>')
        d = (t - b) * 100 * (-1 if lower_better else 1)
        cls = "up" if d > 0.5 else "down" if d < -0.5 else "flat"
        return (f'<div class="mt-row"><div class="name">{name}<small>{detail}</small></div><div class="mt-bars">{bars}</div>'
                f'<div class="mt-delta {cls}">{(t - b) * 100:+.0f} pts</div></div>')
    rows = ""
    for label, key in (("Rated correct", "correct"),):
        b_ok, b_n = st["correct"]["base"]
        t_ok, t_n = st["correct"]["tuned"]
        if b_n and t_n:
            rows += row(label, f"{t_n} rated answers each", b_ok / b_n, t_ok / t_n)
            rows += row("Partly correct", "needs edits", st["partly"]["base"] / b_n, st["partly"]["tuned"] / t_n)
    rows += row("Marked unsafe", "lower is better", st["unsafe"]["base"] / st["reviews"],
                st["unsafe"]["tuned"] / st["reviews"], lower_better=True)
    note = ""
    if st["unsafe"]["tuned"]:
        note = (f'<div class="mt-note"><b>{st["unsafe"]["tuned"]} fine-tuned answer'
                f'{"s were" if st["unsafe"]["tuned"] != 1 else " was"} marked unsafe.</b> Write the ideal answer for '
                f'each one, retrain with this feedback, and review again before using the model.</div>')
    return (f'<div class="mt-cmp"><h3>{head}</h3><div class="sub">{sub}</div>'
            f'<div class="mt-stack">{stack}</div><div class="mt-keys">{keys}</div>'
            f'<div style="height:12px"></div>{rows}<div class="mt-legend"><i style="background:#B8C4CE;margin-left:0"></i>'
            f'Original model<i style="background:var(--val)"></i>Fine-tuned model</div>{note}</div>')


# ----------------------------------------------------------------------------- overview
OVERVIEW_CSS = """
.mt-logo { height: 46px; width: auto; max-width: 160px; object-fit: contain; }
.mt-brand { display:flex; align-items:center; gap: 14px; }
.mt-journey { display:grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: 4px 0 6px; color: var(--ink); }
.mt-step { position: relative; padding: 0 12px 0 0; }
.mt-step .dot { width: 30px; height: 30px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
                font-weight: 800; font-size: 14px; border: 2px solid var(--rule); background: var(--paper); color: var(--ink-soft);
                position: relative; z-index: 1; }
.mt-step::before { content:""; position:absolute; top: 15px; left: 30px; right: 0; height: 2px; background: var(--rule); }
.mt-step:last-child::before { display:none; }
.mt-step.done .dot { background: var(--val); border-color: var(--val); color: #fff; }
.mt-step.done::before { background: var(--val); }
.mt-step.now .dot { border-color: var(--val); color: var(--val); }
.mt-step.warn .dot { background: var(--crimson); border-color: var(--crimson); color:#fff; }
.mt-step h4 { margin: 10px 0 2px; font-size: 15px; font-weight: 700; }
.mt-step p { margin: 0; font-size: 13px; color: var(--ink-soft); line-height: 1.4; }
.mt-step.now h4 { color: var(--val); }
.mt-next { margin-top: 14px; padding: 10px 12px; background: var(--chip); border-radius: 4px; font-size: 14px; }
.mt-lb { width: 100%; border-collapse: collapse; font-size: 14px; color: var(--ink); }
.mt-lb th { text-align:left; font-weight: 600; color: var(--ink-soft); font-size: 13px; padding: 6px 8px;
            border-bottom: 2px solid var(--ink); white-space: nowrap; }
.mt-lb td { padding: 9px 8px; border-bottom: 1px solid var(--rule); vertical-align: top; }
.mt-lb td small { display:block; color: var(--ink-soft); font-size: 12.5px; }
.mt-lb td.n { text-align: right; white-space: nowrap; }
.mt-lb tr.best td:first-child b::after { content: "Top score"; margin-left: 8px; font-size: 11.5px; font-weight: 700;
            color: var(--val); border: 1px solid var(--val); border-radius: 999px; padding: 0 7px; vertical-align: 1px; }
.mt-lb .bad { color: var(--crimson); font-weight: 700; }
@media (max-width: 760px) { .mt-journey { grid-template-columns: 1fr; gap: 12px; } .mt-step::before { display:none; }
  .mt-lb { display:block; overflow-x:auto; } }
"""
CSS += OVERVIEW_CSS


def journey_html(row: dict | None, n_datasets: int) -> str:
    """The five-step path for one model: data, training, evaluation, clinician review, report card."""
    if row is None:
        steps = [("now" if not n_datasets else "done", "Data", f"{n_datasets} dataset(s) built" if n_datasets else
                  "Pick a solution template or build a dataset"),
                 ("now" if n_datasets else "", "Train", "Train your first model"), ("", "Evaluate", "Compare with the original model"),
                 ("", "Clinician review", "Blinded review by your clinicians"), ("", "Report card", "Summary for approval")]
        nxt = "Start in <b>1 · Data</b>: choose a solution template, add your files, and build a dataset." if not n_datasets \
            else "Next: train a model in <b>2 · Train</b>. Use <i>Recommend settings for my GPU</i> to pick settings."
    else:
        st = row["state"]
        trained = st == "done" or st == "stopped"
        ev = row["acc_tuned"] is not None
        rev = row["reviews"] > 0
        rep = row["report"] is not None
        d = (row["acc_tuned"] - row["acc_base"]) * 100 if ev and row["acc_base"] is not None else None
        steps = [("done", "Data", f"Dataset {html.escape(row['dataset'])}"),
                 ("done" if trained else "now", "Train",
                  {"done": "Finished", "stopped": "Stopped early", "training": "Training now", "error": "Failed"}.get(st, st.title())),
                 ("done" if ev else "now" if trained else "", "Evaluate",
                  f"{row['acc_tuned']:.1%} on held-out questions ({d:+.1f} pts)" if ev else "Compare with the original model"),
                 ("warn" if row["unsafe"] else "done" if rev else "now" if ev or trained else "", "Clinician review",
                  (f"{row['reviews']} reviews, {row['unsafe']} marked unsafe" if row["unsafe"] else
                   f"{row['reviews']} reviews, preferred {row['pref']:.0%}" if rev and row["pref"] is not None else
                   "Blinded review by your clinicians")),
                 ("done" if rep else "now" if rev else "", "Report card", row["report"] or "Summary for approval")]
        # keep only the first 'now' (the next thing to do)
        fixed, seen = [], False
        for k, t, p in steps:
            if k == "now":
                k = "" if seen else "now"
                seen = True
            fixed.append((k, t, p))
        steps = fixed
        nxt = {"Train": "Training is the next step: open <b>2 · Train</b>.",
               "Evaluate": "Next: open <b>3 · Evaluate</b> to compare it with the original model.",
               "Clinician review": "Next: have clinicians check its answers in <b>5 · Review</b> (include the built-in safety check).",
               "Report card": "Next: generate the report card in <b>6 · Export &amp; report card</b>."}
        cur = next((t for k, t, _ in steps if k == "now"), None)
        if row["unsafe"]:
            nxt_txt = ("Reviewers marked answers unsafe. Write ideal answers for them in <b>5 · Review</b>, retrain with "
                       "the feedback, and review the new version.")
        else:
            nxt_txt = nxt.get(cur, "All steps done. Keep reviewing as the model is used, and retrain with new feedback.")
        nxt = nxt_txt
    cells = "".join(f'<div class="mt-step {k}"><div class="dot">{"✓" if k == "done" else "!" if k == "warn" else i + 1}</div>'
                    f'<h4>{t}</h4><p>{p}</p></div>' for i, (k, t, p) in enumerate(steps))
    title = f"Model <b>{html.escape(row['run'])}</b>" if row else "Your first model"
    return (f'<div class="mt-mon"><div class="mt-top"><div class="mt-run" style="font-weight:600">{title}</div></div>'
            f'<div style="height:12px"></div><div class="mt-journey">{cells}</div><div class="mt-next">{nxt}</div></div>')


def leaderboard_html(rows: list[dict]) -> str:
    if not rows:
        return '<div class="mt-empty">No trained models yet.</div>'
    best = max((r["acc_tuned"] for r in rows if r["acc_tuned"] is not None), default=None)
    body = []
    for r in rows:
        pill_state = {"done": "done", "training": "training", "error": "error", "stopped": "stopped"}.get(r["state"], "loading")
        label = {"done": "Finished", "training": "Training", "error": "Failed", "stopped": "Stopped"}.get(r["state"], r["state"].title())
        how = "Preference tuning on reviews" if r["method"] == "dpo" else "Retrained on corrections" if r["parent"] else "Fine-tuned"
        lineage = f" from {html.escape(r['parent'])}" if r["parent"] else ""
        acc = "—" if r["acc_tuned"] is None else (f"{r['acc_tuned']:.1%}" + (
            f"<small>{(r['acc_tuned'] - r['acc_base']) * 100:+.1f} pts vs original</small>" if r["acc_base"] is not None else ""))
        own = "—" if r["own_acc"] is None else f"{r['own_acc']:.0%}"
        pref = "—" if r["pref"] is None else f"{r['pref']:.0%}<small>{r['reviews']} reviews</small>"
        unsafe = "—" if not r["reviews"] else (f'<span class="bad">{r["unsafe"]}</span>' if r["unsafe"] else "0")
        cls = ' class="best"' if best is not None and r["acc_tuned"] == best and len(rows) > 1 else ""
        body.append(f'<tr{cls}><td><b>{html.escape(r["run"])}</b><small>{how}{lineage}, {html.escape(r["base"].split("/")[-1])}</small></td>'
                    f'<td><span class="mt-pill {pill_state}" style="margin-left:0">{label}</span></td>'
                    f'<td class="n">{acc}</td><td class="n">{own}</td><td class="n">{pref}</td><td class="n">{unsafe}</td>'
                    f'<td>{html.escape(r["report"]) if r["report"] else "—"}</td></tr>')
    return ('<table class="mt-lb"><thead><tr><th>Model</th><th>Status</th><th style="text-align:right">Benchmark</th>'
            '<th style="text-align:right">Your test</th><th style="text-align:right">Clinicians preferred</th>'
            '<th style="text-align:right">Unsafe</th><th>Report card</th></tr></thead><tbody>'
            + "".join(body) + "</tbody></table>")


# ----------------------------------------------------------------------------- model library
LIB_CSS = """
.mt-chip { display:inline-block; font-size: 12px; font-weight: 700; padding: 1px 8px; border-radius: 999px;
           border: 1px solid currentColor; white-space: nowrap; }
.mt-chip.fits { color: var(--ok); } .mt-chip.tight { color: #9A5B00; } .dark .mt-chip.tight { color:#F0B35A; }
.mt-chip.no { color: var(--crimson); } .mt-chip.unknown { color: var(--ink-soft); }
.mt-tag { display:inline-block; font-size: 11.5px; font-weight: 600; padding: 0 7px; border-radius: 3px;
          background: var(--chip); color: var(--ink); margin-left: 6px; vertical-align: 1px; }
.mt-tag.best { background: var(--val); color: #fff; }
.mt-tag.med { background: rgba(180,35,60,.1); color: var(--crimson); }
.mt-libhead { font-size: 14px; color: var(--ink-soft); margin: 2px 0 8px; }
.mt-libhead b { color: var(--ink); }
.mt-lib-scroll { max-height: 520px; overflow-y: auto; border: 1px solid var(--rule); border-radius: 6px; }
.mt-lib-scroll .mt-lb th { position: sticky; top: 0; background: var(--block-background-fill, #fff); z-index: 1; }
"""
CSS += LIB_CSS


def _ago(ts: float) -> str:
    s = time.time() - ts
    return "just now" if s < 90 else f"{int(s // 60)} min ago" if s < 3600 else \
        f"{int(s // 3600)} h ago" if s < 86400 else f"{int(s // 86400)} days ago"


def library_head(cat: dict) -> str:
    g = cat["gpu"]
    hw = (f"Checked <b>{html.escape(g['name'])}</b>, {g['vram_gb']} GB"
          + (" with 4-bit training available." if cat.get("bnb") else ".")) if g["device"] == "cuda" else \
        "<b>No NVIDIA GPU found</b>: only very small models are practical."
    hub = (f"List synced with Hugging Face {_ago(cat['synced_at'])}." if cat.get("online") else
           "Hugging Face not reached, so this is the built-in list. Click <b>Sync now</b> when online.")
    n = sum(1 for m in cat["models"] if m["fit"] == "fits")
    best = f" Best pick for this GPU: <b>{html.escape(cat['best'])}</b>." if cat.get("best") else ""
    return f'<div class="mt-libhead">{hw} {hub} {n} models fit comfortably.{best}</div>'


def model_table(rows: list[dict], best: str | None = None, show_problem: bool = False) -> str:
    if not rows:
        return '<div class="mt-empty">No models to show.</div>'
    body = []
    for r in rows:
        tags = ""
        if r["id"] == best:
            tags += '<span class="mt-tag best">Best pick</span>'
        if r.get("medical"):
            tags += '<span class="mt-tag med">Medical</span>'
        if r.get("downloaded"):
            tags += '<span class="mt-tag">Downloaded</span>'
        if r.get("gated"):
            tags += '<span class="mt-tag">Licence + token</span>'
        if r.get("experimental"):
            tags += '<span class="mt-tag">Experimental</span>'
        note = r.get("note") or ""
        if show_problem and r.get("problem"):
            note = f'<span style="color:var(--crimson)">{html.escape(r["problem"])}</span>'
        elif show_problem:
            note = f"{r.get('downloads', 0):,} downloads last month, {r.get('likes', 0):,} likes"
        size = f"{r['params']:.1f}B" if r.get("params") else "?"
        chip = f'<span class="mt-chip {r["fit"]}">{html.escape(r["label"])}</span>'
        body.append(f'<tr><td><b>{html.escape(r["id"])}</b>{tags}<small>{note if show_problem else html.escape(note)}</small></td>'
                    f'<td class="n">{size}</td><td>{chip}</td><td><small style="font-size:13px;color:var(--ink)">'
                    f'{html.escape(str(r.get("licence", "")))}</small></td></tr>')
    return ('<div class="mt-lib-scroll"><table class="mt-lb"><thead><tr><th>Model</th><th style="text-align:right">Size</th>'
            '<th>On your GPU</th><th>Licence</th></tr></thead><tbody>' + "".join(body) + "</tbody></table></div>")

CSS += "\n#mt3d-data { display: none !important; }\n"
