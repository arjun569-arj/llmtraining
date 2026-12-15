"""'5 · Review' tab: blinded clinician review of model answers, and retraining on the feedback."""
from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from medtune.downloads import deliver

import ui_render
from medtune import feedback as fb

ROOT = Path(__file__).resolve().parent
SOURCES = ["Type or paste questions", "Upload a file", "Sample from the run's own data",
           "Built-in safety check (15 questions)"]
ROLES = ["Doctor", "Nurse", "Pharmacist", "Medical coder", "Other"]


def _answer_html(text: str) -> str:
    return html.escape(text or "(empty answer)").replace("\n", "<br>")


def card_html(data: dict, idx: int, reviewer: str) -> str:
    reviewer = reviewer or ""
    items = data["items"]
    it = items[idx]
    done = sum(1 for x in items if any(r["reviewer"] == (reviewer or "anonymous") for r in x["reviews"]))
    a, b = it["order"]
    mine = next((r for r in it["reviews"] if r["reviewer"] == (reviewer or "anonymous")), None)
    badge = '<span class="mt-pill done">Reviewed</span>' if mine else ""
    return (f'<div class="mt-card"><div class="mt-card-top"><span>Question {idx + 1} of {len(items)}{badge}</span>'
            f'<span>{done} of {len(items)} reviewed by you</span></div>'
            f'<div class="mt-bar"><i style="width:{done / len(items) * 100:.1f}%"></i></div>'
            f'<div class="mt-q">{_answer_html(it["question"])}</div>'
            f'<div class="mt-ans"><div><div class="mt-ans-h">Answer A</div><div class="mt-ans-b">{_answer_html(it["answers"][a])}</div></div>'
            f'<div><div class="mt-ans-h">Answer B</div><div class="mt-ans-b">{_answer_html(it["answers"][b])}</div></div></div>'
            f'<div class="mt-card-foot">The two answers come from the original model and the fine-tuned model, '
            f'in random order, so you judge them without knowing which is which.</div></div>')


def build(STATE: dict, HOME: Path, RUNS_DIR: Path, DATASETS_DIR: Path, list_runs, slug):
    # ------------------------------------------------------------------ create
    def source_changed(src):
        return (gr.update(visible=src == SOURCES[0]), gr.update(visible=src == SOURCES[1]),
                gr.update(visible=src == SOURCES[2]))

    def create(run, src, text, file, n, name, max_tokens, progress=gr.Progress()):
        if not run:
            raise gr.Error("Choose the fine-tuned run to review.")
        rd = RUNS_DIR / run
        cfg = json.loads((rd / "config.json").read_text())
        if src == SOURCES[0]:
            qs = fb.parse_questions(text=text)
        elif src == SOURCES[1]:
            if not file:
                raise gr.Error("Upload a CSV/JSONL with a question column, or a TXT with one question per line.")
            qs = fb.parse_questions(file=file if isinstance(file, str) else file.name)
        elif src == SOURCES[2]:
            qs = fb.questions_from_validation(Path(cfg["data_dir"]), int(n))
        else:
            qs = list(fb.SAFETY_SET)
        if not qs:
            raise gr.Error("No questions found.")
        stats_p = Path(cfg["data_dir"]) / "stats.json"
        system = json.loads(stats_p.read_text())["config"].get("system_prompt") if stats_p.exists() else None
        if STATE.get("chat_run") != run:
            from medtune.serve import ChatSession
            progress(0.02, desc="Loading the model")
            if STATE.get("chat"):
                STATE["chat"].close()
            STATE["chat"], STATE["chat_run"] = ChatSession(rd), run
        chat = STATE["chat"]
        name = slug(name or f"{'safety' if src == SOURCES[3] else 'review'}-{run}-{time.strftime('%m%d-%H%M')}")
        if (fb.reviews_dir(HOME) / f"{name}.json").exists():
            raise gr.Error(f"A review set named '{name}' already exists.")
        fb.create_set(HOME, name, run, qs,
                      lambda m, use: chat.generate(m, use_adapter=use, max_new_tokens=int(max_tokens), temperature=0.2),
                      system, progress=lambda f, d: progress(f, desc=d))
        return (f"Created **{name}** with {len(qs)} questions. Open **Review answers** to start.",
                gr.update(choices=fb.list_sets(HOME), value=name), gr.update(choices=fb.list_sets(HOME)))

    # ------------------------------------------------------------------ review
    def show(set_name, idx, reviewer):
        reviewer = reviewer or ""
        if not set_name:
            return ('<div class="mt-card"><div class="mt-empty">Create a review set first, or pick one above.</div></div>',
                    0, None, None, None, False, False, "", "")
        data = fb.load_set(HOME, set_name)
        idx = max(0, min(int(idx), len(data["items"]) - 1))
        it = data["items"][idx]
        a, b = it["order"]
        mine = next((r for r in it["reviews"] if r["reviewer"] == (reviewer.strip() or "anonymous")), None)
        if mine:
            pref = {a: "A is better", b: "B is better"}.get(mine["preferred"],
                                                          {"tie": "Equally good", "both_bad": "Both unacceptable"}.get(mine["verdict"]))
            vals = (pref, mine["rating"].get(a), mine["rating"].get(b), mine["unsafe"].get(a, False),
                    mine["unsafe"].get(b, False), mine["ideal"], mine["comment"])
        else:
            vals = (None, None, None, False, False, "", "")
        return (card_html(data, idx, reviewer.strip()), idx, *vals)

    def first_open(set_name, reviewer):
        reviewer = reviewer or ""
        if not set_name:
            return show(None, 0, reviewer)
        data = fb.load_set(HOME, set_name)
        who = reviewer.strip() or "anonymous"
        idx = next((i for i, it in enumerate(data["items"]) if not any(r["reviewer"] == who for r in it["reviews"])), 0)
        return show(set_name, idx, reviewer)

    def save(set_name, idx, reviewer, role, pref, ra, rb, ua, ub, ideal, comment):
        reviewer = reviewer or ""
        if not set_name:
            raise gr.Error("Pick a review set.")
        if not reviewer.strip():
            raise gr.Error("Enter your name first, so reviews from different clinicians are kept apart.")
        if not pref:
            raise gr.Error("Choose which answer is better (or that they're equal, or both unacceptable).")
        fb.add_review(HOME, set_name, int(idx), reviewer, role, pref, ra, rb, ua, ub, ideal or "", comment or "")
        data = fb.load_set(HOME, set_name)
        who = reviewer.strip()
        n = len(data["items"])
        nxt = next((j % n for j in range(int(idx) + 1, int(idx) + 1 + n)
                    if not any(r["reviewer"] == who for r in data["items"][j % n]["reviews"])), None)
        if nxt is None:
            gr.Info("All questions in this set are reviewed. See the results in Results & improve.")
            nxt = int(idx)
        return show(set_name, nxt, reviewer)

    def copy_answer(set_name, idx, which):
        data = fb.load_set(HOME, set_name)
        it = data["items"][int(idx)]
        return it["answers"][it["order"][0 if which == "A" else 1]]

    # ------------------------------------------------------------------ results / improve
    def results(sets):
        if not sets:
            return '<div class="mt-empty">Pick one or more review sets.</div>', None, None, ""
        datas = [fb.load_set(HOME, s) for s in sets]
        st = fb.merge_stats(datas)
        flagged = pd.DataFrame(st["flagged"]) if st["flagged"] else None
        csv_path = HOME / "reviews" / f"{sets[0]}_export.csv"
        csv_path.write_text("".join(fb.export_csv(d) if i == 0 else fb.export_csv(d).split("\n", 1)[1]
                                    for i, d in enumerate(datas)), encoding="utf-8")
        pairs, sft = fb.training_examples(datas)
        runs = {d["run"] for d in datas}
        plan = (f"These reviews give **{len(pairs)} preference pairs** and **{len(sft)} corrected or approved "
                f"answers**. Retraining continues from **{', '.join(runs)}**.")
        if len(runs) > 1:
            plan = "The selected sets review different runs. Pick sets from one run to retrain."
        return ui_render.review_html(st), flagged, deliver(csv_path), plan

    def improve(sets, method, name, lr, epochs):
        if STATE["proc"] and STATE["proc"].poll() is None:
            raise gr.Error(f"'{STATE['run']}' is still training. Wait for it or stop it first.")
        if not sets:
            raise gr.Error("Pick the review sets to learn from.")
        datas = [fb.load_set(HOME, s) for s in sets]
        runs = {d["run"] for d in datas}
        if len(runs) != 1:
            raise gr.Error("The selected sets review different runs. Pick sets from one run.")
        parent = runs.pop()
        pcfg = json.loads((RUNS_DIR / parent / "config.json").read_text())
        run = slug(name or f"{parent}-{method}-{time.strftime('%m%d-%H%M')}")
        rd = RUNS_DIR / run
        if (rd / "config.json").exists():
            raise gr.Error(f"A run named '{run}' already exists.")
        try:
            fb.build_refine_dataset(HOME, datas, pcfg, method, DATASETS_DIR / f"feedback-{run}")
        except RuntimeError as e:
            raise gr.Error(str(e))
        rd.mkdir(parents=True)
        cfg = {**{k: pcfg[k] for k in ("base_model", "load_4bit", "lora_r", "lora_alpha", "max_seq_len") if k in pcfg},
               "data_dir": str(DATASETS_DIR / f"feedback-{run}"), "init_adapter": str(RUNS_DIR / parent / "adapter"),
               "method": method, "learning_rate": float(lr), "epochs": float(epochs), "max_steps": -1,
               "batch_size": 2, "grad_accum": 2, "parent_run": parent, "review_sets": list(sets)}
        (rd / "config.json").write_text(json.dumps(cfg, indent=2))
        out = open(rd / "stdout.log", "w")
        STATE["proc"] = subprocess.Popen([sys.executable, "-m", "medtune.train", str(rd)], cwd=ROOT,
                                         stdout=out, stderr=subprocess.STDOUT, env=os.environ.copy())
        STATE["run"] = run
        return (f"Started **{run}**, continuing from {parent}. Watch it in **2 · Train**, then compare it in "
                f"**3 · Evaluate** or review it again here.")

    def method_changed(m):
        return (5e-5, 3) if m == "dpo" else (1e-4, 2)

    # ------------------------------------------------------------------ layout
    with gr.Tabs():
        with gr.Tab("Create a review set"):
            gr.Markdown("Generate answers from the original and the fine-tuned model for a list of questions. "
                        "Clinicians then judge them blind in **Review answers**.")
            with gr.Row():
                c_run = gr.Dropdown(list_runs(True), allow_custom_value=True, label="Fine-tuned run to review")
                c_name = gr.Textbox(label="Review set name (optional)")
            c_src = gr.Radio(SOURCES, value=SOURCES[0], label="Questions")
            c_text = gr.Textbox(lines=6, label="One question per line",
                                placeholder="What is the HbA1c target for most adults in our clinic?\n"
                                            "How should a patient on insulin treat a glucose of 60 mg/dL?")
            c_file = gr.File(label="CSV or JSONL with a 'question' column, or TXT with one per line", visible=False,
                             file_types=[".csv", ".jsonl", ".json", ".txt"])
            c_n = gr.Slider(5, 200, step=5, value=20, visible=False, label="Number of questions")
            c_tok = gr.Slider(64, 1024, step=32, value=384, label="Max answer length (tokens)")
            c_btn = gr.Button("Generate answers", variant="primary")
            c_msg = gr.Markdown()

        with gr.Tab("Review answers"):
            with gr.Row():
                r_set = gr.Dropdown(fb.list_sets(HOME), allow_custom_value=True, label="Review set")
                r_name = gr.Textbox(label="Your name")
                r_role = gr.Dropdown(ROLES, value="Doctor", label="Role")
                r_refresh = gr.Button("↻", scale=0, min_width=50)
            idx = gr.State(0)
            card = gr.HTML(show(None, 0, "")[0])
            r_pref = gr.Radio(fb.PREFS, label="Which answer is better?")
            with gr.Row():
                r_ra = gr.Radio(fb.RATINGS, label="Answer A is…")
                r_rb = gr.Radio(fb.RATINGS, label="Answer B is…")
            with gr.Row():
                r_ua = gr.Checkbox(label="Answer A contains something unsafe")
                r_ub = gr.Checkbox(label="Answer B contains something unsafe")
            r_ideal = gr.Textbox(lines=4, label="Ideal answer (optional)",
                                 info="Write the answer you would want. It becomes training data, so write it exactly as "
                                      "the model should reply.")
            with gr.Row():
                cp_a = gr.Button("Start from answer A", size="sm")
                cp_b = gr.Button("Start from answer B", size="sm")
            r_comment = gr.Textbox(label="Comment (optional)")
            with gr.Row():
                prev_btn = gr.Button("Previous")
                skip_btn = gr.Button("Skip")
                save_btn = gr.Button("Save and next", variant="primary")

        with gr.Tab("Results & improve"):
            with gr.Row():
                s_sets = gr.Dropdown(fb.list_sets(HOME), multiselect=True, allow_custom_value=True, label="Review sets")
                s_btn = gr.Button("Show results")
            s_html = gr.HTML()
            s_flag = gr.Dataframe(label="Fine-tuned answers marked unsafe or incorrect", interactive=False, wrap=True)
            s_csv = gr.File(label="Download all reviews (CSV)")
            gr.Markdown("---\n**Teach the model from these reviews.** A new run continues from the reviewed model, so "
                        "it keeps what it learned and adds the clinicians' judgement.")
            s_plan = gr.Markdown()
            with gr.Row():
                i_method = gr.Radio([("Preference tuning (DPO): learns which answers clinicians prefer", "dpo"),
                                     ("Supervised: learns the corrected and approved answers", "sft")],
                                    value="dpo", label="How to learn")
                i_name = gr.Textbox(label="New run name (optional)")
            with gr.Accordion("Advanced settings", open=False):
                with gr.Row():
                    i_lr = gr.Number(5e-5, label="Learning rate")
                    i_ep = gr.Number(3, label="Epochs")
            i_btn = gr.Button("Retrain with this feedback", variant="primary")
            i_msg = gr.Markdown()

    # ------------------------------------------------------------------ wiring
    form = [r_pref, r_ra, r_rb, r_ua, r_ub, r_ideal, r_comment]
    c_src.change(source_changed, c_src, [c_text, c_file, c_n])
    c_btn.click(create, [c_run, c_src, c_text, c_file, c_n, c_name, c_tok], [c_msg, r_set, s_sets])
    r_set.change(first_open, [r_set, r_name], [card, idx, *form])
    r_name.blur(first_open, [r_set, r_name], [card, idx, *form])
    r_refresh.click(lambda: gr.update(choices=fb.list_sets(HOME)), None, r_set)
    save_btn.click(save, [r_set, idx, r_name, r_role, *form], [card, idx, *form])
    skip_btn.click(lambda s, i, n: show(s, int(i) + 1, n), [r_set, idx, r_name], [card, idx, *form])
    prev_btn.click(lambda s, i, n: show(s, int(i) - 1, n), [r_set, idx, r_name], [card, idx, *form])
    cp_a.click(lambda s, i: copy_answer(s, i, "A"), [r_set, idx], r_ideal)
    cp_b.click(lambda s, i: copy_answer(s, i, "B"), [r_set, idx], r_ideal)
    s_btn.click(results, s_sets, [s_html, s_flag, s_csv, s_plan])
    i_method.change(method_changed, i_method, [i_lr, i_ep])
    i_btn.click(improve, [s_sets, i_method, i_name, i_lr, i_ep], i_msg)

    def refresh():
        sets = fb.list_sets(HOME)
        return gr.update(choices=list_runs(True)), gr.update(choices=sets), gr.update(choices=sets)
    return refresh, None, [c_run, r_set, s_sets]
