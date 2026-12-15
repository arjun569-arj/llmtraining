"""'Clinical NLP' tab: train small clinical NLP models and connect them to the fine-tuned LLM."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from medtune.nlp import ENCODERS, PUBLIC_NER

ROOT = Path(__file__).resolve().parent

SAMPLE_NOTE = """Patient: Ramesh Kumar, 58 M. UHID 4471-2290. Phone 98450 12345. Admitted 02/11/2026.
K/c/o type 2 diabetes mellitus and hypertension for 10 years.
Presented with fever and burning micturition for 3 days. No chest pain. No vomiting.
Mother had breast cancer.
Urine culture grew E. coli. HbA1c 9.2%. Creatinine 1.1 mg/dL.
Diagnosis: acute pyelonephritis; uncontrolled diabetes. Possible early diabetic nephropathy.
Treated with IV ceftriaxone 1 g OD for 3 days, then switched to oral cefixime 200 mg BD for 7 days.
Metformin 500 mg BD continued. Glimepiride 1 mg OD added. Telmisartan 40 mg OD continued.
Advised to return if fever recurs or if unable to take orally. Review in diabetes clinic after 2 weeks."""

TASK_LABELS = {"Entity recognition (NER)": "ner", "Assertion status": "assertion", "Domain pretraining": "pretrain"}


def build(STATE: dict, poll_run, slug, HOME: Path, list_llm_runs, resume_run=None):
    NLP_DIR = HOME / "nlp_runs"
    NLP_DIR.mkdir(parents=True, exist_ok=True)

    def nlp_runs(task=None, done=True):
        out = []
        for p in sorted(NLP_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not (p / "config.json").exists():
                continue
            t = json.loads((p / "config.json").read_text()).get("task")
            if (task is None or t == task) and (not done or (p / "model" / "config.json").exists()):
                out.append(p.name)
        return out

    def base_choices():
        return [(f"{k} — {v}", k) for k, v in ENCODERS.items()] + \
               [(f"Your pretrained model: {r}", f"run:{r}") for r in nlp_runs("pretrain")]

    def ner_choices():
        return [(f"{r} (your NER model)", f"run:{r}") for r in nlp_runs("ner")]

    def assertion_choices():
        return [("Rules (NegEx-style, no training needed)", "rules")] + \
               [(f"{r} (your assertion model)", f"run:{r}") for r in nlp_runs("assertion")]

    # ------------------------------------------------------------------ training
    def start(task_label, base, public, public_n, pubmed_n, files, epochs, lr, bs, max_len, name):
        if STATE["proc"] and STATE["proc"].poll() is None:
            raise gr.Error(f"'{STATE['run']}' is still training. Wait for it or stop it first.")
        task = TASK_LABELS[task_label]
        run = slug(name or f"{task}-{time.strftime('%m%d-%H%M')}")
        rd = NLP_DIR / run
        if (rd / "config.json").exists():
            raise gr.Error(f"A run named '{run}' already exists.")
        (rd / "uploads").mkdir(parents=True)
        paths = []
        for f in files or []:
            src = Path(f if isinstance(f, str) else f.name)
            dst = rd / "uploads" / src.name
            shutil.copy(src, dst)
            paths.append(str(dst))
        base_path = str(NLP_DIR / base[4:] / "model") if base.startswith("run:") else base
        cfg = dict(task=task, base_model=base_path, files=paths,
                   public=None if task != "ner" or public == "none" else public, public_n=int(public_n),
                   pubmed_n=int(pubmed_n) if task == "pretrain" else 0, epochs=float(epochs),
                   learning_rate=float(lr), batch_size=int(bs), max_len=int(max_len))
        (rd / "config.json").write_text(json.dumps(cfg, indent=2))
        out = open(rd / "stdout.log", "w")
        STATE["proc"] = subprocess.Popen([sys.executable, "-m", "medtune.nlp_train", str(rd)], cwd=ROOT,
                                         stdout=out, stderr=subprocess.STDOUT, env=os.environ.copy())
        STATE["run"] = run
        return f"Started **{run}**", gr.update(choices=nlp_runs(done=False), value=run)

    def task_changed(task_label):
        t = TASK_LABELS[task_label]
        lr = {"ner": 5e-5, "assertion": 3e-5, "pretrain": 5e-5}[t]
        ep = {"ner": 3, "assertion": 4, "pretrain": 2}[t]
        ml = {"ner": 256, "assertion": 128, "pretrain": 512}[t]
        help_ = {
            "ner": "Upload Label Studio JSON exports, JSONL with character spans or tokens/tags, or CoNLL files. "
                   "You can start from a public dataset alone. 20% of your own data is held out for testing.",
            "assertion": "Upload CSV/JSONL with columns `sentence, entity, label` (labels like present, absent, "
                         "possible, family, historical, hypothetical). Without a trained model the app uses rules.",
            "pretrain": "Upload unlabelled, de-identified text from your organisation (notes, discharge summaries, "
                        "reports as TXT/PDF, or CSV/JSONL with a `text` column). No labels needed. Then train NER "
                        "or assertion on top of the result.",
        }[t]
        return (gr.update(visible=t == "ner"), gr.update(visible=t == "ner"), gr.update(visible=t == "pretrain"),
                lr, ep, ml, help_)

    # ------------------------------------------------------------------ results / try it
    def show_eval(run):
        if not run:
            return "Choose a run.", None
        p = NLP_DIR / run / "eval.json"
        if not p.exists():
            return "No evaluation yet (still training, or no test split).", None
        r = json.loads(p.read_text())
        if r["task"] == "ner":
            rows = [{"entity type": k, **v} for k, v in r.get("entity_f1", {}).items()]
            return f"Entity-level scores on {r.get('test_sentences')} held-out sentences:", pd.DataFrame(rows)
        if r["task"] == "assertion":
            rows = [{"label": k, "recall": v} for k, v in r["per_label_recall"].items()]
            return (f"Accuracy **{r['accuracy']:.1%}** on {r['test_examples']} held-out examples "
                    f"(rules alone: {r['rules_accuracy']:.1%}).", pd.DataFrame(rows))
        return f"Perplexity on held-out text: **{r.get('perplexity', '-')}** (lower is better).", None

    def get_analyzer(ner_sel, assertion_sel):
        from medtune.nlp import NLPAnalyzer, resolve_model_path
        ner_sel = [s for s in (ner_sel or []) if s]
        if not ner_sel:
            raise gr.Error("Choose at least one NER model (train one, or paste a Hugging Face NER model id).")
        key = (tuple(ner_sel), assertion_sel)
        if STATE.get("nlp_key") != key:
            STATE["nlp"] = NLPAnalyzer([resolve_model_path(s, NLP_DIR) for s in ner_sel],
                                       None if assertion_sel in (None, "rules") else resolve_model_path(assertion_sel, NLP_DIR))
            STATE["nlp_key"] = key
        return STATE["nlp"]

    def highlight(text, ents):
        return {"text": text, "entities": [
            {"entity": e["label"] + ("" if e.get("assertion") in (None, "present", "-") else f" · {e['assertion']}"),
             "start": e["start"], "end": e["end"]} for e in ents]}

    def ent_table(ents):
        return pd.DataFrame([{k: e.get(k) for k in ("text", "label", "assertion", "score")} for e in ents])

    def try_it(note, ner_sel, assertion_sel):
        an = get_analyzer(ner_sel, assertion_sel)
        ents = an.analyze(note)
        return highlight(note, ents), ent_table(ents)

    # ------------------------------------------------------------------ NLP + LLM pipeline
    def run_pipe(note, ner_sel, assertion_sel, llm_run, task, question, mask, progress=gr.Progress()):
        from medtune.pipeline import run_pipeline
        an = get_analyzer(ner_sel, assertion_sel)
        chat = None
        if llm_run and llm_run != "none":
            if STATE.get("chat_run") != llm_run:
                from medtune.serve import ChatSession
                progress(0.2, desc="Loading the fine-tuned LLM")
                if STATE.get("chat"):
                    STATE["chat"].close()
                STATE["chat"], STATE["chat_run"] = ChatSession(HOME / "runs" / llm_run), llm_run
            chat = STATE["chat"]
        progress(0.5, desc="Extracting, generating and verifying")
        r = run_pipeline(note, an, chat, task, question, mask)
        facts = json.dumps(r["facts"], indent=2, ensure_ascii=False)
        if "output" not in r:
            return highlight(r["masked_note"], r["entities"]), facts, None, None, "NLP only: choose an LLM run to generate text."
        checks = pd.DataFrame(r["checks"]) if r["checks"] else pd.DataFrame([{"issue": "none", "detail": "No problems found"}])
        n = {k: sum(1 for c in r["checks"] if c["issue"] == k) for k in ("unsupported", "contradiction", "omitted")}
        summary = (f"Verification: **{n['unsupported']}** unsupported, **{n['contradiction']}** contradicted, "
                   f"**{n['omitted']}** omitted entities"
                   + (f" · JSON valid: {r['json_valid']}" if "json_valid" in r else ""))
        return (highlight(r["masked_note"], r["entities"]), facts, highlight(r["output"], r["output_entities"]),
                checks, summary)

    # ------------------------------------------------------------------ layout
    with gr.Tabs():
        with gr.Tab("How it works"):
            gr.Markdown("""
Small, fast NLP models (≈110M parameters) each do one job and can be measured precisely. The fine-tuned LLM writes
fluent text. Linked together they give you an accurate, checkable pipeline that runs on your own hardware:

```
clinical note
   │
   ├─► 1. De-identify      NER model trained on PHI labels (+ regex safety net)  → masked note
   ├─► 2. Extract          NER: problems, drugs, doses, tests, procedures
   ├─► 3. Assertion        present / absent / possible / family / historical     → structured facts (JSON)
   │
   ├─► 4. Generate         fine-tuned LLM writes the summary / letter / JSON, given the note + facts
   │
   └─► 5. Verify           the same NER reads the LLM output; every entity is checked against the facts:
                           unsupported (possible hallucination) · contradicted (negated in the note) · omitted
```

**Typical order of work**
1. *Domain pretraining* (optional, recommended): continue training a medical BERT on your own de-identified notes.
2. *Entity recognition*: start from a public dataset (NCBI Disease, BC5CDR) and add your own annotated notes
   (annotate in Label Studio and upload the JSON export). Use your pretrained model as the base.
3. *Assertion status*: works immediately with rules; train a model once you have a few hundred labelled examples.
4. *Pipeline* tab: combine them with an LLM run from tab 2 and check the verification report.
""")

        with gr.Tab("Train"):
            with gr.Row():
                task = gr.Radio(list(TASK_LABELS), value="Entity recognition (NER)", label="Model to train")
                base = gr.Dropdown(base_choices(), value=next(iter(ENCODERS)), allow_custom_value=True,
                                   label="Base encoder (or your pretrained model, or any Hugging Face id)")
            help_md = gr.Markdown(task_changed("Entity recognition (NER)")[-1])
            with gr.Row():
                public = gr.Dropdown([("None", "none")] + [(f"{v['name']} — {v['description']}", k)
                                                           for k, v in PUBLIC_NER.items()],
                                     value="ncbi_disease", label="Public dataset")
                public_n = gr.Slider(0, 20000, step=500, value=0, label="Max public training sentences (0 = all)")
                pubmed_n = gr.Slider(0, 50000, step=1000, value=0, visible=False,
                                     label="Add PubMed abstracts (from PubMedQA) as extra text")
            files = gr.File(file_count="multiple", label="Your files",
                            file_types=[".json", ".jsonl", ".conll", ".bio", ".txt", ".tsv", ".csv", ".md", ".pdf"])
            with gr.Row():
                epochs = gr.Number(3, label="Epochs")
                lr = gr.Number(5e-5, label="Learning rate")
                bs = gr.Slider(4, 64, step=4, value=16, label="Batch size")
                max_len = gr.Slider(64, 512, step=32, value=256, label="Max tokens")
                name = gr.Textbox(label="Run name (optional)")
            with gr.Row():
                start_btn = gr.Button("Start training", variant="primary")
                stop_btn = gr.Button("Stop (saves a checkpoint)", variant="stop")
                resume_btn = gr.Button("Resume selected run")
            with gr.Row():
                watch = gr.Dropdown(nlp_runs(done=False), allow_custom_value=True, label="Watching run")
                refresh = gr.Button("↻", scale=0, min_width=50)
            msg = gr.Markdown()
            import ui_render
            status = gr.HTML(ui_render.monitor_html(None))
            with gr.Accordion("Technical log", open=False):
                tail = gr.Textbox(show_label=False, lines=8)
            timer = gr.Timer(2.0)

        with gr.Tab("Results & try it"):
            with gr.Row():
                ev_run = gr.Dropdown(nlp_runs(), allow_custom_value=True, label="Trained run")
                ev_btn = gr.Button("Show test results")
                rl1 = gr.Button("↻ Refresh model lists")
            ev_md = gr.Markdown()
            ev_table = gr.Dataframe(interactive=False)
            gr.Markdown("---\n**Try it on a note**")
            with gr.Row():
                ner_sel = gr.Dropdown(ner_choices(), multiselect=True, allow_custom_value=True,
                                      label="NER models (combine several, e.g. de-id + clinical)",
                                      info="You can also paste a ready-made Hugging Face NER model id")
                as_sel = gr.Dropdown(assertion_choices(), value="rules", allow_custom_value=True, label="Assertion")
            note = gr.Textbox(SAMPLE_NOTE, lines=10, label="Clinical note")
            try_btn = gr.Button("Analyse", variant="primary")
            hl = gr.HighlightedText(label="Entities", combine_adjacent=False)
            ents = gr.Dataframe(interactive=False)

        with gr.Tab("NLP + LLM pipeline"):
            with gr.Row():
                p_ner = gr.Dropdown(ner_choices(), multiselect=True, allow_custom_value=True, label="NER models")
                p_as = gr.Dropdown(assertion_choices(), value="rules", allow_custom_value=True, label="Assertion")
                p_llm = gr.Dropdown([("None (NLP only)", "none")] + list_llm_runs(True), value="none",
                                    allow_custom_value=True, label="Fine-tuned LLM (from tab 2)")
            with gr.Row():
                p_task = gr.Dropdown(["Discharge summary", "Patient-friendly explanation", "Structured JSON",
                                      "Insurance pre-auth justification", "Answer a question"],
                                     value="Discharge summary", label="Task")
                p_q = gr.Textbox(label="Question (for 'Answer a question')")
                p_mask = gr.Checkbox(True, label="Mask identifiers before the LLM sees the note")
            p_note = gr.Textbox(SAMPLE_NOTE, lines=10, label="Clinical note")
            with gr.Row():
                p_btn = gr.Button("Run pipeline", variant="primary")
                rl2 = gr.Button("↻ Refresh model lists")
            p_sum = gr.Markdown()
            with gr.Row():
                p_hl = gr.HighlightedText(label="1-3 · Masked note with extracted entities", combine_adjacent=False)
                p_facts = gr.Code(label="Structured facts given to the LLM", language="json")
            p_out = gr.HighlightedText(label="4 · LLM output (entities re-extracted for checking)", combine_adjacent=False)
            p_checks = gr.Dataframe(label="5 · Verification", interactive=False, wrap=True)

    # ------------------------------------------------------------------ wiring
    task.change(task_changed, task, [public, public_n, pubmed_n, lr, epochs, max_len, help_md])
    start_btn.click(start, [task, base, public, public_n, pubmed_n, files, epochs, lr, bs, max_len, name], [msg, watch])
    stop_btn.click(lambda r: (Path(NLP_DIR / r / "STOP").touch() if r else None) or "Stop requested.", watch, msg)
    resume_btn.click(lambda r: resume_run(NLP_DIR, r, "medtune.nlp_train"), watch, msg)
    refresh.click(lambda: gr.update(choices=nlp_runs(done=False)), None, watch)
    timer.tick(lambda r: poll_run(NLP_DIR, r), watch, [status, tail])
    watch.change(lambda r: poll_run(NLP_DIR, r), watch, [status, tail])
    ev_btn.click(show_eval, ev_run, [ev_md, ev_table])
    try_btn.click(try_it, [note, ner_sel, as_sel], [hl, ents])
    p_btn.click(run_pipe, [p_note, p_ner, p_as, p_llm, p_task, p_q, p_mask], [p_hl, p_facts, p_out, p_checks, p_sum])

    def refresh_all():
        return (gr.update(choices=base_choices()), gr.update(choices=nlp_runs(done=False)),
                gr.update(choices=nlp_runs()), gr.update(choices=ner_choices()), gr.update(choices=assertion_choices()),
                gr.update(choices=ner_choices()), gr.update(choices=assertion_choices()),
                gr.update(choices=[("None (NLP only)", "none")] + list_llm_runs(True)))
    outs = [base, watch, ev_run, ner_sel, as_sel, p_ner, p_as, p_llm]
    rl1.click(refresh_all, None, outs)
    rl2.click(refresh_all, None, outs)
    # returned to app.py, which registers it on page load
    return refresh_all, None, [base, watch, ev_run, ner_sel, as_sel, p_ner, p_as, p_llm]
