"""Data tab: 'How to format your data' guide with live examples, downloadable templates and a file checker."""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

TEMPLATES = Path(__file__).resolve().parent / "sample_data" / "templates"

FORMATS = [
    ("1 · Question → answer", "1_question_answer.csv", None, """
**Use for:** domain knowledge your team answers repeatedly: clinic protocols, policies, drug and procedure FAQs.

- A CSV (Excel → *Save as CSV UTF-8*) with two columns: `question`, `answer`.
- Also accepted: `instruction`/`response`, `prompt`/`completion`, `input`/`output`, and an optional `context` column.
- **The answer is exactly what the model learns to write.** Make answers complete, correct, and in the tone and
  length you want, the way your best clinician would reply.
"""),
    ("2 · Task: instruction + input → output", "2_instruction_input_output.jsonl", "json", """
**Use for:** teaching the model a *job* on your documents: summarise a note, extract medications as JSON,
triage a patient message, rewrite for patients, draft a pre-auth letter.

- JSONL: one JSON object per line with `instruction` (the job), `input` (the note or text to work on), `output` (the ideal result).
- Keep the instruction wording consistent for the same job; vary the inputs (different patients, writing styles, lengths).
- 200-500 good examples per job is a strong start. Real (de-identified) notes beat invented ones.
- CSV with `instruction,input,output` columns also works.
"""),
    ("3 · Conversations", "3_conversations.jsonl", "json", """
**Use for:** patient-facing or staff-facing assistants where follow-up questions matter.

- JSONL: one conversation per line: `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]}`.
- Roles are `user` and `assistant` (an optional `system` message first). Every assistant reply is learned, using the
  conversation before it as context.
"""),
    ("4 · Test questions (not trained on)", "4_test_questions_mcq.csv", None, """
**Use for:** measuring whether the fine-tuned model is actually better on *your* domain (Evaluate tab).

- CSV columns: `question, A, B, C, D, answer` (answer is the letter; up to 10 options A-J).
- These are **never used for training**. Write them separately from your training data, about topics it covers.
- 50-100+ questions give a reliable score.
"""),
    ("5 · Documents", "5_documents.txt", "markdown", """
**Use for:** protocols, SOPs, guidelines and formularies as raw text (TXT, MD or PDF with selectable text).

- The text is split into ~2,000-character chunks and the model trains to continue it. This teaches vocabulary and
  style, but **much less than Q&A or task examples**. Writing Q&A pairs from your documents works far better.
- Facts that change (prices, rosters, latest guidelines) are better served by retrieval than training.
- Scanned PDFs need OCR first.
"""),
]

CHECKLIST = """
| Goal | Format | How many |
|---|---|---|
| Answer questions about your domain | 1 · Question → answer | 300-2,000 pairs |
| Do a task on documents (summarise, extract, triage, rewrite) | 2 · Task | 200-500 per task |
| Chat with follow-ups | 3 · Conversations | 200+ conversations |
| Measure improvement | 4 · Test questions | 50-100+ (kept separate) |
| Learn vocabulary / style | 5 · Documents | as much as you have |

**Before uploading:** remove patient names and identifiers (the masking option only catches phone numbers, IDs,
emails and dates), have a clinician review the answers, include some examples where the right answer is
"the note doesn't say" or "please see a doctor", and save files as UTF-8. You can mix several files and formats
in one dataset.
"""


def build_guide():
    with gr.Accordion("How to format your data: examples and templates", open=False):
        gr.Markdown(CHECKLIST)
        with gr.Tabs():
            for title, fname, lang, text in FORMATS:
                with gr.Tab(title):
                    gr.Markdown(text)
                    path = TEMPLATES / fname
                    content = path.read_text(encoding="utf-8") if path.exists() else "(template missing)"
                    gr.Code(content, language=lang, label=f"Example: {fname}", interactive=False, max_lines=18,
                            wrap_lines=True)
                    gr.File(value=str(path) if path.exists() else None, label="Download this template",
                            interactive=False)


def check_files(files, system_prompt):
    from medtune.data import inspect_user_file
    if not files:
        raise gr.Error("Upload one or more files first.")
    lines, rows = [], []
    for f in files:
        p = f if isinstance(f, str) else f.name
        try:
            r = inspect_user_file(p, system_prompt.strip() or None)
        except Exception as e:
            lines.append(f"**{Path(p).name}**: could not be read ({e}). Check the format and that it is saved as UTF-8.")
            continue
        lines.append(f"**{r['note']}**\n" + "".join(f"\n- ⚠️ {w}" for w in r["warnings"]))
        rows += [{"file": Path(p).name, **x} for x in r["preview"]]
    return "\n\n".join(lines), pd.DataFrame(rows)
