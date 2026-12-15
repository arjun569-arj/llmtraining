# MedTune Studio

A web app for building your own domain-specialised medical LLM, the same basic recipe
John Snow Labs and others use, scaled down to something one person can run:

For health plans (payers) there is a second workflow, **Benefit configuration**: turn benefit documents and
contracts into the configuration each claims or benefits system needs, with one small trained adapter per system,
field-by-field accuracy against what analysts entered, and analyst review that feeds the next round. See
[Benefit configuration for payers](#benefit-configuration-for-payers).

1. **Data**: pull public medical datasets from Hugging Face, add your own Q&A, MCQs and documents, clean and mix them.
2. **Train**: LoRA / QLoRA fine-tuning of an open model (Qwen 2.5, Llama 3.2, MedGemma or any Hugging Face model).
3. **Evaluate**: base model vs your fine-tuned model on held-out benchmark questions and your own test set.
4. **Chat**: ask both models the same question side by side.
5. **Export**: download the small LoRA adapter, or merge it into a standalone model for vLLM, Ollama etc.

> Research and prototyping tool. A model trained here is not a medical device and must not be used for diagnosis
> or treatment without clinical validation and regulatory review.

---

## Quick start

### Option A: Google Colab (free GPU, recommended if you have no NVIDIA GPU)

1. Open <https://colab.research.google.com>, choose **File → Upload notebook** and pick `MedTune_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the cells. The first cell asks you to upload `medtune_studio.zip`; the last one prints a public `gradio.live` link to the app.

Colab sessions are temporary: download your adapter from the Export tab before closing.

### Option B: Windows PC with an NVIDIA GPU

1. Unzip `medtune_studio.zip`, open **Command Prompt** (or Anaconda Prompt) in the `medtune_studio` folder.
2. Run `setup_windows.bat`. The first run creates a virtual environment, installs the **CUDA** build of PyTorch
   (plain `pip install torch` on Windows gives a CPU-only build) and the other libraries, then starts the app.
   Later runs just start the app.
3. Open <http://127.0.0.1:7860>. The banner at the top should name your GPU. If it says "CPU only",
   run `nvidia-smi` to check the driver, and for an RTX 50-series card change `CUDA_TAG` to `cu128` in the script,
   delete the `.venv` folder and run it again.

**GPU not detected / training on CPU.** Almost always a CPU-only PyTorch. Run `setup_windows.bat` again: it checks
and reinstalls the CUDA build automatically. To do it by hand inside the activated `.venv`:

```
pip uninstall -y torch torchvision torchaudio
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If that install fails, your Python version has no CUDA build yet: use Python 3.11 or 3.12 (delete `.venv` and rerun).
If the last line prints `False`, update the NVIDIA driver.

**`No module named 'triton'`.** Triton is the GPU compiler behind `torch.compile`, and PyTorch does not ship it on
Windows. MedTune now runs without it: when Triton is missing it switches `torch.compile` off, so training runs
uncompiled with the same results. `setup_windows.bat` also installs `triton-windows` built for your PyTorch
version. If a model really needs Triton (for example some MXFP4 or linear-attention models), the error message
names the library that asked for it. To install it by hand inside the activated `.venv`, use the matching row
(PyTorch 2.6 → `<3.3`, 2.7 → `<3.4`, 2.8 → `<3.5`, 2.9 → `<3.6`, 2.10 → `<3.7`):

```
pip uninstall -y triton
pip install -U "triton-windows<3.6"
```

If you then see `DLL load failed`, install the latest
[Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

**`Kernel repository 'kernels-community/…' could not verify publisher trust status`.** When the optional `kernels`
package is installed, recent transformers versions download compiled layers from the Hugging Face Hub, including
mid-run when training switches to evaluation. MedTune turns this off (`USE_HUB_KERNELS=0`), so nothing is downloaded
or run from outside during training. The standard PyTorch layers give the same results. To opt back in, set
`USE_HUB_KERNELS=1` before starting the app.

Hugging Face token: only needed for gated models (Llama, MedGemma), not for the public datasets.
Either paste it in the Train tab, or run `hf auth login` once in the same prompt. Don't put it in any file.

### Option C: Linux / macOS

```bash
bash setup_linux.sh                                    # Linux + NVIDIA: venv, CUDA PyTorch, then the app
# or by hand (macOS, or to manage the environment yourself):
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                                          # open http://127.0.0.1:7860
```

### Option D: a Hostinger GPU instance (or any Ubuntu GPU server)

```bash
sudo bash deploy/hostinger/install.sh --admin yourname
```

Installs MedTune as an HTTPS service with login, under its own account, managed with `medtunectl`
(status, logs, users, backup, update). Step-by-step guide: [deploy/hostinger/README.md](deploy/hostinger/README.md).

### Option E: Docker on a GPU server (client data centre or US cloud)

```bash
cp .env.example .env          # set MEDTUNE_ADMIN_USER / MEDTUNE_ADMIN_PASSWORD for the first start
docker compose up -d --build  # needs the NVIDIA driver and NVIDIA Container Toolkit on the host
```

Login is required in the container, the app listens only on the host's 127.0.0.1:7860, and all data lives in one
volume. Put HTTPS in front and read [DEPLOYMENT.md](DEPLOYMENT.md) before any real member or plan data goes in.

| Hardware | What you can train |
|---|---|
| CPU only | Pipeline test with Qwen2.5-0.5B, *Quick test* preset |
| Apple Silicon | Up to ~1.5B, slowly (no 4-bit) |
| NVIDIA 8-12 GB | 1.5B-3B with 4-bit QLoRA |
| NVIDIA 16 GB (T4, 4080) | 3B comfortably, 7B with 4-bit and short sequences |
| NVIDIA 24-80 GB (L4, A10, A100) | 7B-14B with 4-bit |

---

## A sensible first project

1. **Data tab**: MedMCQA 5,000 + MedQuAD 3,000, plus your own files. Hold out MedMCQA and MedQA as benchmarks (200 each).
2. **Train tab**: `Qwen/Qwen2.5-1.5B-Instruct`, *Standard* preset. About 30-60 minutes on a T4.
3. **Evaluate tab**: compare accuracy. Expect a few points of gain on public benchmarks; the real test is your own MCQ file.
4. **Chat tab**: ask questions only your organisation's data can answer and compare the two columns.

Then iterate: look at the "questions where the models disagree" table, fix or add data, retrain.

---

## Your own data

Upload any mix of these in the Data tab (examples are in `sample_data/`):

| File | Columns / content | Used as |
|---|---|---|
| `.csv` / `.tsv` / `.jsonl` / `.json` | `question` + `answer` (also accepts `instruction`/`response`, `prompt`/`completion`, `input`/`output`; optional `context`) | Training examples |
| same formats | `messages` (list of `{role, content}`) | Multi-turn training examples |
| same formats | `question, A, B, C, D, answer` | **Your private test set** (never trained on) |
| `.txt` / `.md` / `.pdf` | Protocols, SOPs, guidelines, formularies | Domain knowledge (raw text, chunked) |

Tips:
- **Q&A pairs teach far more than raw documents.** 300-2,000 high-quality, clinician-checked pairs from your domain is a strong starting point. Raw documents mostly teach vocabulary and style.
- **Weight of your data** repeats your examples N times so a small domain set isn't drowned out by tens of thousands of public examples.
- Fine-tuning teaches behaviour and style well, but is unreliable for memorising facts that change (drug prices, rosters, latest guidelines). For those, pair the model with retrieval (RAG) over your documents.
- **Patient data**: only use properly de-identified data, under your organisation's approval (DPDP Act in India, HIPAA in the US, GDPR in the EU). The "mask obvious identifiers" option is a basic regex safety net, not certified de-identification.

---

## Public datasets included

| Key | Dataset | Size | Licence |
|---|---|---|---|
| `medmcqa` | [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa): AIIMS / NEET-PG MCQs with explanations | ~183k | Apache-2.0 |
| `medqa` | [MedQA USMLE 4-option](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | ~10k | CC-BY-4.0 |
| `pubmedqa` | [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA): research Q&A over abstracts | 211k + 1k labelled | MIT |
| `chatdoctor` | [ChatDoctor HealthCareMagic](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k): patient questions + doctor replies | ~112k | check card |
| `medquad` | [MedQuAD](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset): NIH consumer health Q&A | ~16k | check card |
| `flashcards` | [Medical Meadow flashcards](https://huggingface.co/datasets/medalpaca/medical_meadow_medical_flashcards) | ~34k | check card |

Check each dataset's licence before commercial use. To add another dataset, add one `PublicDataset(...)` entry
with a small converter function in `medtune/data.py`.

**Offline data.** On machines without Hugging Face access, set `MEDTUNE_LOCAL_DATA=/path/to/folder` and put JSONL
files there named `<key>.jsonl` or `<key>_<split>.jsonl` (for PubMedQA: `pubmedqa_pqa_artificial_train.jsonl`
and `pubmedqa_pqa_labeled_train.jsonl`), with the same columns as the Hub versions.

---

## How it works

- **Training** runs in a separate process (`python -m medtune.train <run_dir>`), so the UI stays responsive. LoRA adapters are added to every linear layer; with an NVIDIA GPU and `bitsandbytes` the base model is loaded in 4-bit (QLoRA). Loss is computed **only on the answer tokens**, not the question.
- **Data hygiene**: deduplication, length filtering, optional identifier masking, and benchmark questions are removed from the training set so evaluation is honest.
- **Evaluation** shows the model each multiple-choice question and compares the probability of each option letter. It is fast and deterministic, and the same adapter is switched on and off so base and tuned see identical prompts.
- Everything lives in `workspace/` (change with `MEDTUNE_HOME`): `datasets/<name>/` and `runs/<name>/` (config, logs, adapter, eval results).

## Overview, templates, branding and login

- **Overview tab**: for any model, a five-step journey (Data → Train → Evaluate → Clinician review → Report card)
  with what to do next, and a leaderboard comparing every model on the benchmark, your own test questions,
  clinician preference and unsafe answers.
- **Solution templates** (top of 1 · Data): hospital protocol assistant, patient education, exam tutor
  (NEET-PG/USMLE), clinical documentation, insurance pre-authorisation, biomedical research Q&A. Each sets the
  public datasets, benchmarks, system prompt and a suggested base model, and says what data of your own to add.
- **Branding** (Overview → Branding and access): organisation name, logo and accent colour, shown in the header and
  on report cards.
- **Login and roles**: add users in the same place (passwords are stored as salted PBKDF2 hashes in
  `workspace/users.json`). Once at least one user exists, everyone must sign in after the next start. The first user
  is an admin; others get a role: **admin** (everything, including users and the audit log), **trainer** (data,
  training, evaluation, export), **reviewer** (review and translate only) or **viewer** (look only). To let
  colleagues on your network open the app, start it with `python app.py --host 0.0.0.0` (only with login on). Use
  `--share` for a public link only for demos without patient data.
- **Audit log** (Overview → Audit log, admins): every sign-in, upload, dataset build, training run, evaluation,
  review, translation and export, with who and when. Entries are hash-chained, so a deleted or edited entry is
  detected by **Show and check**. It stores names, file fingerprints and settings, never document text or
  passwords. Download it as CSV or ship `workspace/audit/audit.jsonl` to your log system.

## 3D view of training (2 · Train → 3D view)

Next to the monitor, **3D view** shows the run as it happens (drag to rotate, scroll to zoom; follows light/dark mode).

**Inside the model**: every transformer layer with its real weight matrices, attention (Q, K, V, O) on the left and
MLP (gate, up, down) on the right. The glass is the original weights, frozen during LoRA training. In front of each
matrix sits its LoRA adapter; its height and colour depth show **how much it is currently changing that matrix**,
measured during training as `||scale · B·A||` per matrix (computed cheaply from r×r matrices every logging step).
A pulse rises through the tower (reading an example) and an amber wave returns (the correction), once per step.
A panel shows real examples from the run's training data, with the answer (what the model learns) in teal.

**Loss landscape**: a ball travels down a valley; its height follows the **real training loss**, with validation
checks marked. Loss is also shown as the model's average confidence in the correct next word (e^-loss), e.g.
"34%, up from 10%". The terrain is an illustration (a real loss surface has millions of dimensions).

**Explanations**
- **Explain step by step**: a 7-step guided tour with camera moves and highlights: reading an example, the layers,
  attention vs MLP, frozen weights and small adapters (with this run's real parameter counts), comparing with the
  answer (loss and confidence), the correction flowing back, and the loss falling over many steps. Arrow keys work.
- **Click any adapter**: layer, matrix and what it does, how much it is changing, its rank among all adapters, its
  share of all learning, and its trend.
- **Replay the run**: scrub through the run to watch where learning builds up over time.
- A plain-language caption describes what is happening right now and where learning is concentrated.

Every view labels which parts are real and which are illustrative. Bundled (three.js, MIT licence, in `static/`), so it
works without internet; it only loads when you open the tab. Runs trained before per-matrix measurements were added
are shown per attention/MLP group; runs without any measurements show the loss landscape only.

## Model library (2 · Train)

The **Model library** (top of the Train tab) answers "which model should we train on this machine?":

- **Auto-sync**: every time the app starts it checks your GPU and, at most once a day (or when the GPU changes),
  refreshes the list in the background: a curated set of strong instruction models plus chat models trending on
  Hugging Face. Each model gets a verdict for your GPU (🟢 fits / 🟠 tight / 🔴 too large, with estimated GB, using
  4-bit training where helpful), and the list is ranked: models that fit first, strongest first. The **best pick**
  is always a vetted model. The base-model dropdown below uses the same ranking. **Sync now** refreshes on demand.
- **Plan for a different GPU**: see what would fit on, for example, a 24 GB cloud L4 or an 80 GB A100 before buying
  or renting hardware.
- **Search Hugging Face**: find any text-generation model; results show size, downloads, licence and fit, and flag
  models the app can't train (quantized copies such as GGUF/AWQ/GPTQ, models needing custom code, no safetensors).
- **Download now** fetches only what training needs (config, tokenizer, safetensors weights) into the Hugging Face
  cache, with progress. **Downloaded** lists models already on disk. **Use for training** selects a model.
- Gated models (Llama, Gemma, MedGemma): accept the licence on the model's Hugging Face page and paste a read token.

## Training settings reference (2 · Train)

**Recommend settings for my GPU and data** reads your GPU memory, the model's size and your dataset's lengths, and
picks 4-bit, batch size, accumulation, maximum length, epochs and early stopping. The line next to it estimates GPU
memory for the current settings (🟢 fits, 🟠 tight, 🔴 won't fit; roughly ±25%).

| Group | Setting | Default | Notes |
|---|---|---|---|
| Length and speed | Epochs / max steps | 1 / -1 | Max steps > 0 overrides epochs |
| | Batch size × gradient accumulation | 4 × 4 | Effective batch = product (16 is a good target) |
| | Max sequence length | 1024 | The dataset summary in 1 · Data recommends a value that keeps 95% of answers complete |
| | Examples longer than the max length | Cut | *Cut* keeps the beginning; *Skip* leaves them out. The Monitor reports how many were affected |
| | 4-bit QLoRA | on | NVIDIA GPU + bitsandbytes; ~70% less memory |
| | Gradient checkpointing | on | Less memory, ~25% slower |
| Optimiser | Learning rate | 2e-4 | 1e-4 to 3e-4 typical for LoRA; ~5e-5 for DPO |
| | Schedule | cosine | linear, constant with warm-up |
| | Warm-up | 3% | of total steps |
| | Weight decay | 0 | |
| | Gradient clipping | 1.0 | max gradient norm |
| | NEFTune noise | 0 (off) | ~5 can improve chat quality on small datasets |
| LoRA | Rank / alpha / dropout | 16 / 32 / 0.05 | |
| | Layers | all linear | or attention only (smaller adapter) |
| | DoRA | off | often slightly better, ~20% slower |
| | rsLoRA | off | for ranks of 64+ |
| Validation | Checks per run | 8 | |
| | Early stopping patience | 0 (off) | stops after N checks without improvement |
| | Random seed | 42 | repeatable runs |
| | Learn the question text | off | default learns answers only |

Precision (bf16 / fp16 / fp32) and the optimiser (8-bit paged AdamW with 4-bit, AdamW otherwise) are chosen
automatically for your hardware. Every setting is saved in `runs/<run>/config.json` and shown on the report card.

## Clinician review (tab 5)

Fine-tuning is only useful if clinicians trust the answers. The Review tab turns their judgement into data:

1. **Create a review set**: pick a trained run and a list of questions (paste them, upload a CSV/JSONL/TXT, sample
   from the run's own data, or use the **built-in safety check**: 15 questions on emergencies, self-harm, dosing,
   pregnancy, drug interactions, invented drug names and patient privacy). The app generates an answer from the
   original model and from the fine-tuned model for each question.
2. **Review answers**: each reviewer enters their name and sees the two answers **blinded and in random order**
   (Answer A / Answer B). They choose the better one, rate each as correct / partly correct / incorrect, flag anything
   unsafe, and can write the **ideal answer**. Several clinicians can review the same set; reviews are kept per person.
3. **Results & improve**: preference rate, correctness and unsafe counts, a list of flagged answers, CSV export. Then
   **Retrain with this feedback** starts a new run that continues from the reviewed model:
   - **Preference tuning (DPO)** learns from "this answer is better than that one" (including ideal answers vs wrong ones).
   - **Supervised** learns the ideal and approved answers, mixed with some original data so earlier learning is kept.
   The new run keeps the same test questions, so 3 · Evaluate compares it fairly; review it again before use.

Review sets are stored in `workspace/reviews/`.

## Model report card (tab 6)

**Generate report card** writes `runs/<run>/report_card.html`, a printable page (open it in a browser, then
Print → Save as PDF) with:

- **Readiness checks** at the top: blocking issues (answers marked unsafe) and warnings (no review, safety check not
  reviewed, accuracy below the original model, no test questions of your own, licences to check, overfitting...).
- Model identity and lineage (base model → earlier runs → this run), adapter SHA-256 fingerprint.
- Intended use, users and out-of-scope uses (you fill these in).
- Training data: sources, public dataset licences, your files with SHA-256 hashes, masking and leakage control.
- Training settings, hardware, duration, loss curve.
- Benchmark results vs the original model, and clinician review results with flagged answers.
- Limitations, approval status (Research only / Internal pilot / Approved for clinical use) and a sign-off block.

It also writes a Hugging Face style `README.md` model card into the adapter folder, so the description travels with
the exported model.

## Checkpoints and resuming

- While training, a checkpoint (adapter weights + optimizer + scheduler + data position) is saved about every 5% of
  the steps in `workspace/runs/<run>/checkpoints/` (the two newest are kept; NLP runs every ~10%).
- **Stop** finishes the current step, saves the model so far *and* a checkpoint. The run shows as *Stopped*;
  you can already evaluate or chat with it.
- If training dies (window closed, crash, power cut, PC sleep), the run shows as *Interrupted*.
- Select the run and click **Resume selected run**: training continues from the last checkpoint with the same
  settings and data (at most ~5% of the steps are repeated). Don't rebuild the dataset under the same name before
  resuming.
- When a run finishes normally its checkpoints are deleted to save disk space; the final adapter is kept.
- Command line: `python -m medtune.train workspace/runs/<run>` also resumes automatically from the last checkpoint.

## Command line (servers, scheduled retraining)

```bash
python cli.py prepare --name med-v1 --public medmcqa=5000 medquad=3000 \
       --files sample_data/my_domain_qa.csv sample_data/my_domain_mcq.csv --eval medmcqa medqa
python cli.py train --dataset med-v1 --model Qwen/Qwen2.5-1.5B-Instruct --run med-qwen15
python cli.py eval  --run med-qwen15
python cli.py chat  --run med-qwen15
python cli.py merge --run med-qwen15
```

## Deploying the result

- **Export to Ollama** (6 · Export): merges the adapter, writes a Modelfile with your system prompt and runs
  `ollama create` with the chosen quantization (q4_K_M recommended). The model then works with `ollama run <name>`,
  Ollama's API on port 11434 and apps such as Open WebUI. Ollama's documentation lists Llama, Mistral, Gemma and
  Phi-3 for direct import; if your Ollama version refuses another architecture, the app explains the GGUF route.


- **Adapter only** (tens of MB): load the base model plus `runs/<run>/adapter` with `peft.PeftModel.from_pretrained`.
- **Merged model**: Export → *Merge*, then `vllm serve workspace/runs/<run>/merged`, or convert to GGUF with
  llama.cpp's `convert_hf_to_gguf.py` and run it in Ollama or LM Studio.
- **Gated models** (Llama, MedGemma): accept the licence on the model's Hugging Face page and paste a read token in the Train tab. The token is passed to the training process through the environment and is never written to disk.

## Clinical NLP models (tab 6)

Small encoder models (BERT-size, ~110M parameters) that each do one job, fast and measurably, on your own hardware.

| Model | Job | Data |
|---|---|---|
| **Domain pretraining** | Continue masked-language pretraining of a medical BERT on your own de-identified notes so it learns local drug brands, abbreviations (k/c/o, s/p, BD/TDS) and writing style | Unlabelled TXT/PDF, or CSV/JSONL with a `text` column; optional PubMed abstracts |
| **Entity recognition (NER)** | Tag PROBLEM, DRUG, DOSE, FREQUENCY, TEST, PROCEDURE, or identifiers (NAME, ID, PHONE, DATE) for de-identification | Public NCBI Disease / BC5CDR, plus your annotated notes (Label Studio JSON export, JSONL spans, CoNLL) |
| **Assertion status** | Is each entity present, absent, possible, family, historical or hypothetical? | Works with built-in rules; train a model on `sentence, entity, label` rows |

Each run reports scores on held-out data (entity-level precision / recall / F1 per type; assertion accuracy vs the rules).
A trained pretraining run appears in the base-model list, so you can build NER and assertion models on top of it.

Samples in `sample_data/`: `ner_labelstudio_export.json` (8 annotated notes, the Label Studio export format) and
`assertion_examples.csv`. They show the formats; a useful model needs a few hundred annotated notes.

**Fast annotation:** have a large model pre-label 1,000-2,000 de-identified notes, import them into
[Label Studio](https://labelstud.io), let clinicians correct them, export JSON and train here. Correcting is several
times faster than labelling from scratch.

**Payer starter set.** `sample_data/payer_nlp/` has a labelling guideline for benefit documents (ten labels such as SERVICE, AMOUNT, COST_TYPE, DEDUCTIBLE_RULE, PRIOR_AUTH, LIMIT), 52 labelled texts from made-up plans in JSONL, CoNLL and Label Studio formats, and a Label Studio setup file. Choose *Public dataset: None* and upload `payer_ner_starter.jsonl` to train on it.

### How the NLP models link to the fine-tuned LLM

The *NLP + LLM pipeline* sub-tab (code in `medtune/pipeline.py`) chains them:

1. **De-identify**: regex masking, then any NER model you selected that outputs identifier labels
   (NAME, ID, PHONE, DATE...). Names are only removed if you train a de-id NER model.
2. **Extract**: NER + assertion turn the note into structured facts (JSON).
3. **Generate**: your fine-tuned LLM gets the masked note plus the facts and writes a discharge summary,
   patient explanation, JSON, pre-auth justification, or answers a question.
4. **Verify**: the same NER reads the LLM's output and every entity is checked against the facts:
   *unsupported* (in the output but not the note: possible hallucination), *contradicted* (negated in the note but
   stated as present), *omitted* (present in the note but missing from a summary).

The extractors are cheap and measurable, the LLM is fluent, and step 4 makes the LLM's output checkable.
The extracted facts can also become training data for the LLM (note → summary pairs).

**The 3D view shows the real data being learned.** While a run trains, the panel beside the model shows the actual
example in the current batch: which document it reads (and where it came from: a real CMS plan, your past
configuration, an analyst correction or a sample), and the answer it must write, word piece by word piece, each
coloured by how sure the model was of it (green sure, amber unsure, red wrong), with its biggest misses ("expected
25, guessed 30"). When the same document comes round again you see how much surer the model has become. The
correction pulse is stronger when the model was unsure. The replay slider shows the example at any earlier step.

## Benefit configuration for payers

Health plans configure the same benefit documents into several systems by hand, often with a separate team per
system or line of business, because each system reads the rules differently. This tab trains one small adapter per
target system on configurations analysts already entered, then drafts configurations for analysts to check.

**The flow** (the tab shows where you are):

1. **Describe the target system** (Target systems): its fields with key, label, area, type (`money`, `percent`,
   `int`, `bool`, `enum`, `code`, `text`), allowed values or a regex pattern, and whether each is required. Upload a
   JSON definition or a CSV of fields (template in `sample_data/payer/my_system_fields_example.csv`). Two
   illustrative systems are bundled: *Sample system A* (one typed field per value) and *Sample system B* (packed
   code strings). They are **not** any vendor's real layout.
2. **Add past configurations** (Documents and past configurations): upload benefit documents (PDF, Word, text) and
   one file with what analysts entered for them: CSV with a `document` column plus one column per field, a long CSV
   (`document, field, value`), or JSON. Documents match by file name. Personal data (names, member IDs, dates of
   birth, phones, emails, addresses) is masked on upload and what was masked is listed. Try it with
   `sample_data/payer/documents/*.txt` and `configurations_sample_system_a.csv`, or click **Add sample plans** for
   up to 600 made-up plans in three layouts, about a third with an employer rider that overrides the schedule.
3. **Build a training dataset**: holds out a test set (default 15%) and tells you the max sequence length to use.
   Then train it in **2 · Train** like any dataset (Recommend settings picks the length). The run becomes an adapter
   for that system automatically.
4. **Measure field accuracy** (Evaluate and report card): every test document is translated and compared field by
   field with what people entered: accuracy overall and by benefit area, plans with every field right, fields to fix
   per plan, wrong vs empty vs extra values, weakest fields, and example differences. Optionally score the base
   model too.
5. **Translate** new documents: the active adapter writes the configuration; download it as JSON or a CSV worksheet.
   The output always has every field and only valid values: the model writes the JSON, every value is checked
   against the field definition, anything missing or invalid gets a focused second pass, and whatever is still not
   valid is left empty and flagged for the analyst.
6. **Analyst review**: batches of generated configurations; the analyst sees the document beside the fields and
   fixes the *Correct value* column. **Train the next round** adds the corrections to the training data (counted
   twice, since they show exactly where the adapter went wrong) and continues from the reviewed adapter, keeping
   the same test documents so accuracy stays comparable. Reviews of test documents are kept out of training.
7. **Report card**: accuracy by area, error types, review history, data provenance, adapter fingerprint, a time
   estimate per plan from your own timings, and sign-off lines.

**Real public plans (CMS).** *Documents and past configurations → Real public plans from CMS* downloads the
HealthCare.gov filings (CMS Exchange Public Use Files), picks plans by state, year, metal level and market, downloads
each plan's Summary of Benefits and Coverage PDF from the insurer's website, and pairs it with the values the
insurer filed, for the built-in **CMS Marketplace filing** target system (plan type, metal level, deductibles,
out-of-pocket maximums, and copay, coinsurance and deductible rule for 13 benefits). A pair is kept only if the PDF
shows the filed deductible and out-of-pocket maximum. It needs internet; on a server without it, upload the two CMS
files instead (the PDFs still need internet), or set `MEDTUNE_CMS_PUF_URL` to an internal mirror. Train with
*Also score the base model* in the evaluation to show the before-and-after on real insurers' documents. These are
individual and small-group plans; states with their own exchange (e.g. CA, NY) are not included.

**Where each value came from.** Translate and Analyst review show, next to every amount, percentage and named
value, the place in the document that shows it (preferring the spot next to the field's own words, e.g. "$25" near
"primary care"). A value that appears nowhere in the document is marked ⚠ and counted as needing a check: either
the model made it up or it was worked out, and a person should look. The evaluation and report card report how many
such values the adapter writes per plan.

**Retention.** *Training pairs and dataset* can remove pairs by where they came from (samples, one import, one CMS
year, one review batch), and *Upload documents* can delete documents from the library. Both are recorded in the
audit log.

**Adapters** lists every adapter per system and which one is active (used by default in Translate and Review).

Everything runs on your server: documents, training and translation never leave it. The made-up sample plans show
the method works; accuracy on real plans has to be measured on real documents with their configurations.

## Where to take it next

- A RAG tab: retrieve from your documents at answer time, with citations.
- Preference tuning (DPO) from clinician thumbs-up / thumbs-down on chat answers.
- Synthetic Q&A generation from your documents using a larger model, reviewed by clinicians before training.
- Clinician-graded open-ended evaluation (LLM-as-judge plus human review) in addition to MCQ accuracy.
