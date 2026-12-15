"""Train clinical NLP models in a separate process:

    python -m medtune.nlp_train workspace/nlp_runs/<run>

config.json "task" is one of:
  pretrain   - continue masked-language-model pretraining on your own text (domain adaptation)
  ner        - entity recognition (token classification)
  assertion  - present / absent / possible / family / historical ... for an entity in context

Outputs go to <run>/model (a normal Hugging Face model folder) and <run>/eval.json.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

from .train import write_status

DEFAULTS = dict(task="ner", base_model="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
                files=[], public=None, public_n=0, pubmed_n=0, epochs=3.0, learning_rate=5e-5,
                batch_size=16, max_len=256, seed=42, val_fraction=0.1, test_fraction=0.1)


def _split(rows, cfg):
    rng = random.Random(cfg["seed"])
    rows = list(rows)
    rng.shuffle(rows)
    n = len(rows)
    nt = int(n * cfg["test_fraction"]) if n >= 20 else 0
    nv = int(n * cfg["val_fraction"]) if n >= 20 else 0
    return rows[nt + nv:], rows[nt:nt + nv], rows[:nt]


def main(run_dir: str):
    run_dir = Path(run_dir)
    cfg = {**DEFAULTS, **json.loads((run_dir / "config.json").read_text())}
    log_fh = open(run_dir / "log.jsonl", "a", encoding="utf-8")

    def log(**kw):
        log_fh.write(json.dumps({"time": time.time(), **kw}) + "\n")
        log_fh.flush()

    try:
        import torch
        from datasets import Dataset
        from transformers import (AutoModelForMaskedLM, AutoModelForSequenceClassification,
                                  AutoModelForTokenClassification, AutoTokenizer,
                                  DataCollatorForLanguageModeling, DataCollatorForTokenClassification,
                                  DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments,
                                  set_seed)

        from . import nlp
        from .data import chunk_text, read_document
        from .modeling import device_info

        set_seed(cfg["seed"])
        task = cfg["task"]
        info = device_info()
        write_status(run_dir, state="loading", message="Preparing data")
        tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        log(event="setup", device=info, config=cfg)

        # ------------------------------------------------------------------ data
        if task == "pretrain":
            texts = []
            for f in cfg["files"]:
                p = Path(f)
                if p.suffix.lower() in (".csv", ".jsonl", ".json"):
                    from .data import _norm_keys, _read_table
                    for r in map(_norm_keys, _read_table(p)):
                        t = next((str(r[k]) for k in ("text", "note", "document", "content", "body") if r.get(k)), "")
                        texts += chunk_text(t) if len(t) > 2000 else ([t] if len(t) > 50 else [])
                else:
                    texts += chunk_text(read_document(p))
            if cfg["pubmed_n"]:
                from .data import PUBLIC_DATASETS, _iter_hub, _pubmedqa_context
                d = PUBLIC_DATASETS["pubmedqa"]
                for r in _iter_hub(d.hub_id, "pqa_unlabeled", "train", int(cfg["pubmed_n"]), cfg["seed"], "pubmedqa"):
                    texts.append(_pubmedqa_context(r) + " " + (r.get("long_answer") or ""))
            if not texts:
                raise RuntimeError("No text to pretrain on. Upload notes/documents or add PubMed abstracts.")
            train, val, _ = _split(texts, {**cfg, "test_fraction": 0})
            enc = lambda xs: Dataset.from_dict(tok(xs, truncation=True, max_length=int(cfg["max_len"])))
            train_ds, val_ds = enc(train), enc(val) if val else None
            model = AutoModelForMaskedLM.from_pretrained(cfg["base_model"])
            collator = DataCollatorForLanguageModeling(tok, mlm_probability=0.15)
            test = []
            log(event="data", train=len(train), val=len(val))

        elif task == "ner":
            rows = []
            for f in cfg["files"]:
                rows += nlp.parse_ner_file(f)
            own_train, own_val, own_test = _split(rows, cfg)
            pub = {"train": [], "validation": [], "test": []}
            if cfg["public"]:
                n = int(cfg["public_n"]) or None
                for split in pub:
                    pub[split] = nlp.load_public_ner(cfg["public"], split, n if split == "train" else None, cfg["seed"])
            train, val, test = own_train + pub["train"], own_val + pub["validation"], own_test + pub["test"]
            if not train:
                raise RuntimeError("No NER training data. Choose a public dataset or upload annotated files.")
            ent_types = sorted({t[2:] for r in train + val + test for t in r["tags"] if t != "O"})
            labels = ["O"] + [f"{p}-{e}" for e in ent_types for p in ("B", "I")]
            l2i = {l: i for i, l in enumerate(labels)}

            def enc_ner(rows_):
                ids, lab = [], []
                for r in rows_:
                    e = tok(r["tokens"], is_split_into_words=True, truncation=True, max_length=int(cfg["max_len"]))
                    prev, ls = None, []
                    for w in e.word_ids():
                        if w is None:
                            ls.append(-100)
                        else:
                            t = r["tags"][w] if r["tags"][w] in l2i else "O"
                            if w == prev and t.startswith("B-"):
                                t = "I-" + t[2:]           # continuation sub-tokens
                            ls.append(l2i[t])
                        prev = w
                    ids.append(e)
                    lab.append(ls)
                return Dataset.from_dict({"input_ids": [e["input_ids"] for e in ids],
                                          "attention_mask": [e["attention_mask"] for e in ids], "labels": lab})
            train_ds, val_ds = enc_ner(train), enc_ner(val) if val else None
            model = AutoModelForTokenClassification.from_pretrained(
                cfg["base_model"], num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i,
                ignore_mismatched_sizes=True)
            collator = DataCollatorForTokenClassification(tok)
            log(event="data", train=len(train), val=len(val), test=len(test), labels=labels)

        elif task == "assertion":
            rows = []
            for f in cfg["files"]:
                rows += nlp.parse_assertion_file(f)
            if len(rows) < 10:
                raise RuntimeError("Need at least 10 labelled assertion rows (sentence, entity, label).")
            train, val, test = _split(rows, cfg)
            labels = sorted({r["label"] for r in rows})
            l2i = {l: i for i, l in enumerate(labels)}
            tok.add_special_tokens({"additional_special_tokens": ["[E]", "[/E]"]})
            enc = lambda xs: Dataset.from_dict({**tok([x["text"] for x in xs], truncation=True,
                                                      max_length=int(cfg["max_len"])),
                                                "labels": [l2i[x["label"]] for x in xs]})
            train_ds, val_ds = enc(train), enc(val) if val else None
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg["base_model"], num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i,
                ignore_mismatched_sizes=True)
            model.resize_token_embeddings(len(tok))
            collator = DataCollatorWithPadding(tok)
            log(event="data", train=len(train), val=len(val), test=len(test), labels=labels)
        else:
            raise ValueError(f"Unknown task {task}")

        total = sum(p.numel() for p in model.parameters())
        log(event="params", trainable=total, total=total, train=len(train_ds), qlora=False)

        # ------------------------------------------------------------------ train
        steps = max(1, math.ceil(len(train_ds) / int(cfg["batch_size"])) * float(cfg["epochs"]))
        eval_every = max(10, int(steps // 8))

        class Progress(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs:
                    log(event="log", step=state.global_step,
                        **{k: v for k, v in logs.items() if isinstance(v, (int, float))})
                    if torch.cuda.is_available():
                        log(event="gpu", gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

            first_step = None

            def on_step_end(self, args, state, control, **kw):
                if self.first_step is None:
                    self.first_step = state.global_step - 1
                done = state.global_step / max(1, state.max_steps)
                el = time.time() - start
                rate = (state.global_step - self.first_step) / el if el > 0 else 0
                eta = (state.max_steps - state.global_step) / rate if rate > 0 else None
                write_status(run_dir, state="training", step=state.global_step, total_steps=state.max_steps,
                             progress=round(done, 4), eta_seconds=round(eta) if eta else None,
                             message=f"Step {state.global_step}/{state.max_steps}")
                if (run_dir / "STOP").exists():
                    control.should_training_stop = True
                    control.should_save = True

        args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"), per_device_train_batch_size=int(cfg["batch_size"]),
            per_device_eval_batch_size=int(cfg["batch_size"]), learning_rate=float(cfg["learning_rate"]),
            num_train_epochs=float(cfg["epochs"]), warmup_steps=int(0.06 * steps), weight_decay=0.01,
            lr_scheduler_type="linear", logging_steps=max(1, min(20, int(steps // 20))),
            eval_strategy="steps" if val_ds else "no", eval_steps=eval_every, save_strategy="steps",
            save_steps=max(20, int(steps // 10)), save_total_limit=2,
            fp16=info["device"] == "cuda", report_to=[], seed=int(cfg["seed"]),
            dataloader_num_workers=0, use_cpu=info["device"] == "cpu")
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=collator, callbacks=[Progress()])
        from transformers.trainer_utils import get_last_checkpoint
        ckpt_dir = run_dir / "checkpoints"
        last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
        start = time.time()
        if last:
            log(event="resume", step=int(Path(last).name.split("-")[-1]), checkpoint=Path(last).name)
        write_status(run_dir, state="training", progress=0.0,
                     message=f"Resumed from {Path(last).name}" if last else "Training started")
        trainer.train(resume_from_checkpoint=last)
        stopped = (run_dir / "STOP").exists()
        model.save_pretrained(run_dir / "model")
        tok.save_pretrained(run_dir / "model")

        # ------------------------------------------------------------------ evaluate on the held-out test set
        write_status(run_dir, state="evaluating", message="Evaluating on the test set")
        result: dict = {"task": task}
        model.eval()
        dev = next(model.parameters()).device
        if task == "pretrain":
            if val_ds:
                el = trainer.evaluate()["eval_loss"]
                result["perplexity"] = round(math.exp(min(el, 20)), 2)
        elif task == "ner" and test:
            gold, pred = [], []
            i2l = model.config.id2label
            for r in test:
                e = tok(r["tokens"], is_split_into_words=True, truncation=True,
                        max_length=int(cfg["max_len"]), return_tensors="pt").to(dev)
                with torch.no_grad():
                    p = model(**e).logits[0].argmax(-1).tolist()
                words = ["O"] * len(r["tokens"])
                seen = set()
                for j, w in enumerate(e.word_ids()):
                    if w is not None and w not in seen:
                        words[w] = i2l[p[j]]
                        seen.add(w)
                gold.append([t if t[2:] in {l[2:] for l in labels} else "O" for t in r["tags"]])
                pred.append(words)
            result["entity_f1"] = nlp.entity_f1(gold, pred)
            result["test_sentences"] = len(test)
        elif task == "assertion" and test:
            correct, per = 0, {}
            for r in test:
                e = tok(r["text"], truncation=True, max_length=int(cfg["max_len"]), return_tensors="pt").to(dev)
                with torch.no_grad():
                    p = model.config.id2label[model(**e).logits[0].argmax().item()]
                correct += p == r["label"]
                st = per.setdefault(r["label"], [0, 0])
                st[0] += p == r["label"]
                st[1] += 1
            result["accuracy"] = round(correct / len(test), 4)
            result["per_label_recall"] = {k: round(a / b, 4) for k, (a, b) in per.items()}
            # how the rule-based fallback does on the same test set, for comparison
            rule_ok = 0
            for r in test:
                t = r["text"]
                s = t.index("[E] ")
                e_ = t.index(" [/E]")
                plain = t[:s] + t[s + 4:e_] + t[e_ + 5:]
                rule_ok += nlp.assert_rules(plain, s, e_ - 4) == r["label"]
            result["rules_accuracy"] = round(rule_ok / len(test), 4)
            result["test_examples"] = len(test)
        (run_dir / "eval.json").write_text(json.dumps(result, indent=2))
        log(event="final_eval", **{k: v for k, v in result.items() if isinstance(v, (int, float))})
        if stopped:
            st = trainer.state
            write_status(run_dir, state="stopped", step=st.global_step, progress=round(st.global_step / st.max_steps, 4),
                         eta_seconds=None, message=f"Stopped at step {st.global_step}; model and checkpoint saved")
        else:
            import shutil
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            write_status(run_dir, state="done", progress=1.0, eta_seconds=None,
                         minutes=round((time.time() - start) / 60, 1), message="Training complete; model saved")
        log(event="done")
    except Exception as e:
        log(event="error", error=str(e), trace=traceback.format_exc())
        write_status(run_dir, state="error", message=f"{type(e).__name__}: {e}")
        raise
    finally:
        log_fh.close()


if __name__ == "__main__":
    main(sys.argv[1])
