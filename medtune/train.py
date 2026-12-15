"""LoRA / QLoRA supervised fine-tuning.

Run as a separate process so the UI stays responsive:

    python -m medtune.train runs/<run_name>

The run folder must contain config.json (written by the UI or cli.py). Progress is
written to log.jsonl and status.json; creating a file named STOP ends training early
(the adapter trained so far is still saved).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

DEFAULTS = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "data_dir": None,           # folder with train.jsonl / val.jsonl
    "load_4bit": True,          # QLoRA when a CUDA GPU + bitsandbytes are present
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "learning_rate": 2e-4,
    "epochs": 1.0,
    "max_steps": -1,            # > 0 overrides epochs
    "batch_size": 4,
    "grad_accum": 4,
    "max_seq_len": 1024,
    "warmup_ratio": 0.03,
    "gradient_checkpointing": True,
    "seed": 42,
    "method": "sft",            # "sft" (examples) or "dpo" (clinician preferences: chosen vs rejected answer)
    "init_adapter": None,       # continue from an existing run's adapter instead of a fresh LoRA
    "dpo_beta": 0.1,
    # extra settings (all optional)
    "target_modules": "all-linear",   # "all-linear" or "attention"
    "use_dora": False,                # weight-decomposed LoRA: often a little better, ~20% slower
    "use_rslora": False,              # rank-stabilised scaling: helps at high ranks (64+)
    "lr_scheduler": "cosine",         # cosine / linear / constant_with_warmup
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "neftune_alpha": 0.0,             # >0 adds noise to embeddings during training (NEFTune), e.g. 5
    "early_stopping_patience": 0,     # stop after N evaluations without validation improvement (0 = off)
    "evals_per_run": 8,               # how many validation checks during training
    "train_on_prompt": False,         # also learn the question text (normally only the answer is learned)
    "overlength": "cut",              # examples longer than max_seq_len: "cut" (keep the start) or "skip"
}


def read_status(run_dir: Path) -> dict:
    """Read status.json, tolerating a write in progress."""
    path = run_dir / "status.json"
    for _ in range(5):
        try:
            return json.loads(path.read_text()) if path.exists() else {}
        except (json.JSONDecodeError, OSError):
            time.sleep(0.05)
    return {}


def write_status(run_dir: Path, **kw):
    """Atomic update (write a temp file, then swap it in) so readers never see half a file."""
    import os
    path = run_dir / "status.json"
    cur = read_status(run_dir)
    cur.update(kw, updated=time.time())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=2))
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:        # Windows: the UI may be reading the file at this instant
            time.sleep(0.05 * (i + 1))


def tokenize_record(rec: dict, tok, max_len: int, train_on_prompt: bool = False) -> dict | None:
    from .modeling import render_prompt
    eos = tok.eos_token or ""
    if "text" in rec:
        full = tok(rec["text"] + eos, add_special_tokens=True)["input_ids"]
        ids = full[:max_len]
        return {"input_ids": ids, "labels": list(ids), "cut": len(full) > max_len}

    msgs = rec["messages"]
    prompt = render_prompt(tok, msgs[:-1])
    try:
        full = tok.apply_chat_template(msgs, tokenize=False)
        if not full.startswith(prompt):
            raise ValueError
    except Exception:
        full = prompt + msgs[-1]["content"] + eos
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    all_ids = tok(full, add_special_tokens=False)["input_ids"]
    cut = len(all_ids) > max_len
    f_ids = all_ids[:max_len]
    n_prompt = min(len(p_ids), len(f_ids))
    if n_prompt >= len(f_ids):     # answer truncated away entirely
        return None
    if train_on_prompt:
        return {"input_ids": f_ids, "labels": list(f_ids), "cut": cut}
    labels = [-100] * n_prompt + f_ids[n_prompt:]   # loss only on the answer
    return {"input_ids": f_ids, "labels": labels, "cut": cut}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            attn[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}


class PairCollator:
    """Pads chosen and rejected sequences of a preference pair separately."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        out = {}
        for side in ("c", "r"):
            n = max(len(b[f"{side}_ids"]) for b in batch)
            ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
            lab = torch.full((len(batch), n), -100, dtype=torch.long)
            att = torch.zeros((len(batch), n), dtype=torch.long)
            for i, b in enumerate(batch):
                L = len(b[f"{side}_ids"])
                ids[i, :L] = torch.tensor(b[f"{side}_ids"])
                lab[i, :L] = torch.tensor(b[f"{side}_labels"])
                att[i, :L] = 1
            out.update({f"{side}_ids": ids, f"{side}_labels": lab, f"{side}_attn": att})
        for k in ("ref_c", "ref_r"):
            if k in batch[0]:
                out[k] = torch.tensor([b[k] for b in batch], dtype=torch.float32)
        return out


def sequence_logp(model, ids, attn, labels):
    """Sum of log-probabilities of the answer tokens (labels != -100)."""
    import torch
    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
    tgt = labels[:, 1:]
    mask = tgt != -100
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def lora_layer_norms(model) -> dict | None:
    """How much each layer's adapter changes the original weights: ||scale * B @ A|| per layer, split into
    attention and MLP. Uses ||BA||_F^2 = trace((B^T B)(A A^T)), which only needs r x r matrices (cheap)."""
    import re
    import torch
    attn: dict[int, float] = {}
    mlp: dict[int, float] = {}
    per_mod: dict[str, dict[int, float]] = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            la, lb = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None)
            if not la or "default" not in la:
                continue
            m = re.search(r"layers\.(\d+)\.", name)
            if not m:
                continue
            A = la["default"].weight.float()
            B = lb["default"].weight.float()
            sc = float(mod.scaling.get("default", 1.0)) if hasattr(mod, "scaling") else 1.0
            n2 = torch.trace((B.T @ B) @ (A @ A.T)).item() * sc * sc
            i = int(m.group(1))
            bucket = attn if re.search(r"q_proj|k_proj|v_proj|o_proj|qkv|attn|query|key|value", name) else mlp
            bucket[i] = bucket.get(i, 0.0) + max(n2, 0.0)
            kind = name.split(".")[-1]
            per_mod.setdefault(kind, {})[i] = max(n2, 0.0)
    if not attn and not mlp:
        return None
    n = max(list(attn) + list(mlp)) + 1
    return {"attn": [round(attn.get(i, 0.0) ** 0.5, 6) for i in range(n)],
            "mlp": [round(mlp.get(i, 0.0) ** 0.5, 6) for i in range(n)],
            "mods": {k: [round(v.get(i, 0.0) ** 0.5, 6) for i in range(n)] for k, v in per_mod.items()}}


def main(run_dir: str):
    run_dir = Path(run_dir)
    cfg = {**DEFAULTS, **json.loads((run_dir / "config.json").read_text())}
    write_status(run_dir, state="loading", message="Loading model and data")
    log_fh = open(run_dir / "log.jsonl", "a", encoding="utf-8")

    def log(**kw):
        log_fh.write(json.dumps({"time": time.time(), **kw}) + "\n")
        log_fh.flush()

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
        from transformers.trainer_utils import get_last_checkpoint

        from .data import read_jsonl
        from .modeling import bnb_available, device_info, load_model, load_tokenizer

        set_seed(cfg["seed"])
        info = device_info()
        use_4bit = bool(cfg["load_4bit"]) and bnb_available()
        import peft as _peft
        import transformers as _tf
        log(event="setup", device=info, qlora=use_4bit, config=cfg,
            versions={"torch": torch.__version__, "transformers": _tf.__version__, "peft": _peft.__version__})

        tok = load_tokenizer(cfg["base_model"])
        tok.padding_side = "right"
        data_dir = Path(cfg["data_dir"])
        dpo = cfg["method"] == "dpo"
        train_rows = read_jsonl(data_dir / ("pairs.jsonl" if dpo else "train.jsonl"))
        val_rows = read_jsonl(data_dir / ("pairs_val.jsonl" if dpo else "val.jsonl"))
        if not train_rows:
            raise RuntimeError(f"No training data in {data_dir}. Build a dataset first.")

        def encode(rows):
            if not dpo:
                out = [tokenize_record(r, tok, cfg["max_seq_len"], bool(cfg["train_on_prompt"])) for r in rows]
                for i, o in enumerate(out):
                    if o:
                        o["_rid"] = i                       # which data row this came from (for the live 3D view)
                no_room = sum(1 for o in out if o is None)      # question alone fills the max length: nothing to learn
                out = [o for o in out if o]
                cut_flags = [o.pop("cut", False) for o in out]
                stats_cut.append(sum(cut_flags) + no_room)
                if cfg["overlength"] == "skip":
                    out = [o for o, c in zip(out, cut_flags) if not c]
                return out
            out = []
            for r in rows:
                c = tokenize_record({"messages": r["messages"] + [{"role": "assistant", "content": r["chosen"]}]},
                                    tok, cfg["max_seq_len"])
                j = tokenize_record({"messages": r["messages"] + [{"role": "assistant", "content": r["rejected"]}]},
                                    tok, cfg["max_seq_len"])
                if c and j:
                    was_cut = c.get("cut") or j.get("cut")
                    if was_cut and cfg["overlength"] == "skip":
                        continue
                    out.append({"c_ids": c["input_ids"], "c_labels": c["labels"],
                                "r_ids": j["input_ids"], "r_labels": j["labels"]})
            return out

        stats_cut: list[int] = []
        train_tok, val_tok = encode(train_rows), encode(val_rows)
        # find the data row behind a batch from its tokens, without passing extra columns through the model
        watch_rows = {}
        for x in train_tok:
            if "_rid" in x:
                watch_rows[(len(x["input_ids"]), tuple(x["input_ids"][-24:]))] = x["_rid"]
        for x in train_tok + val_tok:
            x.pop("_rid", None)
        n_tokens = sum(len(x.get("input_ids", x.get("c_ids", []))) for x in train_tok)
        n_cut = stats_cut[0] if stats_cut else 0
        log(event="data", train=len(train_tok), val=len(val_tok), train_tokens=n_tokens,
            overlength=n_cut, overlength_mode=cfg["overlength"], total_examples=len(train_rows),
            max_seq_len=int(cfg["max_seq_len"]))
        if not train_tok:
            raise RuntimeError("Every training example is longer than the max sequence length and 'skip' was chosen. "
                               "Raise Max sequence length, or choose 'cut' for long examples.")

        model = load_model(cfg["base_model"], load_4bit=use_4bit, for_training=True)
        gc = bool(cfg["gradient_checkpointing"]) and info["device"] == "cuda"
        if use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc)
        elif gc:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        if cfg.get("init_adapter"):
            from peft import PeftModel           # continue training an existing run's adapter
            model = PeftModel.from_pretrained(model, cfg["init_adapter"], is_trainable=True)
        else:
            targets = "all-linear"
            if cfg["target_modules"] == "attention":
                names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
                targets = sorted(names & {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "out_proj",
                                          "Wqkv", "query_key_value", "dense"}) or "all-linear"
            lora = LoraConfig(r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
                              lora_dropout=float(cfg["lora_dropout"]), target_modules=targets,
                              use_dora=bool(cfg["use_dora"]), use_rslora=bool(cfg["use_rslora"]),
                              task_type="CAUSAL_LM", bias="none")
            model = get_peft_model(model, lora)
        for p in model.parameters():           # train adapters in fp32 for stability
            if p.requires_grad:
                p.data = p.data.float()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        log(event="params", trainable=trainable, total=total,
            layers=getattr(getattr(model, "config", None), "num_hidden_layers", None))

        if dpo:
            # reference = the model before this run; its scores are computed once, up front
            write_status(run_dir, state="loading", message="Scoring the reference answers")
            model.eval()
            coll = PairCollator(tok.pad_token_id)
            dev = next(model.parameters()).device
            with torch.no_grad():
                for rows_ in (train_tok, val_tok):
                    for i in range(0, len(rows_), 4):
                        chunk = rows_[i:i + 4]
                        b = {k: v.to(dev) for k, v in coll(chunk).items()}
                        rc = sequence_logp(model, b["c_ids"], b["c_attn"], b["c_labels"]).tolist()
                        rr = sequence_logp(model, b["r_ids"], b["r_attn"], b["r_labels"]).tolist()
                        for x, a, z in zip(chunk, rc, rr):
                            x["ref_c"], x["ref_r"] = a, z
            model.train()

        steps_per_epoch = math.ceil(len(train_tok) / (cfg["batch_size"] * cfg["grad_accum"]))
        total_steps = cfg["max_steps"] if cfg["max_steps"] and cfg["max_steps"] > 0 else \
            max(1, int(steps_per_epoch * cfg["epochs"]))
        eval_every = max(5, total_steps // max(1, int(cfg["evals_per_run"])))

        class Progress(TrainerCallback):
            best, bad = float("inf"), 0

            def on_evaluate(self, args, state, control, metrics=None, **kw):
                patience = int(cfg["early_stopping_patience"])
                v = (metrics or {}).get("eval_loss")
                if not patience or v is None:
                    return
                if v < self.best - 1e-4:
                    self.best, self.bad = v, 0
                else:
                    self.bad += 1
                    if self.bad >= patience:
                        control.should_training_stop = True
                        log(event="early_stop", step=state.global_step, best_eval_loss=self.best)

            def on_log(self, args, state, control, logs=None, **kw):
                if logs and "loss" in logs and kw.get("model") is not None:
                    try:
                        norms = lora_layer_norms(kw["model"])
                        if norms:
                            log(event="lora", step=state.global_step, **norms)
                    except Exception:
                        pass
                if logs:
                    log(event="log", step=state.global_step, **{k: v for k, v in logs.items()
                                                                   if isinstance(v, (int, float))})
                    if torch.cuda.is_available():
                        log(event="gpu", gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

            first_step = None

            def on_step_end(self, args, state, control, **kw):
                if self.first_step is None:          # after a resume, time only the steps done in this session
                    self.first_step = state.global_step - 1
                elapsed = time.time() - start
                done = state.global_step / max(1, state.max_steps)
                rate = (state.global_step - self.first_step) / elapsed if elapsed > 0 else 0
                eta = (state.max_steps - state.global_step) / rate if rate > 0 else None
                write_status(run_dir, state="training", step=state.global_step, total_steps=state.max_steps,
                             progress=round(done, 4), eta_seconds=round(eta) if eta else None,
                             message=f"Step {state.global_step}/{state.max_steps}")
                if (run_dir / "STOP").exists():
                    control.should_training_stop = True
                    control.should_save = True        # write a checkpoint so the run can be resumed
                    log(event="stopped_by_user", step=state.global_step)

        args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"),
            per_device_train_batch_size=int(cfg["batch_size"]),
            per_device_eval_batch_size=int(cfg["batch_size"]),
            gradient_accumulation_steps=int(cfg["grad_accum"]),
            learning_rate=float(cfg["learning_rate"]),
            num_train_epochs=float(cfg["epochs"]),
            max_steps=int(cfg["max_steps"]) if cfg["max_steps"] and cfg["max_steps"] > 0 else -1,
            warmup_steps=int(total_steps * float(cfg["warmup_ratio"])),
            lr_scheduler_type=cfg["lr_scheduler"],
            weight_decay=float(cfg["weight_decay"]),
            max_grad_norm=float(cfg["max_grad_norm"]),
            neftune_noise_alpha=float(cfg["neftune_alpha"]) or None,
            logging_steps=max(1, min(10, total_steps // 20)),
            eval_strategy="steps" if val_tok else "no",
            eval_steps=eval_every,
            save_strategy="steps",
            save_steps=max(10, total_steps // 20),     # a checkpoint every ~5% of the run
            save_total_limit=2,                         # keep two in case the newest is half-written
            bf16=info["device"] == "cuda" and info["bf16"],
            fp16=info["device"] == "cuda" and not info["bf16"],
            optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
            gradient_checkpointing=False,   # handled above
            report_to=[],
            seed=int(cfg["seed"]),
            dataloader_num_workers=0,
            remove_unused_columns=False,
            use_cpu=info["device"] == "cpu",
        )
        if dpo:
            beta = float(cfg["dpo_beta"])

            class PrefTrainer(Trainer):
                """Direct Preference Optimisation: raise the chosen answer's likelihood relative to the rejected
                one, measured against the reference model."""
                stats: list = []

                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    pc = sequence_logp(model, inputs["c_ids"], inputs["c_attn"], inputs["c_labels"])
                    pr = sequence_logp(model, inputs["r_ids"], inputs["r_attn"], inputs["r_labels"])
                    z = beta * ((pc - inputs["ref_c"]) - (pr - inputs["ref_r"]))
                    loss = -torch.nn.functional.logsigmoid(z).mean()
                    if model.training:
                        self.stats.append(((z > 0).float().mean().item(), z.mean().item() / beta))
                    return (loss, {"logits": z}) if return_outputs else loss

                def log(self, logs, *a, **k):
                    if self.stats and "loss" in logs:
                        logs["preference_accuracy"] = sum(s[0] for s in self.stats) / len(self.stats)
                        logs["preference_margin"] = sum(s[1] for s in self.stats) / len(self.stats)
                        self.stats.clear()
                    super().log(logs, *a, **k)

            args.label_names = ["c_labels"]
            args.prediction_loss_only = True
            trainer = PrefTrainer(model=model, args=args, train_dataset=Dataset.from_list(train_tok),
                                  eval_dataset=Dataset.from_list(val_tok) if val_tok else None,
                                  data_collator=PairCollator(tok.pad_token_id), callbacks=[Progress()])
            trainer.model_accepts_loss_kwargs = False   # our loss is a batch mean: let Trainer scale for accumulation
        else:
            watch_every = max(1, min(10, total_steps // 20))

            def watch(inputs, answer_logits, step):
                """What the model is learning from right now: the real example in this batch, and how sure the model
                was of each answer token. Written to the log for the 3D view; never affects training."""
                try:
                    with torch.no_grad():
                        n = int(inputs["attention_mask"][0].sum())
                        ids = inputs["input_ids"][0, :n].tolist()
                        rid = watch_rows.get((n, tuple(ids[-24:])))
                        lab = inputs["labels"][0, 1:n]
                        mask = lab != -100
                        if not mask.any():
                            return
                        logp = torch.log_softmax(answer_logits.float(), -1)     # answer positions only
                        tgt = lab[mask]
                        p_ok = logp.gather(1, tgt[:, None])[:, 0].exp()
                        guess = logp.argmax(-1)
                        p_guess = logp.max(-1).values.exp()
                    toks = []
                    for t, p in zip(tgt[:60].tolist(), p_ok[:60].tolist()):
                        toks.append([tok.decode([t]), round(p, 3)])
                    worst = []
                    order = sorted(range(len(tgt)), key=lambda i: float(p_ok[i]))
                    for i in order[:3]:
                        if float(p_ok[i]) < 0.5 and int(guess[i]) != int(tgt[i]):
                            worst.append({"expected": tok.decode([int(tgt[i])]).strip() or "␠",
                                          "guessed": tok.decode([int(guess[i])]).strip() or "␠",
                                          "p_expected": round(float(p_ok[i]), 3), "p_guessed": round(float(p_guess[i]), 3)})
                    row = train_rows[rid] if rid is not None and rid < len(train_rows) else {}
                    msgs = row.get("messages") or []
                    user = next((m["content"] for m in reversed(msgs[:-1]) if m["role"] == "user"), row.get("text", ""))
                    name = user.split("\n", 1)[0][len("Document: "):] if user.startswith("Document: ") else ""
                    body = user.split("\n", 1)[1] if name and "\n" in user else user
                    log(event="watch", step=step, source=row.get("source", ""), name=name[:120],
                        reads=" ".join(body.split())[:300], read_tokens=int((~mask).sum()) + 1,
                        answer_tokens=int(mask.sum()), tokens=toks, worst=worst,
                        confidence=round(float(p_ok.mean()), 3), loss=round(float(-torch.log(p_ok + 1e-9).mean()), 3))
                except Exception:
                    pass

            base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
            body = getattr(base_lm, "model", None)
            head = base_lm.get_output_embeddings() if hasattr(base_lm, "get_output_embeddings") else None
            mcfg = getattr(base_lm.config, "get_text_config", lambda: base_lm.config)()
            softcap = getattr(mcfg, "final_logit_softcapping", None)
            # Only the answer is learned from, so only the answer positions need vocabulary scores. Computing them for
            # every position (a 6,000-token benefit document x a 150,000-word vocabulary) needs 5-10 GB on its own.
            answer_only = body is not None and head is not None and not hasattr(base_lm, "logit_scale") \
                and os.environ.get("MEDTUNE_FULL_LOGITS") != "1"
            log(event="info", message="Answer-only loss: vocabulary scores are computed for answer tokens only."
                if answer_only else "Standard loss over the full sequence.")

            class WatchTrainer(Trainer):
                seen = -1

                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    step = self.state.global_step
                    want = model.training and step % watch_every == 0 and step != self.seen
                    if not answer_only:
                        if want:
                            self.seen = step
                            loss, out = super().compute_loss(model, inputs, True, num_items_in_batch)
                            with torch.no_grad():
                                m0 = inputs["labels"][0, 1:] != -100
                                watch(inputs, out.logits[0, :-1][m0].detach(), step)
                            return (loss, out) if return_outputs else loss
                        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
                    out = body(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
                    tgt = inputs["labels"][:, 1:]
                    m = tgt != -100
                    logits = head(out.last_hidden_state[:, :-1][m]).float()          # [answer tokens, vocab]
                    if softcap:
                        logits = torch.tanh(logits / softcap) * softcap
                    loss = torch.nn.functional.cross_entropy(logits, tgt[m], reduction="sum")
                    loss = loss / (num_items_in_batch if num_items_in_batch else max(1, int(m.sum())))
                    if want:
                        self.seen = step
                        watch(inputs, logits[: int(m[0].sum())].detach(), step)
                    return (loss, {"logits": logits}) if return_outputs else loss

            trainer = WatchTrainer(model=model, args=args,
                              train_dataset=Dataset.from_list(train_tok),
                              eval_dataset=Dataset.from_list(val_tok) if val_tok else None,
                              data_collator=Collator(tok.pad_token_id), callbacks=[Progress()])

        ckpt_dir = run_dir / "checkpoints"
        last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
        start = time.time()
        if last:
            step0 = int(Path(last).name.split("-")[-1])
            log(event="resume", step=step0, checkpoint=Path(last).name)
            write_status(run_dir, state="training", step=step0, total_steps=total_steps,
                         progress=round(step0 / total_steps, 4), message=f"Resumed from step {step0}")
        else:
            write_status(run_dir, state="training", step=0, total_steps=total_steps, progress=0.0,
                         message="Training started")
        trainer.train(resume_from_checkpoint=last)

        final = {}
        if val_tok:
            final = trainer.evaluate()
            log(event="final_eval", **{k: v for k, v in final.items() if isinstance(v, (int, float))})
        model.save_pretrained(run_dir / "adapter")
        tok.save_pretrained(run_dir / "adapter")
        stopped = (run_dir / "STOP").exists()
        if stopped:
            st = trainer.state
            write_status(run_dir, state="stopped", step=st.global_step, progress=round(st.global_step / st.max_steps, 4),
                         eta_seconds=None, eval_loss=final.get("eval_loss"),
                         message=f"Stopped at step {st.global_step}; adapter and checkpoint saved")
        else:
            import shutil
            shutil.rmtree(ckpt_dir, ignore_errors=True)   # finished: checkpoints are no longer needed
            early = any('"early_stop"' in l for l in open(run_dir / "log.jsonl", encoding="utf-8"))
            write_status(run_dir, state="done", progress=1.0, eta_seconds=None, eval_loss=final.get("eval_loss"),
                         minutes=round((time.time() - start) / 60, 1),
                         message=("Stopped early because validation loss stopped improving; adapter saved"
                                  if early else "Training complete; adapter saved"))
        log(event="done")
    except Exception as e:  # report the error to the UI
        from . import triton_help
        trace = traceback.format_exc()
        hint = triton_help(e, trace)
        log(event="error", error=str(e), trace=trace, hint=hint)
        write_status(run_dir, state="error", message=f"{type(e).__name__}: {e}" + (f". {hint}" if hint else ""))
        raise
    finally:
        log_fh.close()


if __name__ == "__main__":
    main(sys.argv[1])
