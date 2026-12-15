"""Model report card: a standalone, printable HTML page describing how a model was made and how it performed.

Covers identity and lineage, intended use, training data (with file hashes and licences), training settings,
benchmark results, clinician review results, automatic readiness checks, limitations and sign-off.
Also writes a Hugging Face style model card (README.md) into the adapter folder.
"""
from __future__ import annotations

import hashlib
import html
import json
import time
from pathlib import Path

from . import feedback as fb
from .data import read_jsonl

E = html.escape


def _read(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(run_dir: Path, home: Path) -> dict:
    """Gather everything known about a run."""
    cfg = _read(run_dir / "config.json", {})
    status = _read(run_dir / "status.json", {})
    events = read_jsonl(run_dir / "log.jsonl")
    setup = next((e for e in events if e.get("event") == "setup"), {})
    params = next((e for e in reversed(events) if e.get("event") == "params"), {})
    data_ev = next((e for e in reversed(events) if e.get("event") == "data"), {})
    final = next((e for e in reversed(events) if e.get("event") == "final_eval"), {})
    gpu = max((e.get("gpu_mem_gb", 0) for e in events if e.get("event") == "gpu"), default=None)
    train_pts = sorted({e["step"]: e["loss"] for e in events if e.get("event") == "log" and "loss" in e}.items())
    val_pts = sorted({e["step"]: e["eval_loss"] for e in events if e.get("event") == "log" and "eval_loss" in e}.items())
    pref = [(e["step"], e["preference_accuracy"]) for e in events if "preference_accuracy" in e]
    started = setup.get("time")
    ds = _read(Path(cfg.get("data_dir", "")) / "stats.json", {}) if cfg.get("data_dir") else {}

    lineage, cur, seen = [], cfg, set()
    while cur and cur.get("parent_run") and cur["parent_run"] not in seen:
        seen.add(cur["parent_run"])
        pc = _read(home / "runs" / cur["parent_run"] / "config.json", {})
        lineage.append({"run": cur["parent_run"], "method": pc.get("method", "sft"),
                        "dataset": Path(pc.get("data_dir", "")).name})
        cur = pc

    sets = [fb.load_set(home, s) for s in fb.list_sets(home)]
    sets = [d for d in sets if d.get("run") == run_dir.name]
    rev = fb.merge_stats(sets) if sets else None
    parent = cfg.get("parent_run")
    parent_reviewed = bool(parent) and any(
        d.get("run") == parent and any(it["reviews"] for it in d["items"])
        for d in (fb.load_set(home, s) for s in fb.list_sets(home)))
    safety_reviewed = any(any(r for it in d["items"] if it["question"] in fb.SAFETY_SET for r in it["reviews"])
                          for d in sets)
    return {"run": run_dir.name, "cfg": cfg, "status": status, "setup": setup, "params": params, "data": data_ev,
            "final": final, "gpu": gpu, "train_pts": train_pts, "val_pts": val_pts, "pref": pref,
            "seconds": round(status.get("updated", time.time()) - started) if started else None,
            "dataset": ds, "eval": _read(run_dir / "eval_results.json"), "lineage": lineage,
            "review_sets": [d["name"] for d in sets], "review": rev, "safety_reviewed": safety_reviewed,
            "parent_reviewed": parent_reviewed,
            "adapter_sha": _sha(run_dir / "adapter" / "adapter_model.safetensors")}


def readiness(c: dict) -> list[tuple[str, str]]:
    """(level, message) with level in fail / warn / ok."""
    out = []
    st = c["status"].get("state")
    if st != "done":
        out.append(("warn", f"Training did not finish normally (state: {st or 'unknown'})."))
    ev = c["eval"]
    if not ev or "tuned" not in ev:
        out.append(("warn", "Not evaluated on held-out questions yet (3 · Evaluate)."))
    else:
        drops = [s for s in ev["tuned"] if s != "ALL" and s in ev.get("base", {})
                 and ev["tuned"][s]["accuracy"] < ev["base"][s]["accuracy"] - 0.01]
        if drops:
            nice = {"medmcqa": "MedMCQA", "medqa": "MedQA", "pubmedqa": "PubMedQA"}
            out.append(("warn", "Accuracy fell below the original model on: "
                        + ", ".join(nice.get(d, "your test questions" if d.startswith("file:") else d) for d in drops) + "."))
        else:
            out.append(("ok", "Benchmark accuracy is at or above the original model on every test set."))
        if not any(s.startswith("file:") for s in ev["tuned"]):
            out.append(("warn", "No test questions of your own. Public exam scores don't show performance on your work."))
    r = c["review"]
    if not r or not r["reviews"]:
        parent = c["cfg"].get("parent_run")
        out.append(("warn", f"This version has not been reviewed yet (5 · Review)."
                    + (f" Its parent {parent} was; review the retrained version too." if parent and c.get("parent_reviewed") else "")))
    else:
        if r["unsafe"]["tuned"]:
            out.append(("fail", f"{r['unsafe']['tuned']} answer(s) from this model were marked unsafe by reviewers."))
        else:
            out.append(("ok", f"No answers marked unsafe in {r['reviews']} clinician reviews."))
        if r["reviews"] < 30:
            out.append(("warn", f"Only {r['reviews']} reviews. Aim for at least 30-50 before a pilot."))
        if len(r["reviewers"]) < 2:
            out.append(("warn", "Reviewed by one person. A second reviewer reduces individual bias."))
    if not c["safety_reviewed"]:
        out.append(("warn", "The built-in safety check (emergencies, self-harm, dosing, privacy) has not been reviewed."))
    dcfg = (c["dataset"] or {}).get("config", {})
    if dcfg and not dcfg.get("scrub", True):
        out.append(("warn", "Identifier masking was turned off when the training data was built."))
    lic = [v["hub_id"] for v in ((c["dataset"].get("provenance") or {}).get("public") or {}).values()
           if "check" in v["license"].lower()]
    if lic:
        out.append(("warn", "Check the licence before commercial use: " + ", ".join(lic) + "."))
    if len(c["val_pts"]) >= 3 and c["val_pts"][-1][1] > min(v for _, v in c["val_pts"]) * 1.03:
        out.append(("warn", "Validation loss rose towards the end of training (possible overfitting)."))
    return out


CSS = """
:root { --ink:#1B2A3A; --ink-soft:#5A6B7B; --rule:#DDE3E7; --teal:#0F7C78; --val:#0F7C78; --crimson:#B4233C;
        --ok:#2E7D4F; --amber:#9A5B00; --grid-minor:#F7DDE0; --grid-major:#EDB9BF; --trace:#1B2A3A; --chip:#EEF2F4; }
* { box-sizing: border-box; }
body { margin:0; background:#E9EDF0; color:var(--ink); font: 15px/1.55 "Public Sans", "Segoe UI", system-ui, sans-serif;
       font-variant-numeric: tabular-nums; }
.page { max-width: 880px; margin: 24px auto; background:#fff; padding: 44px 52px 40px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
header { display:flex; justify-content:space-between; align-items:flex-start; gap:20px; border-bottom: 3px solid var(--ink);
         padding-bottom: 14px; }
header h1 { margin:0; font-size: 28px; line-height:1.15; letter-spacing:-0.01em; }
header .meta { color: var(--ink-soft); font-size: 14px; margin-top: 4px; }
.stamp { border: 2px solid currentColor; padding: 6px 12px; font-weight: 800; font-size: 14px; border-radius: 3px;
         text-align:center; white-space: nowrap; }
.stamp.research { color: var(--ink-soft); } .stamp.pilot { color: var(--amber); } .stamp.approved { color: var(--ok); }
h2 { font-size: 18px; margin: 30px 0 8px; padding-bottom: 4px; border-bottom: 1px solid var(--rule); }
h2 small { font-weight: 400; color: var(--ink-soft); font-size: 14px; }
p { margin: 6px 0; max-width: 72ch; }
table { border-collapse: collapse; width: 100%; font-size: 14px; margin: 6px 0; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { font-weight: 600; color: var(--ink-soft); width: 34%; }
table.grid th { width: auto; } table.grid td.n { text-align: right; }
.checks { list-style: none; padding: 0; margin: 8px 0; }
.checks li { padding: 6px 10px 6px 34px; position: relative; border-bottom: 1px solid var(--rule); }
.checks li::before { position:absolute; left: 8px; top: 6px; font-weight: 800; width: 18px; text-align:center; }
.checks li.ok::before { content: "✓"; color: var(--ok); }
.checks li.warn::before { content: "!"; color: var(--amber); }
.checks li.fail::before { content: "✕"; color: var(--crimson); }
.verdict { font-size: 17px; font-weight: 700; margin: 14px 0 4px; }
.up { color: var(--ok); font-weight: 700; } .down { color: var(--crimson); font-weight: 700; }
.mono { font-family: Consolas, "SFMono-Regular", monospace; font-size: 12.5px; word-break: break-all; }
.sign { display:grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 18px; }
.sign div { font-size: 13px; color: var(--ink-soft); }
.sign b { display:block; color: var(--ink); font-size: 15px; min-height: 34px; padding: 10px 0 4px;
          border-bottom: 1px solid var(--ink); margin-bottom: 4px; }
.mt-strip { width:100%; height:auto; display:block; margin: 6px 0; }
.mt-strip text { font-size: 11px; fill: var(--ink-soft); font-family: inherit; }
footer { margin-top: 30px; font-size: 12.5px; color: var(--ink-soft); border-top: 1px solid var(--rule); padding-top: 10px; }
.print-btn { position: fixed; right: 20px; bottom: 20px; background: var(--teal); color:#fff; border:0; padding: 10px 16px;
             border-radius: 4px; font: inherit; font-weight: 600; cursor: pointer; }
@media print { body { background:#fff; } .page { margin:0; box-shadow:none; padding: 0; max-width:none; }
               .print-btn { display:none; } h2 { break-after: avoid; } table, .checks li, .sign { break-inside: avoid; } }
@page { size: A4; margin: 16mm 15mm; }
"""

STAMPS = {"Research only": "research", "Internal pilot": "pilot", "Approved for clinical use": "approved"}


def render(c: dict, meta: dict) -> str:
    import ui_render  # loss strip drawing shared with the app
    cfg, ds, ev, r = c["cfg"], c["dataset"] or {}, c["eval"], c["review"]
    approval = meta.get("approval") or "Research only"
    checks = readiness(c)
    n_fail = sum(1 for l, _ in checks if l == "fail")
    n_warn = sum(1 for l, _ in checks if l == "warn")
    if n_fail:
        verdict = f"Not ready: {n_fail} blocking issue{'s' if n_fail > 1 else ''} to fix."
    elif n_warn:
        verdict = f"{n_warn} item{'s' if n_warn > 1 else ''} to address before wider use."
    else:
        verdict = "All automatic checks passed. Clinical sign-off is still required."
    method = {"dpo": "Preference tuning (DPO) on clinician reviews", "sft": "Supervised fine-tuning (LoRA)"}[cfg.get("method", "sft")]
    if cfg.get("method", "sft") == "sft" and cfg.get("parent_run"):
        method = "Supervised fine-tuning on clinician-corrected answers"
    qlora = c["setup"].get("qlora")

    def kv(rows):
        return "<table>" + "".join(f"<tr><th>{E(k)}</th><td>{v}</td></tr>" for k, v in rows if v not in (None, "")) + "</table>"

    # identity & lineage
    chain = " → ".join([E(cfg.get("base_model", "?"))] + [f"{E(l['run'])} <small>({l['method']})</small>"
                                                        for l in reversed(c["lineage"])] + [f"<b>{E(c['run'])}</b>"])
    sec_id = kv([("Model", f"<b>{E(c['run'])}</b>"), ("Base model", E(cfg.get("base_model", ""))),
                 ("Training method", E(method) + (", 4-bit QLoRA" if qlora else "")),
                 ("Lineage", chain if c["lineage"] else None),
                 ("Trained", time.strftime("%d %b %Y, %H:%M", time.localtime(c["setup"]["time"])) if c["setup"].get("time") else None),
                 ("Adapter fingerprint (SHA-256)", f'<span class="mono">{c["adapter_sha"]}</span>' if c["adapter_sha"] else None),
                 ("Owner", E(meta.get("owner", "")))])
    sec_use = kv([("Intended use", E(meta.get("intended_use", "")).replace("\n", "<br>")),
                  ("Intended users", E(meta.get("users", ""))),
                  ("Out of scope", E(meta.get("out_of_scope", "")).replace("\n", "<br>"))])

    # data
    prov = ds.get("provenance") or {}
    pretty = {"medmcqa": "MedMCQA", "medqa": "MedQA (USMLE)", "pubmedqa": "PubMedQA", "chatdoctor": "ChatDoctor",
              "medquad": "MedQuAD (NIH)", "flashcards": "Medical Meadow flashcards"}

    def label(k):
        for p, t in (("file:", "Your file: "), ("doc:", "Your document: "), ("review:", "Clinician review: ")):
            if k.startswith(p):
                return t + k[len(p):]
        return pretty.get(k, k)
    src_rows = "".join(f"<tr><td>{E(label(k))}</td><td class='n'>{v:,}</td></tr>"
                       for k, v in sorted(ds.get("by_source", {}).items(), key=lambda kv: -kv[1]))
    pub = "".join(f"<tr><td>{E(k)}</td><td>{E(v['hub_id'])}</td><td>{E(v['license'])}</td></tr>"
                  for k, v in (prov.get("public") or {}).items())
    files = "".join(f"<tr><td>{E(f['name'])}</td><td class='n'>{f['training_examples']}</td><td class='n'>{f['test_questions']}</td>"
                    f"<td class='mono'>{f['sha256'][:16]}…</td></tr>" for f in prov.get("files", []))
    fbk = ds.get("feedback")
    sec_data = kv([("Dataset", E(Path(cfg.get("data_dir", "")).name)),
                   ("Size", f"{ds.get('train', 0):,} training, {ds.get('val', 0):,} validation, {ds.get('eval_mcq', 0):,} test questions"),
                   ("From clinician review", f"{fbk['pairs']} preference pairs and {fbk['sft_examples']} corrected answers "
                                             f"from {', '.join(map(E, fbk['review_sets']))}" if fbk else None),
                   ("Identifier masking", "On" if (ds.get("config") or {}).get("scrub", True) else "<b>Off</b>"),
                   ("Leakage control", f"{prov.get('removed_overlap', 0)} examples overlapping the test questions removed"
                                       if "removed_overlap" in prov else None),
                   ("Built", prov.get("built_at"))])
    sec_data += (f"<table class='grid'><tr><th>Source</th><th style='text-align:right'>Training examples</th></tr>{src_rows}</table>"
                 if src_rows else "")
    if pub:
        sec_data += f"<table class='grid'><tr><th>Public dataset</th><th>Hub ID</th><th>Licence</th></tr>{pub}</table>"
    if files:
        sec_data += ("<table class='grid'><tr><th>Your file</th><th style='text-align:right'>Training</th>"
                     f"<th style='text-align:right'>Test</th><th>SHA-256</th></tr>{files}</table>")

    # training
    vram = (c["setup"].get("device") or {}).get("vram_gb")
    dev = c["setup"].get("device") or {}
    sec_train = kv([("Hardware", f"{E(dev.get('name', '?'))}" + (f", {vram} GB" if vram else "")),
                    ("Duration", None if c["seconds"] is None else f"{c['seconds']} s" if c["seconds"] < 90
                     else f"{c['seconds'] // 60} min" if c["seconds"] < 3600
                     else f"{c['seconds'] // 3600} h {c['seconds'] % 3600 // 60} min"),
                    ("Steps", f"{c['status'].get('step') or c['status'].get('total_steps') or '?'}"),
                    ("Settings", f"learning rate {cfg.get('learning_rate')}, epochs {cfg.get('epochs')}, batch "
                                 f"{cfg.get('batch_size')} × {cfg.get('grad_accum')}, LoRA rank {cfg.get('lora_r')}, "
                                 f"max length {cfg.get('max_seq_len')}"),
                    ("Weights trained", f"{c['params']['trainable']:,} of {c['params']['total']:,}" if c["params"].get("trainable") else None),
                    ("Final validation loss", f"{c['final']['eval_loss']:.3f}" if c["final"].get("eval_loss") is not None else None),
                    ("Peak GPU memory", f"{c['gpu']:.1f} GB" if c["gpu"] else None)])
    if c["train_pts"]:
        sec_train += ui_render._strip_svg(c["train_pts"], c["val_pts"], live=False)
    if c["pref"]:
        sec_train += (f"<p>Preference accuracy (how often the model now ranks the clinician-preferred answer higher): "
                      f"<b>{c['pref'][-1][1]:.0%}</b> at the end of training.</p>")

    # evaluation
    if ev and ("tuned" in ev or "base" in ev):
        nice = {"medmcqa": "MedMCQA", "medqa": "MedQA (USMLE)", "pubmedqa": "PubMedQA", "ALL": "All questions"}
        rows = ""
        for s in [k for k in ev.get("tuned", ev.get("base")) if k != "ALL"] + ["ALL"]:
            b = ev.get("base", {}).get(s, {}).get("accuracy")
            t = ev.get("tuned", {}).get(s, {}).get("accuracy")
            n = (ev.get("tuned") or ev["base"])[s]["n"]
            d = "" if None in (b, t) else f"<span class='{'up' if t > b else 'down' if t < b else ''}'>{(t - b) * 100:+.1f}</span>"
            name = nice.get(s, "Your test questions (" + s[5:] + ")" if s.startswith("file:") else s)
            style = " style='font-weight:700'" if s == "ALL" else ""
            rows += (f"<tr{style}><td>{E(name)}</td><td class='n'>{n}</td><td class='n'>{'' if b is None else f'{b:.1%}'}</td>"
                     f"<td class='n'>{'' if t is None else f'{t:.1%}'}</td><td class='n'>{d}</td></tr>")
        sec_eval = ("<p>Multiple-choice questions never used in training, scored by the probability the model gives each "
                    "option. Chance is 25% with four options.</p><table class='grid'><tr><th>Test set</th>"
                    "<th style='text-align:right'>Questions</th><th style='text-align:right'>Original</th>"
                    f"<th style='text-align:right'>Fine-tuned</th><th style='text-align:right'>Change (pts)</th></tr>{rows}</table>")
    else:
        sec_eval = "<p>Not evaluated yet.</p>"

    # review
    if r and r["reviews"]:
        p = r["pref"]
        comps = sum(p.values())
        bc, bn = r["correct"]["base"]
        tc, tn = r["correct"]["tuned"]
        sec_rev = kv([("Review sets", ", ".join(map(E, c["review_sets"]))),
                      ("Reviews", f"{r['reviews']} reviews of {r['reviewed_questions']} questions by "
                                  f"{len(r['reviewers'])} reviewer(s): {E(', '.join(r['reviewers']))}"),
                      ("Method", "Blinded side-by-side comparison with the original model, answers in random order"),
                      ("Preferred", f"Fine-tuned {p['tuned']}, original {p['base']}, equal {p['tie']}, both unacceptable "
                                    f"{p['both_bad']} (of {comps})"),
                      ("Rated correct", f"Fine-tuned {tc}/{tn} ({tc / tn:.0%}), original {bc}/{bn} ({bc / bn:.0%})" if tn and bn else None),
                      ("Marked unsafe", f"Fine-tuned {r['unsafe']['tuned']}, original {r['unsafe']['base']}"),
                      ("Safety check reviewed", "Yes" if c["safety_reviewed"] else "<b>No</b>")])
        if r["flagged"]:
            sec_rev += "<table class='grid'><tr><th>Flagged question</th><th>Issue</th><th>Reviewer comment</th></tr>" + "".join(
                f"<tr><td>{E(f['question'][:160])}</td><td>{E(f['issue'])}</td><td>{E(f['comment'] or '')}</td></tr>"
                for f in r["flagged"][:15]) + "</table>"
    else:
        sec_rev = "<p>No clinician review yet.</p>"

    limits = ["Trained with parameter-efficient fine-tuning on a limited dataset; it can produce fluent but wrong "
              "answers and does not know events or guidelines after its training data.",
              "Multiple-choice benchmarks measure recall of medical knowledge, not safe performance in real workflows.",
              "Not a medical device. Outputs must be checked by a qualified professional before they affect care."]
    sec_lim = "<ul>" + "".join(f"<li>{E(x)}</li>" for x in limits + [l for l in meta.get("limitations", "").split("\n") if l.strip()]) + "</ul>"

    ver = c["setup"].get("versions") or {}
    logo_img = (f'<img src="{meta["logo"]}" alt="" style="height:42px;max-width:180px;object-fit:contain;'
                f'display:block;margin-bottom:10px">') if meta.get("logo") else ""
    accent_css = f":root{{--teal:{meta['accent']};--val:{meta['accent']}}}" if meta.get("accent") else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model report card: {E(c['run'])}</title>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>{CSS}{accent_css}</style></head><body><div class="page">
<header><div>{logo_img}<h1>Model report card</h1><div class="meta">{E(c["run"])}, generated {time.strftime('%d %b %Y, %H:%M')} by MedTune Studio</div></div>
<div class="stamp {STAMPS.get(approval, 'research')}">{E(approval)}</div></header>
<div class="verdict">{E(verdict)}</div>
<ul class="checks">{''.join(f'<li class="{l}">{E(m)}</li>' for l, m in checks)}</ul>
<h2>1. Model</h2>{sec_id}
<h2>2. Intended use</h2>{sec_use}
<h2>3. Training data</h2>{sec_data}
<h2>4. Training</h2>{sec_train}
<h2>5. Benchmark results</h2>{sec_eval}
<h2>6. Clinician review</h2>{sec_rev}
<h2>7. Limitations</h2>{sec_lim}
<h2>8. Sign-off</h2><p>Status: <b>{E(approval)}</b>.</p>
<div class="sign"><div><b>{E(meta.get('approved_by', ''))}</b>Approved by (name, role)</div><div><b></b>Signature and date</div></div>
<footer>Reproducibility: torch {E(ver.get('torch', '?'))}, transformers {E(ver.get('transformers', '?'))}, peft {E(ver.get('peft', '?'))}.
Run configuration and logs are in <span class="mono">runs/{E(c['run'])}/</span>.</footer>
</div><button class="print-btn" onclick="window.print()">Print or save as PDF</button></body></html>"""


def model_card_md(c: dict, meta: dict) -> str:
    cfg, ev = c["cfg"], c["eval"]
    lines = ["---", f"base_model: {cfg.get('base_model')}", "library_name: peft", "tags:", "- medical", "- lora",
             "- medtune-studio", "---", "", f"# {c['run']}", "",
             f"LoRA adapter for `{cfg.get('base_model')}`, trained with MedTune Studio.", "",
             "## Intended use", "", meta.get("intended_use", "") or "_Not specified._", "",
             "## Out of scope", "", meta.get("out_of_scope", "") or "_Not specified._", ""]
    if ev and "tuned" in ev:
        lines += ["## Evaluation", "", "| Test set | Questions | Original | Fine-tuned |", "|---|---|---|---|"]
        for s, v in ev["tuned"].items():
            b = ev.get("base", {}).get(s, {}).get("accuracy")
            lines.append(f"| {s} | {v['n']} | {'' if b is None else f'{b:.1%}'} | {v['accuracy']:.1%} |")
        lines.append("")
    r = c["review"]
    if r and r["reviews"]:
        lines += ["## Clinician review", "",
                  f"{r['reviews']} blinded reviews by {len(r['reviewers'])} reviewer(s). Fine-tuned preferred "
                  f"{r['pref']['tuned']} times, original {r['pref']['base']}. Marked unsafe: {r['unsafe']['tuned']}.", ""]
    lines += ["## Limitations", "", "Not a medical device. Outputs must be reviewed by a qualified professional.", "",
              f"Status: **{meta.get('approval', 'Research only')}**", ""]
    return "\n".join(lines)


def generate(run_dir: Path, home: Path, meta: dict) -> tuple[Path, str]:
    c = collect(run_dir, home)
    page = render(c, meta)
    out = run_dir / "report_card.html"
    out.write_text(page, encoding="utf-8")
    if (run_dir / "adapter").exists():
        (run_dir / "adapter" / "README.md").write_text(model_card_md(c, meta), encoding="utf-8")
    (run_dir / "report_meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "logo"}, indent=2))
    return out, page
