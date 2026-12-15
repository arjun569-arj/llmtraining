"""'Benefit configuration' tab: turn health plan benefit documents into configuration for a target claims system.

Flow: describe the target system -> add documents with the configurations analysts already entered -> build a
dataset and train one adapter per system (2 · Train) -> measure field accuracy -> translate new documents ->
analysts review field by field -> corrections train the next round.
"""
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

import payer_render as PR
from medtune import access, audit
from medtune.downloads import deliver
from medtune.payer import evaluate as pe
from medtune.payer import cms, evidence, redact, registry, review, schema, store
from medtune.payer import report as preport

ROOT = Path(__file__).resolve().parent


def build(STATE: dict, HOME: Path, RUNS_DIR: Path, DATASETS_DIR: Path, slug):
    # ------------------------------------------------------------------ helpers
    def sys_choices():
        return [(s.get("title", s["name"]), s["name"]) for s in schema.list_systems(HOME)]

    def adapter_choices(system=None, finished=True):
        rows = registry.list_adapters(HOME, RUNS_DIR)
        rows = [r for r in rows if (not system or r["system"] == system) and (r["has_adapter"] or not finished)]
        label = lambda r: (f"{r['run']}  ·  {r['system']}" + (f"  ·  {r['accuracy']:.1%}" if r["accuracy"] is not None
                                                                else "") + ("  ·  active" if r["active"] else ""))
        return [(label(r), r["run"]) for r in rows]

    def doc_choices():
        return [(f"{d['name']}  ·  {time.strftime('%d %b %H:%M', time.localtime(d['uploaded_at']))}", d["id"])
                for d in store.list_documents(HOME)]

    def status():
        return PR.status_html(store.pair_counts(HOME), registry.list_adapters(HOME, RUNS_DIR),
                              len(review.list_sets(HOME)), len(store.list_documents(HOME)))

    def translator_for(run):
        """One model in memory at a time: free the chat model and any other translator first."""
        from medtune.payer.translate import Translator
        cur = STATE.get("payer_tr")
        if cur and cur[0] == run:
            return cur[1]
        if cur:
            cur[1].close()
            STATE["payer_tr"] = None
        if STATE.get("chat"):
            STATE["chat"].close()
            STATE["chat"] = None
        t = Translator(RUNS_DIR / run)
        STATE["payer_tr"] = (run, t)
        return t

    def doc_text(system, d):
        """The part of a document the model was trained to read: for CMS plans, the SBC's cost-sharing pages."""
        if system == cms.SYSTEM and d.get("pages"):
            return cms.sbc_text(d["pages"])
        return d["text"]

    def model_error(e):
        import traceback
        traceback.print_exc()                    # full details in the app log (medtunectl logs)
        msg = f"{type(e).__name__}: {e}"
        if "out of memory" in msg.lower():
            if STATE.get("payer_tr"):
                STATE["payer_tr"][1].close()
                STATE["payer_tr"] = None
            return ("The GPU ran out of memory while writing the configuration. Check nothing else is using it "
                    "(training, or a model loaded in 4 · Chat), then try again. Details: " + msg[:300])
        return "Translation failed. " + msg[:500] + " (full details: medtunectl logs)"

    def busy_check():
        if STATE["proc"] and STATE["proc"].poll() is None:
            raise gr.Error(f"'{STATE['run']}' is training on the GPU. Wait for it to finish or stop it first.")

    def path_of(f):
        return f if isinstance(f, str) else f.name

    # ------------------------------------------------------------------ systems
    def show_system(name):
        if not name:
            return pd.DataFrame(), ""
        s = schema.get_system(HOME, name)
        df = pd.DataFrame([{"Key": f["key"], "Label": f["label"], "Area": f.get("category", ""), "Type": f["type"],
                            "Allowed values / pattern": "/".join(map(str, f.get("allowed", []))) or f.get("pattern", ""),
                            "Required": "yes" if f.get("required") else "", "Notes": f.get("help", "")}
                           for f in s["fields"]])
        note = (f"**{s.get('title')}**: {len(s['fields'])} fields. {s.get('description', '')}"
                + (" Bundled sample, for trying the flow." if s.get("bundled") else ""))
        return df, note

    def save_sys(file, name, title, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if not file:
            raise gr.Error("Upload a JSON definition or a CSV of fields (download the template below).")
        try:
            s = schema.save_system(HOME, schema.parse_definition(path_of(file), name.strip(), title.strip()))
        except Exception as e:
            raise gr.Error(f"Could not use this definition: {e}")
        audit.log(HOME, user, "payer.system.save", s["name"], fields=len(s["fields"]))
        ch = sys_choices()
        return (f"Saved **{s.get('title')}** with {len(s['fields'])} fields.",
                *[gr.update(choices=ch, value=s["name"]) for _ in range(5)])

    def delete_sys(name, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if name in schema.bundled():
            raise gr.Error("The bundled samples cannot be deleted.")
        schema.delete_system(HOME, name)
        audit.log(HOME, user, "payer.system.delete", name)
        ch = sys_choices()
        return f"Deleted {name}.", *[gr.update(choices=ch, value=ch[0][1]) for _ in range(5)]

    def template():
        p = HOME / "payer" / "system_fields_template.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(schema.TEMPLATE_CSV, encoding="utf-8")
        return deliver(p)

    # ------------------------------------------------------------------ documents and pairs
    def do_import(system, docs, configs, do_redact, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if not docs or not configs:
            raise gr.Error("Upload the documents and the file with their configurations.")
        s = schema.get_system(HOME, system)
        try:
            rep = store.import_history(HOME, s, [path_of(f) for f in docs], path_of(configs), user, bool(do_redact))
        except Exception as e:
            raise gr.Error(f"Import failed: {e}")
        audit.log(HOME, user, "payer.import", system, documents=len(rep["matched"]), invalid=len(rep["invalid"]),
                  redactions=rep["redactions"])
        md = [f"Imported **{len(rep['matched'])}** documents with their configurations for {s.get('title')}. "
              + redact.summary(rep["redactions"])]
        if rep["invalid"]:
            md.append(f"**{len(rep['invalid'])} have values that don't fit the field definitions** and are left out of "
                      "training until fixed:\n" + "\n".join(
                          f"- {x['document']}: " + "; ".join(list(x["problems"].values())[:3] +
                                                             [f"unknown field {u}" for u in x["unknown_fields"][:3]])
                          for x in rep["invalid"][:10]))
        if rep["documents_without_config"]:
            md.append("No configuration found for: " + ", ".join(rep["documents_without_config"][:10]) +
                      ". The configurations file's document column must match the file names.")
        if rep["configs_without_document"]:
            md.append("Configurations without a document: " + ", ".join(map(str, rep["configs_without_document"][:10])))
        return "\n\n".join(md), pairs_table(system), status()

    def do_samples(n, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        k = store.add_samples(HOME, int(n), seed=int(time.time()) % 100000, user=user)
        audit.log(HOME, user, "payer.samples", "sample-systems", plans=k)
        return (f"Added {k} made-up plans, each with configurations for both sample systems. About a third have an "
                "employer rider that overrides part of the schedule, which the configuration must reflect.",
                status())

    def do_cms(year, states, metals, markets, n, pa_file, bc_file, progress=gr.Progress(), request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if os.environ.get("MEDTUNE_OFFLINE") == "1" and not (pa_file and bc_file):
            raise gr.Error("Offline mode is on (MEDTUNE_OFFLINE=1), so nothing can be downloaded. Upload the two CMS "
                           "files, and run this on a machine with internet for the SBC PDFs.")
        try:
            rep = cms.build_pairs(HOME, int(year), list(states or []), list(metals or []), list(markets or []), int(n),
                                  user, lambda f, d: progress(f, desc=d),
                                  path_of(pa_file) if pa_file else None, path_of(bc_file) if bc_file else None)
        except (ValueError, RuntimeError) as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "payer.cms.import", f"PY{year}", states=states, added=len(rep["added"]),
                  skipped=rep["skipped"])
        by_state: dict[str, int] = {}
        for a in rep["added"]:
            by_state[a["state"]] = by_state.get(a["state"], 0) + 1
        why = "; ".join(f"{v} {k}" for k, v in sorted(rep["skipped"].items(), key=lambda kv: -kv[1]))
        msg = (f"Added **{len(rep['added'])} real plans** from {rep['issuers']} insurers "
               f"({', '.join(f'{k} {v}' for k, v in sorted(by_state.items()))}), plan year {rep['year']}, to "
               f"**CMS Marketplace filing**. Checked {rep['candidates']} candidate plans."
               + (f" Skipped: {why}." if why else "")
               + ("\n\nNext: choose *CMS Marketplace filing* under Training pairs and dataset, click a row to compare "
                  "a PDF with its filed values, then build the dataset. SBCs are long: use a Max sequence length of "
                  "at least 6,144 tokens (Recommend settings sets it)." if rep["added"] else ""))
        return msg, status(), gr.update(value=cms.SYSTEM)

    def pairs_table(system):
        rows = store.list_pairs(HOME, system) if system else []
        return pd.DataFrame([{"Document": p["name"], "From": p["source"], "Added by": p.get("added_by", ""),
                              "Problems": "; ".join(list(p.get("problems", {}).values())[:2]), "ID": p["id"]}
                             for p in rows][:500])

    def preview_pair(system, evt: gr.SelectData):
        """Click a row in the Pairs table: show the document beside the configuration stored for it."""
        rv = getattr(evt, "row_value", None)
        rows = store.list_pairs(HOME, system)
        pair = None
        if rv:
            pair = next((p for p in rows if p["id"] == rv[-1]), None)
        if pair is None and isinstance(evt.index, (list, tuple)) and evt.index[0] < len(rows):
            pair = rows[evt.index[0]]
        if pair is None:
            return "Could not find that pair. Refresh the table and try again.", "", pd.DataFrame()
        sy = schema.get_system(HOME, system)
        probs = pair.get("problems", {})
        cfg = pd.DataFrame([{"Field": f["key"], "Label": f["label"], "Area": f.get("category", ""),
                             "Value": schema.display(f, pair["config"].get(f["key"])) or "(empty)",
                             "Problem": probs.get(f["key"], "")} for f in sy["fields"]])
        src = pair["source"]
        what = ("a made-up sample plan" if src.startswith("sample") else
                f"a real {pair.get('state', '')} Marketplace plan: the insurer's own Summary of Benefits and Coverage, "
                f"with the values it filed with CMS for plan year {src.split(':PY')[-1]}" if src.startswith("cms") else
                "an analyst correction from review batch " + src.split(":", 1)[1] if src.startswith("review") else
                "imported from " + src.split(":", 1)[1] if src.startswith("import") else src)
        extra = []
        if pair.get("style"):
            extra.append({"sbc": "written as a summary of benefits grid", "schedule": "written as a schedule of "
                          "benefits", "narrative": "written as narrative paragraphs"}.get(pair["style"], pair["style"]))
        if pair.get("has_rider"):
            extra.append("includes an employer rider that overrides part of the schedule (the configuration "
                         "follows the rider)")
        if pair.get("changed_fields"):
            extra.append("the analyst changed " + ", ".join(pair["changed_fields"]))
        filled = sum(1 for f in sy["fields"] if pair["config"].get(f["key"]) is not None)
        head = (f"**{pair['name']}**: {what}" + (f", {'; '.join(extra)}" if extra else "") + ". "
                f"{filled} of {len(sy['fields'])} fields have a value; empty means the plan has no such value "
                "(for example no copay because coinsurance applies, or no out-of-network benefits)."
                + (f" **{len(probs)} value(s) break the field rules**, so this pair is left out of training until "
                   "fixed." if probs else "")
                + (f" Added by {pair['added_by']}." if pair.get("added_by") not in (None, "", "local") else ""))
        return head, pair["text"], cfg

    def source_choices(system):
        srcs = {}
        for p in store.list_pairs(HOME, system) if system else []:
            srcs[p["source"]] = srcs.get(p["source"], 0) + 1
        label = lambda k: ("Made-up sample plans" if k == "sample" else "CMS public plans " + k.split(":PY")[-1]
                           if k.startswith("cms") else "Imported from " + k.split(":", 1)[1] if k.startswith("import")
                           else "Corrections from review " + k.split(":", 1)[1] if k.startswith("review") else k)
        return [(f"{label(k)} ({n})", k) for k, n in sorted(srcs.items())]

    def on_pairs_system(system):
        ch = source_choices(system)
        return pairs_table(system), gr.update(choices=ch, value=ch[0][1] if ch else None)

    def remove_pairs(system, source, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if not source:
            raise gr.Error("Choose which pairs to remove.")
        n = store.delete_pairs(HOME, system, source)
        audit.log(HOME, user, "payer.pairs.remove", system, source=source, pairs=n)
        ch = source_choices(system)
        return (f"Removed {n} pairs ({source}). Datasets already built keep their copy until you delete them.",
                pairs_table(system), status(), gr.update(choices=ch, value=ch[0][1] if ch else None))

    def delete_docs(ids, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if not ids:
            raise gr.Error("Choose the documents to delete.")
        for i in ids:
            try:
                d = store.get_document(HOME, i)
            except Exception:
                continue
            store.delete_document(HOME, i)
            audit.log(HOME, user, "payer.document.delete", d["name"], sha256=d["sha256"][:16])
        ch = doc_choices()
        return (f"Deleted {len(ids)} document(s) from the library. Training pairs and review batches made from them "
                "are separate: remove those too if the retention rule covers them.",
                gr.update(choices=ch, value=[]), gr.update(choices=ch), gr.update(choices=ch), status())

    def build_ds(system, name, test_share, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        s = schema.get_system(HOME, system)
        name = slug(name or f"payer-{system}-{time.strftime('%m%d-%H%M')}")
        try:
            st = store.build_dataset(HOME, DATASETS_DIR, s, name, float(test_share), user=user)
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "payer.dataset.build", name, system=system, train=st["train"], test=st["eval_config"],
                  by_source=st["by_source"])
        return PR.dataset_html(name, st), status()

    def upload_docs(files, do_redact, request: gr.Request = None):
        user = access.require(HOME, request, "data")
        if not files:
            raise gr.Error("Choose one or more documents.")
        out, totals = [], {}
        for f in files:
            try:
                d = store.add_document(HOME, path_of(f), user, bool(do_redact))
            except Exception as e:
                out.append(f"- {Path(path_of(f)).name}: {e}")
                continue
            for k, v in d["redactions"].items():
                totals[k] = totals.get(k, 0) + v
            ex = "; ".join(f"{x['kind']}: “{x['text']}”" for x in d["redaction_examples"][:3])
            out.append(f"- **{d['name']}**: {len(d['pages'])} page(s). {redact.summary(d['redactions'])}"
                       + (f" Examples: {ex}" if ex else ""))
            audit.log(HOME, user, "payer.document.upload", d["name"], sha256=d["sha256"][:16], pages=len(d["pages"]),
                      redactions=d["redactions"])
        ch = doc_choices()
        return "\n".join(out), gr.update(choices=ch), gr.update(choices=ch), status()

    # ------------------------------------------------------------------ translate
    def on_system(system):
        ch = adapter_choices(system)
        act = registry.active_run(HOME, RUNS_DIR, system) if system else None
        return gr.update(choices=ch, value=act if act in [c[1] for c in ch] else (ch[0][1] if ch else None))

    def do_translate(system, run, doc_id, file, text, do_redact, progress=gr.Progress(), request: gr.Request = None):
        user = access.require(HOME, request, "translate")
        busy_check()
        if not run:
            raise gr.Error("Choose an adapter trained for this system (train one in 2 · Train first).")
        rs, _ = registry.system_of_run(RUNS_DIR / run)
        if rs != system:
            raise gr.Error(f"That adapter was trained for {rs}, not {system}.")
        if file:
            try:
                d = store.add_document(HOME, path_of(file), user, bool(do_redact))
            except Exception as e:
                raise gr.Error(f"Could not read this document: {e}")
            name, body = d["name"], doc_text(system, d)
        elif text and text.strip():
            body, _, _ = redact.redact(text) if do_redact else (text, {}, [])
            name = "pasted text"
        elif doc_id:
            d = store.get_document(HOME, doc_id)
            name, body = d["name"], doc_text(system, d)
        else:
            raise gr.Error("Upload a document, choose one already uploaded, or paste its text.")
        s = schema.get_system(HOME, system)
        progress(0.15, desc="Loading the adapter")
        try:
            tr = translator_for(run)
            progress(0.4, desc="Writing the configuration (about a minute for a long document)")
            r = tr.translate(s, name, body)
        except Exception as e:
            raise gr.Error(model_error(e))
        audit.log(HOME, user, "payer.translate", name, system=system, run=run, seconds=r["seconds"],
                  flagged=len([v for v in r["flags"].values() if not v.startswith("filled")]))
        ev = evidence.check(s, r["config"], body)
        for k, e in ev.items():
            if not e["found"]:
                r["flags"][k] = (r["flags"][k] + " · " if k in r["flags"] else "") + "not found in document"
        rows = [{"Field": f["key"], "Label": f["label"], "Value": schema.display(f, r["config"].get(f["key"])),
                 "Note": r["flags"].get(f["key"], ""), "Found in document": evidence_cell(ev.get(f["key"]))}
                for f in s["fields"]]
        cut_note = r["flags"].pop("_document", "")
        flagged = [k for k, v in r["flags"].items() if not v.startswith("filled") or "not found" in v]
        head = (f"**{name}** → {s.get('title')} with adapter `{run}` in {r['seconds']} s. "
                + ("Every field was written in the first pass." if r["first_pass_ok"] else
                   f"{sum(1 for v in r['flags'].values() if v.startswith('filled'))} fields were filled in a second pass.")
                + (f" **{len(flagged)} fields need a person to check:** {', '.join(flagged[:8])}." if flagged else
                   " No field is flagged; an analyst still reviews it before loading.")
                + (f"\n\n**Note:** the {cut_note}. Values from later pages may be missing; train with a longer max "
                   "sequence length to read whole documents." if cut_note else ""))
        stem = slug(Path(name).stem)[:40] or "document"
        out = HOME / "payer" / "exports"
        out.mkdir(parents=True, exist_ok=True)
        jp, cp = out / f"{stem}.{system}.json", out / f"{stem}.{system}.csv"
        jp.write_text(json.dumps({"document": name, "system": system, "adapter": run,
                                  "config": json.loads(store.config_json(s, r["config"])), "flags": r["flags"]},
                                 indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(rows).to_csv(cp, index=False)
        return head, body, pd.DataFrame(rows), [deliver(jp), deliver(cp)]

    # ------------------------------------------------------------------ review
    def create_batch(name, system, run, src, doc_ids, n_test, progress=gr.Progress(), request: gr.Request = None):
        user = access.require(HOME, request, "review")
        busy_check()
        if not run:
            raise gr.Error("Choose the adapter whose configurations will be reviewed.")
        s = schema.get_system(HOME, system)
        if src == "uploaded":
            if not doc_ids:
                raise gr.Error("Choose the documents to review.")
            docs = [{**d, "text": doc_text(system, d)} for d in (store.get_document(HOME, i) for i in doc_ids)]
        else:
            _, data_dir = registry.system_of_run(RUNS_DIR / run)
            docs = [json.loads(l) for l in (data_dir / "eval_config.jsonl").read_text(encoding="utf-8").split("\n")
                    if l.strip()][:int(n_test)]
        tr = translator_for(run)
        try:
            data = review.create_set(HOME, name or f"{run}-{time.strftime('%m%d-%H%M')}", s, run, docs, tr, user,
                                     progress=lambda f, d: progress(f, desc=d))
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "payer.review.create", data["name"], system=system, run=run, items=len(docs))
        ch = review.list_sets(HOME)
        return (f"Created **{data['name']}** with {len(docs)} configurations. Review them below.",
                gr.update(choices=ch, value=data["name"]), gr.update(choices=ch))

    def evidence_cell(e):
        if not e:
            return ""
        if not e["found"]:
            return "⚠ not found in the document"
        return e["snippet"] or "(yes/no or code: check by reading)"

    def item_choices(data):
        return [(f"{i + 1}. {'✓ ' if it['corrected'] is not None else ''}{it['name']}", i)
                for i, it in enumerate(data["items"])]

    def open_item(set_name, i):
        if not set_name:
            return gr.update(), "", pd.DataFrame(), "", ""
        data = review.load_set(HOME, set_name)
        s = schema.get_system(HOME, data["system"])
        i = int(i or 0) if data["items"] else 0
        it = data["items"][i]
        cur = it["corrected"] if it["corrected"] is not None else it["model"]
        ev = evidence.check(s, cur, it["text"])
        df = pd.DataFrame([{"Field": f["key"], "Label": f["label"],
                            "Adapter wrote": schema.display(f, it["model"].get(f["key"])),
                            "Correct value": schema.display(f, cur.get(f["key"])),
                            "Note": it["flags"].get(f["key"], "") + (" · changed" if f["key"] in it["changed"] else ""),
                            "Found in document": evidence_cell(ev.get(f["key"]))}
                           for f in s["fields"]])
        st = review.stats(data, s)
        missing = [k for k, e in ev.items() if not e["found"]]
        info = (f"**{it['name']}**, configured for {s.get('title')} by `{data['run']}`. "
                + (f"Reviewed by {it['reviewer']}, {len(it['changed'])} field(s) changed." if it["corrected"] is not None
                   else "Not reviewed yet. Edit the **Correct value** column where the adapter is wrong, then save.")
                + (f" **{len(missing)} value(s) could not be found in the document** (marked ⚠): check those first."
                   if missing else " Every amount and percentage was found in the document; the column on the right "
                                   "shows where."))
        return gr.update(choices=item_choices(data), value=i), it["text"], df, info, PR.review_stats_html(st)

    def save_item(set_name, i, df, note, request: gr.Request = None):
        user = access.require(HOME, request, "review")
        if not set_name:
            raise gr.Error("Choose a review batch.")
        corrected = {r["Field"]: r["Correct value"] for _, r in df.iterrows()}
        try:
            it = review.save_item(HOME, set_name, int(i), corrected, user, note)
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "payer.review.save", set_name, item=int(i), changed=it["changed"])
        data = review.load_set(HOME, set_name)
        nxt = next((j for j, x in enumerate(data["items"]) if x["corrected"] is None), int(i))
        return (*open_item(set_name, nxt), "")

    def train_next(sets, method, name, request: gr.Request = None):
        user = access.require(HOME, request, "train")
        busy_check()
        if not sets:
            raise gr.Error("Choose the review batches to learn from.")
        datas = [review.load_set(HOME, s) for s in sets]
        runs = {d["run"] for d in datas}
        if len(runs) != 1:
            raise gr.Error("Choose batches that reviewed the same adapter.")
        parent = runs.pop()
        if not any(it["corrected"] is not None for d in datas for it in d["items"]):
            raise gr.Error("Nothing has been reviewed in these batches yet.")
        _, pdata = registry.system_of_run(RUNS_DIR / parent)
        test_ids = {json.loads(l)["id"] for l in (pdata / "eval_config.jsonl").read_text(encoding="utf-8").split("\n")
                    if l.strip()}
        if method == "sft" and not any(it["corrected"] is not None and it["doc_id"] not in test_ids
                                       for d in datas for it in d["items"]):
            raise gr.Error("Every reviewed document is one of the adapter's test documents, which are kept out of "
                           "training so the test stays fair. Review uploaded documents to train the next round.")
        pcfg = json.loads((RUNS_DIR / parent / "config.json").read_text())
        run = slug(name or f"{parent}-r{time.strftime('%m%d-%H%M')}")
        rd = RUNS_DIR / run
        if (rd / "config.json").exists():
            raise gr.Error(f"A run named '{run}' already exists.")
        ds_name = f"payer-review-{run}"
        st = review.build_refine_dataset(HOME, DATASETS_DIR, list(sets), Path(pcfg["data_dir"]), ds_name, user)
        if method == "dpo" and st["feedback"]["preference_pairs"] < 2:
            raise gr.Error("Fewer than 2 reviewed configurations had changes, so there is nothing to prefer. "
                           "Use 'Learn from the corrected configurations' instead.")
        rd.mkdir(parents=True)
        keep = ("base_model", "load_4bit", "lora_r", "lora_alpha", "max_seq_len", "batch_size", "grad_accum",
                "target_modules", "gradient_checkpointing", "overlength")
        cfg = {**{k: pcfg[k] for k in keep if k in pcfg}, "data_dir": str(DATASETS_DIR / ds_name),
               "init_adapter": str(RUNS_DIR / parent / "adapter"), "method": method,
               "learning_rate": 5e-6 if method == "dpo" else float(pcfg.get("learning_rate", 2e-4)) / 2,
               "epochs": 2.0 if method == "dpo" else 1.0, "max_steps": -1, "parent_run": parent,
               "review_sets": list(sets)}
        (rd / "config.json").write_text(json.dumps(cfg, indent=2))
        out = open(rd / "stdout.log", "w")
        STATE["proc"] = subprocess.Popen([sys.executable, "-m", "medtune.train", str(rd)], cwd=ROOT,
                                         stdout=out, stderr=subprocess.STDOUT, env=os.environ.copy())
        STATE["run"] = run
        audit.log(HOME, user, "train.start", run, parent=parent, method=method, review_sets=list(sets),
                  corrections=st["feedback"]["corrections"])
        fb = st["feedback"]
        held = (f" {fb['corrections_on_test_documents']} reviewed test documents were kept out of training so the "
                "test stays fair." if fb["corrections_on_test_documents"] else "")
        return (f"Started **{run}**, continuing from `{parent}` with {fb['corrections_in_training']} reviewed "
                f"configurations added to its training data.{held} It keeps the same test documents, so its accuracy "
                f"is directly comparable. Watch it in **2 · Train**, then evaluate it here.")

    # ------------------------------------------------------------------ evaluate and report
    def do_eval(run, n, base, progress=gr.Progress(), request: gr.Request = None):
        user = access.require(HOME, request, "evaluate")
        busy_check()
        if not run:
            raise gr.Error("Choose an adapter.")
        tr = translator_for(run)
        try:
            res = pe.run(RUNS_DIR / run, HOME, int(n) or None, bool(base), progress=lambda f, d: progress(f, desc=d),
                         translator=tr)
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "payer.evaluate", run, documents=res["documents"], accuracy=round(res["tuned"]["accuracy"], 4))
        return PR.eval_html(res), examples_df(res), adapters_table()

    def examples_df(res):
        if not res["tuned"]["examples"]:
            return pd.DataFrame()
        return pd.DataFrame(res["tuned"]["examples"]).rename(columns={
            "document": "Document", "field": "Field", "label": "Label", "type": "Error",
            "expected": "Configured by people", "got": "Adapter"})

    def show_eval(run):
        res = pe.load(RUNS_DIR / run) if run else None
        if not res:
            return "<div class='mt-empty'>Not evaluated yet. Click Measure field accuracy.</div>", pd.DataFrame()
        return PR.eval_html(res), examples_df(res)

    def make_card(run, owner, approval, approved_by, use, manual, rmin, pfix, plans, request: gr.Request = None):
        user = access.require(HOME, request, "export")
        from medtune import workspace as ws
        if not run:
            raise gr.Error("Choose an adapter.")
        brand = ws.load_branding(HOME)
        try:
            path, page = preport.generate(RUNS_DIR / run, HOME, dict(
                owner=owner or brand["org"], logo=ws.logo_data_uri(HOME, brand), accent=brand["accent"],
                approval=approval, approved_by=approved_by, intended_use=use, manual_minutes=manual,
                review_minutes=rmin, minutes_per_fix=pfix, plans_per_year=plans))
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "export.payer_report_card", run, approval=approval)
        frame = (f'<iframe srcdoc="{html.escape(page)}" style="width:100%;height:900px;border:1px solid #DDE3E7;'
                 f'border-radius:6px" title="Report card preview"></iframe>')
        return deliver(path), frame

    def adapters_table():
        rows = registry.list_adapters(HOME, RUNS_DIR)
        return pd.DataFrame([{"Adapter (run)": r["run"], "Target system": r["system"], "State": r["state"],
                              "Field accuracy": f"{r['accuracy']:.1%}" if r["accuracy"] is not None else "",
                              "Active": "yes" if r["active"] else "",
                              "Continued from": Path(r["refined_from"]).parent.name if r["refined_from"] else "",
                              "Base model": r["base_model"]} for r in rows])

    def set_active(run, request: gr.Request = None):
        user = access.require(HOME, request, "train")
        if not run:
            raise gr.Error("Choose an adapter.")
        s, _ = registry.system_of_run(RUNS_DIR / run)
        registry.set_active(HOME, s, run)
        audit.log(HOME, user, "payer.adapter.activate", run, system=s)
        return f"`{run}` is now the active adapter for {s}. Translate and Review use it by default.", adapters_table()

    # ------------------------------------------------------------------ layout
    first_sys = schema.list_systems(HOME)[0]["name"]
    gr.Markdown("Turn benefit documents into configuration for each claims or benefits system you run. One base "
                "model, one small trained adapter per system, trained on configurations your analysts already "
                "entered and checked by analysts before anything is loaded.")
    stat = gr.HTML(status())
    with gr.Tabs():
        with gr.Tab("Documents and past configurations"):
            with gr.Accordion("Import past work: documents plus what analysts entered", open=True):
                gr.Markdown("Upload benefit documents (PDF, Word, text) and one file with the configurations already "
                            "entered for them. The configurations file can be a CSV with a `document` column and one "
                            "column per field, a long CSV with `document, field, value`, or JSON. Documents are matched "
                            "to configurations by file name. Personal data is masked on upload.")
                with gr.Row():
                    i_sys = gr.Dropdown(sys_choices(), value=first_sys, label="Target system")
                    i_red = gr.Checkbox(True, label="Mask personal data (names, member IDs, dates of birth, phone, email)")
                with gr.Row():
                    i_docs = gr.File(file_count="multiple", file_types=[".pdf", ".docx", ".txt", ".md", ".html"],
                                     label="Benefit documents")
                    i_cfg = gr.File(file_types=[".csv", ".json"], label="Their configurations (CSV or JSON)")
                i_btn = gr.Button("Import", variant="primary")
                i_msg = gr.Markdown()
            with gr.Accordion("Try it with made-up sample plans", open=False):
                gr.Markdown("Generates fictional plans written three different ways (summary of benefits grid, "
                            "schedule of benefits, narrative), with configurations for both sample systems. Use them "
                            "to try the whole flow before real documents arrive.")
                with gr.Row():
                    s_n = gr.Slider(20, 600, 300, step=20, label="Number of plans")
                    s_btn = gr.Button("Add sample plans", scale=0, min_width=170)
                s_msg = gr.Markdown()
            with gr.Accordion("Real public plans from CMS (HealthCare.gov Marketplace)", open=False):
                gr.Markdown(
                    "Insurers selling on HealthCare.gov file every plan with CMS, which publishes the filings free "
                    "([Exchange Public Use Files](https://www.cms.gov/marketplace/resources/data/public-use-files)). "
                    "This downloads them, picks plans, downloads each plan's **Summary of Benefits and Coverage** PDF "
                    "from the insurer's website, and pairs it with what the insurer filed: real documents in many "
                    "insurers' layouts, with real answers, for the **CMS Marketplace filing** target system. A pair is "
                    "kept only if its PDF shows the filed deductible and out-of-pocket maximum.\n\n"
                    "Needs internet. The first run downloads the two CMS files once (Plan Attributes, tens of MB; "
                    "Benefits and Cost Sharing, a few hundred MB), then about one PDF per plan. States that run their "
                    "own exchange (for example CA, NY, NJ, PA) are not in these files. These are individual and "
                    "small-group plans; large-employer plans are not published.")
                with gr.Row():
                    m_year = gr.Dropdown(cms.YEARS, value=2026, label="Plan year")
                    m_states = gr.Dropdown(cms.STATES, value=["MI"], multiselect=True, label="States (empty = all)")
                    m_metal = gr.Dropdown(["Bronze", "Expanded Bronze", "Silver", "Gold", "Platinum", "Catastrophic"],
                                          value=["Bronze", "Expanded Bronze", "Silver", "Gold", "Platinum"],
                                          multiselect=True, label="Metal levels")
                with gr.Row():
                    m_market = gr.CheckboxGroup([("Individual", "individual"), ("Small group (SHOP)", "shop")],
                                                value=["individual", "shop"], label="Market")
                    m_n = gr.Slider(20, 2000, 200, step=20, label="Plans to add")
                with gr.Accordion("Server without internet? Upload the two CMS files instead", open=False):
                    gr.Markdown("Download them in a browser from the CMS page above (Plan Attributes PUF and Benefits "
                                "and Cost Sharing PUF, same plan year) and upload them here. The SBC PDFs still need "
                                "internet.")
                    with gr.Row():
                        m_pa = gr.File(file_types=[".zip", ".csv"], label="Plan Attributes PUF")
                        m_bc = gr.File(file_types=[".zip", ".csv"], label="Benefits and Cost Sharing PUF")
                m_btn = gr.Button("Download and add real plans", variant="primary")
                m_msg = gr.Markdown()
            with gr.Accordion("Training pairs and dataset", open=True):
                with gr.Row():
                    p_sys = gr.Dropdown(sys_choices(), value=first_sys, label="Target system")
                    p_src = gr.Dropdown(source_choices(first_sys), label="Pairs from", scale=1)
                    p_rm = gr.Button("Remove these pairs", scale=0, min_width=170, variant="stop")
                p_msg = gr.Markdown()
                p_df = gr.Dataframe(pairs_table(first_sys), wrap=True, max_height=260, interactive=False,
                                    column_widths=["48%", "14%", "10%", "14%", "14%"],
                                    label="Pairs: click a row to see the document and its configuration")
                v_head = gr.Markdown("Click a row in the table to see the document beside the configuration "
                                     "stored for it.")
                with gr.Row():
                    v_doc = gr.Textbox(lines=22, max_lines=22, label="Document", interactive=False)
                    v_cfg = gr.Dataframe(wrap=True, max_height=520, label="Configuration analysts entered",
                                         column_widths=["20%", "32%", "14%", "18%", "16%"])
                with gr.Row():
                    b_name = gr.Textbox(label="Dataset name (optional)")
                    b_test = gr.Slider(0.05, 0.4, 0.15, step=0.05, label="Share held out for testing")
                    b_btn = gr.Button("Build training dataset", variant="primary", scale=0, min_width=200)
                b_out = gr.HTML()
            with gr.Accordion("Upload documents to translate or review (no configuration yet)", open=False):
                with gr.Row():
                    u_files = gr.File(file_count="multiple", file_types=[".pdf", ".docx", ".txt", ".md", ".html"],
                                      label="Documents")
                    u_red = gr.Checkbox(True, label="Mask personal data")
                u_btn = gr.Button("Upload")
                u_msg = gr.Markdown()
                with gr.Row():
                    d_docs = gr.Dropdown(doc_choices(), multiselect=True, label="Delete documents from the library "
                                         "(for retention rules)", scale=4)
                    d_btn = gr.Button("Delete", variant="stop", scale=0, min_width=110)
                d_msg = gr.Markdown()

        with gr.Tab("Translate a document"):
            with gr.Row():
                t_sys = gr.Dropdown(sys_choices(), value=first_sys, label="Target system")
                t_run = gr.Dropdown(adapter_choices(first_sys), label="Adapter", allow_custom_value=True)
            with gr.Row():
                t_file = gr.File(file_types=[".pdf", ".docx", ".txt", ".md", ".html"], label="Upload a document")
                t_doc = gr.Dropdown(doc_choices(), value=None, label="…or choose an uploaded document")
            t_text = gr.Textbox(lines=4, label="…or paste the text")
            with gr.Row():
                t_red = gr.Checkbox(True, label="Mask personal data")
                t_btn = gr.Button("Write the configuration", variant="primary", scale=0, min_width=240)
            t_head = gr.Markdown()
            with gr.Row():
                t_body = gr.Textbox(lines=26, max_lines=26, label="Document (as the model read it)", interactive=False,
                                    scale=2)
                t_df = gr.Dataframe(wrap=True, max_height=620, label="Configuration", scale=3,
                                    column_widths=["16%", "24%", "12%", "16%", "32%"])
            t_files = gr.File(label="Download (JSON for loading tools, CSV worksheet)", file_count="multiple")

        with gr.Tab("Analyst review"):
            with gr.Accordion("Create a review batch", open=False):
                with gr.Row():
                    c_name = gr.Textbox(label="Batch name (optional)")
                    c_sys = gr.Dropdown(sys_choices(), value=first_sys, label="Target system")
                    c_run = gr.Dropdown(adapter_choices(first_sys), label="Adapter", allow_custom_value=True)
                c_src = gr.Radio([("Uploaded documents", "uploaded"),
                                  ("The adapter's test documents (to check the evaluation)", "test")],
                                 value="uploaded", label="Documents")
                with gr.Row():
                    c_docs = gr.Dropdown(doc_choices(), multiselect=True, label="Uploaded documents")
                    c_n = gr.Slider(1, 100, 10, step=1, label="Test documents")
                c_btn = gr.Button("Write configurations for review", variant="primary")
                c_msg = gr.Markdown()
            with gr.Row():
                r_set = gr.Dropdown(review.list_sets(HOME), value=None, label="Review batch", scale=2)
                r_item = gr.Dropdown([], label="Configuration", scale=3)
            r_stats = gr.HTML()
            r_info = gr.Markdown()
            with gr.Row():
                r_doc = gr.Textbox(lines=28, max_lines=28, label="Document", interactive=False, scale=2)
                r_df = gr.Dataframe(wrap=True, max_height=640, interactive=True, static_columns=[0, 1, 2, 4, 5], scale=3,
                                    label="Fields: edit the Correct value column",
                                    column_widths=["14%", "20%", "12%", "13%", "13%", "28%"])
            with gr.Row():
                r_note = gr.Textbox(label="Note (optional)", scale=3)
                r_save = gr.Button("Save and open next", variant="primary", scale=1)
            with gr.Accordion("Train the next round from these reviews", open=False):
                gr.Markdown("Reviewed configurations are added to the training pairs (marked as analyst "
                            "corrections) and a new run continues from the reviewed adapter. It keeps the same test "
                            "documents, so you can see whether accuracy went up.")
                with gr.Row():
                    n_sets = gr.Dropdown(review.list_sets(HOME), multiselect=True, label="Review batches")
                    n_method = gr.Radio([("Learn from the corrected configurations (recommended)", "sft"),
                                         ("Preference tuning: corrected over original (DPO)", "dpo")],
                                        value="sft", label="Method")
                    n_name = gr.Textbox(label="New run name (optional)")
                n_btn = gr.Button("Start training")
                n_msg = gr.Markdown()

        with gr.Tab("Evaluate and report card"):
            with gr.Row():
                e_run = gr.Dropdown(adapter_choices(), value=None, label="Adapter", scale=3)
                e_n = gr.Number(0, label="Test documents (0 = all)", precision=0, scale=1)
                e_base = gr.Checkbox(False, label="Also score the base model (slower)", scale=1)
                e_btn = gr.Button("Measure field accuracy", variant="primary", scale=1)
            e_html = gr.HTML()
            e_df = gr.Dataframe(wrap=True, max_height=320, label="Example differences")
            with gr.Accordion("Report card", open=False):
                with gr.Row():
                    rc_owner = gr.Textbox(label="Organisation")
                    rc_appr = gr.Dropdown(["Pilot", "Approved for analyst-assisted use", "Not approved"],
                                          value="Pilot", label="Status")
                    rc_by = gr.Textbox(label="Approved by")
                rc_use = gr.Textbox(label="Intended use (optional)", lines=2)
                gr.Markdown("Time estimate: replace these with your team's own timings.")
                with gr.Row():
                    rc_man = gr.Number(90, label="Minutes to configure a plan by hand")
                    rc_rev = gr.Number(15, label="Minutes to review a generated configuration")
                    rc_fix = gr.Number(2, label="Minutes per field fixed")
                    rc_plans = gr.Number(0, label="Plans per year (optional)", precision=0)
                rc_btn = gr.Button("Create report card")
                rc_file = gr.File(label="Report card (HTML: open in a browser, print to PDF)")
                rc_view = gr.HTML()

        with gr.Tab("Target systems"):
            gr.Markdown("A target system is described by its fields: key, label, area, type (money, percent, int, "
                        "bool, enum, code, text), allowed values or a pattern, and whether it is required. The two "
                        "sample systems are illustrative layouts, not any vendor's real fields: add your own for each "
                        "system you configure (for example one per platform or line of business).")
            with gr.Row():
                y_sys = gr.Dropdown(sys_choices(), value=first_sys, label="System")
                y_del = gr.Button("Delete this system", scale=0, min_width=170, variant="stop")
            y_note = gr.Markdown()
            y_df = gr.Dataframe(wrap=True, max_height=380)
            with gr.Row():
                y_file = gr.File(file_types=[".json", ".csv"], label="Definition (JSON, or CSV of fields)")
                with gr.Column():
                    y_name = gr.Textbox(label="Short name (lowercase, e.g. platform-commercial)")
                    y_title = gr.Textbox(label="Display name")
                    y_save = gr.Button("Add or update system", variant="primary")
            with gr.Row():
                y_tpl = gr.Button("Download a CSV template", scale=0, min_width=220)
                y_tfile = gr.File(label="Template")
            y_msg = gr.Markdown()

        with gr.Tab("Adapters"):
            gr.Markdown("Every finished run trained on a payer dataset is an adapter for one system. The active adapter "
                        "is used by default in Translate and Review; otherwise the most accurate one is.")
            a_df = gr.Dataframe(adapters_table(), wrap=True)
            with gr.Row():
                a_run = gr.Dropdown(adapter_choices(), label="Adapter", allow_custom_value=True)
                a_btn = gr.Button("Make active for its system", scale=0, min_width=220)
            a_msg = gr.Markdown()

    # ------------------------------------------------------------------ wiring
    i_btn.click(do_import, [i_sys, i_docs, i_cfg, i_red], [i_msg, p_df, stat]).then(
        on_pairs_system, p_sys, [p_df, p_src])
    s_btn.click(do_samples, s_n, [s_msg, stat]).then(on_pairs_system, p_sys, [p_df, p_src])
    m_btn.click(do_cms, [m_year, m_states, m_metal, m_market, m_n, m_pa, m_bc], [m_msg, stat, p_sys]).then(
        on_pairs_system, p_sys, [p_df, p_src])
    p_sys.change(on_pairs_system, p_sys, [p_df, p_src])
    p_df.select(preview_pair, p_sys, [v_head, v_doc, v_cfg])
    p_rm.click(remove_pairs, [p_sys, p_src], [p_msg, p_df, stat, p_src])
    ds_event = b_btn.click(build_ds, [p_sys, b_name, b_test], [b_out, stat])
    u_btn.click(upload_docs, [u_files, u_red], [u_msg, t_doc, c_docs, stat]).then(
        lambda: gr.update(choices=doc_choices()), None, d_docs)
    d_btn.click(delete_docs, d_docs, [d_msg, d_docs, t_doc, c_docs, stat])
    t_sys.change(on_system, t_sys, t_run)
    t_btn.click(do_translate, [t_sys, t_run, t_doc, t_file, t_text, t_red], [t_head, t_body, t_df, t_files])
    c_sys.change(on_system, c_sys, c_run)
    c_btn.click(create_batch, [c_name, c_sys, c_run, c_src, c_docs, c_n], [c_msg, r_set, n_sets]).then(
        open_item, [r_set, gr.State(0)], [r_item, r_doc, r_df, r_info, r_stats])
    r_set.change(lambda s: open_item(s, 0), r_set, [r_item, r_doc, r_df, r_info, r_stats])
    r_item.input(open_item, [r_set, r_item], [r_item, r_doc, r_df, r_info, r_stats])
    r_save.click(save_item, [r_set, r_item, r_df, r_note], [r_item, r_doc, r_df, r_info, r_stats, r_note])
    n_btn.click(train_next, [n_sets, n_method, n_name], n_msg)
    e_btn.click(do_eval, [e_run, e_n, e_base], [e_html, e_df, a_df])
    e_run.change(show_eval, e_run, [e_html, e_df])
    rc_btn.click(make_card, [e_run, rc_owner, rc_appr, rc_by, rc_use, rc_man, rc_rev, rc_fix, rc_plans],
                 [rc_file, rc_view])
    y_sys.change(show_system, y_sys, [y_df, y_note])
    y_save.click(save_sys, [y_file, y_name, y_title], [y_msg, y_sys, i_sys, p_sys, t_sys, c_sys])
    y_del.click(delete_sys, y_sys, [y_msg, y_sys, i_sys, p_sys, t_sys, c_sys])
    y_tpl.click(template, None, y_tfile)
    a_btn.click(set_active, a_run, [a_msg, a_df])

    def refresh():
        sc = sys_choices()
        return (status(), on_system(first_sys), on_system(first_sys),
                gr.update(choices=adapter_choices()), gr.update(choices=adapter_choices()), adapters_table(),
                gr.update(choices=doc_choices(), value=None), gr.update(choices=doc_choices()),
                gr.update(choices=review.list_sets(HOME)), gr.update(choices=review.list_sets(HOME)),
                *show_system(first_sys))
    load = (refresh, None, [stat, t_run, c_run, e_run, a_run, a_df, t_doc, c_docs, r_set, n_sets, y_df, y_note])
    return {"load": load, "dataset_built": ds_event}
