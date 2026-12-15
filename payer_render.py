"""HTML pieces for the payer configuration tab. Reuses the app's visual language (ui_render.CSS)."""
from __future__ import annotations

import html

import ui_render

E = html.escape

PAYER_CSS = """
.pc-steps { display:grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: 4px 0 10px; color: var(--ink); }
.pc-step { padding: 10px 12px 10px 0; border-top: 3px solid var(--rule); }
.pc-step.done { border-color: var(--val); } .pc-step.now { border-color: var(--ink); }
.pc-step b { display:block; font-size: 14px; } .pc-step span { font-size: 12.5px; color: var(--ink-soft); }
.pc-step.done b::before { content: "✓ "; color: var(--val); }
.pc-tbl { width:100%; border-collapse: collapse; font-size: 14px; color: var(--ink); margin-top: 6px; }
.pc-tbl th, .pc-tbl td { text-align:left; padding: 7px 8px; border-bottom: 1px solid var(--rule); }
.pc-tbl th { color: var(--ink-soft); font-weight: 600; } .pc-tbl td.n { text-align:right; }
.pc-next { margin-top: 10px; font-size: 14.5px; color: var(--ink); }
.pc-flag { color: var(--crimson); font-weight: 600; }
@media (max-width: 760px) { .pc-steps { grid-template-columns: 1fr 1fr; } }
"""
ui_render.CSS += PAYER_CSS


def status_html(counts: list[dict], adapters: list[dict], n_reviews: int, n_docs: int) -> str:
    has_pairs = any(c["pairs"] for c in counts)
    has_real = any(c["by_source"].get("import") or c["by_source"].get("review") or c["by_source"].get("cms")
                   for c in counts)
    has_adapter = any(a["has_adapter"] for a in adapters)
    has_eval = any(a["accuracy"] is not None for a in adapters)
    steps = [("Describe the target system", "Fields, types and allowed values", True),
             ("Add past configurations", "Documents with what analysts entered", has_pairs),
             ("Train an adapter", "One per target system", has_adapter),
             ("Measure field accuracy", "On documents it never saw", has_eval),
             ("Review with analysts", "Corrections feed the next round", n_reviews > 0)]
    first_open = next((i for i, s in enumerate(steps) if not s[2]), None)
    st = "".join(f'<div class="pc-step {"done" if d else "now" if i == first_open else ""}"><b>{E(t)}</b>'
                 f'<span>{E(s)}</span></div>' for i, (t, s, d) in enumerate(steps))
    rows = []
    for c in counts:
        ads = [a for a in adapters if a["system"] == c["system"] and a["has_adapter"]]
        act = next((a for a in ads if a["active"]), None) or (max(ads, key=lambda a: a["accuracy"] or 0) if ads else None)
        src = ", ".join(f"{v} {k}" for k, v in c["by_source"].items()) or "none yet"
        acc = f"{act['accuracy']:.1%}" if act and act["accuracy"] is not None else "—"
        rows.append(f"<tr><td><b>{E(c['title'])}</b></td><td class='n'>{c['pairs']:,}</td><td>{E(src)}</td>"
                    f"<td class='n'>{len(ads)}</td><td>{E(act['run']) if act else '—'}</td><td class='n'>{acc}</td></tr>")
    nxt = {0: "", 1: "Next: import documents with the configurations analysts already entered (or add sample plans to "
                    "try the flow), then build a training dataset.",
           2: "Next: open 2 · Train, choose the payer dataset you built, click Recommend settings, then Start.",
           3: "Next: measure the adapter's field accuracy in Evaluate and report card.",
           4: "Next: create a review batch so analysts can check generated configurations."}.get(first_open, "")
    if first_open is None and not has_real:
        nxt = ("Everything so far uses made-up sample plans. Import real documents with their configurations to "
               "measure accuracy on your own plans.")
    return (f'<div class="mt-ds"><div class="pc-steps">{st}</div>'
            f'<table class="pc-tbl"><tr><th>Target system</th><th style="text-align:right">Training pairs</th>'
            f'<th>From</th><th style="text-align:right">Adapters</th><th>Active adapter</th>'
            f'<th style="text-align:right">Field accuracy</th></tr>{"".join(rows)}</table>'
            f'<div class="pc-next">{E(nxt)} {n_docs} uploaded document{"s" if n_docs != 1 else ""} on file.</div></div>')


def dataset_html(name: str, st: dict) -> str:
    L = st["lengths"]
    seq = min(8192, ((int(L["p95"] * 1.05) + 127) // 128) * 128)
    src = ", ".join(f"{v:,} {k}" for k, v in st["by_source"].items())
    return (f'<div class="mt-ds"><h3>Dataset “{E(name)}” is ready</h3>'
            f'<div class="sub">{st["train"]:,} training documents ({E(src)}), {st["val"]} for validation and '
            f'{st["eval_config"]} held-out test documents for {E(st["system_title"])}.</div>'
            f'<div class="mt-note info">Documents with their instructions are about {L["median"]:,} tokens (95% under '
            f'{L["p95"]:,}). Set <b>Max sequence length</b> to at least <b>{seq:,}</b> in 2 · Train so no configuration '
            f'is cut off; <b>Recommend settings</b> does this for you. Then open 2 · Train, choose this dataset and '
            f'start training.</div></div>')


def eval_html(res: dict) -> str:
    t, b = res["tuned"], res.get("base")
    if b:
        d = (t["accuracy"] - b["accuracy"]) * 100
        cmp = (f", up from {b['accuracy']:.1%} for the base model." if d > 0.05 else
               f", down from {b['accuracy']:.1%} for the base model." if d < -0.05 else ", the same as the base model.")
    else:
        cmp = "."
    head = f"The adapter set {t['accuracy']:.1%} of fields exactly as analysts had" + cmp
    vit = [("Fields correct", f"{t['accuracy']:.1%}", f"{t['correct']:,} of {t['fields']:,}"),
           ("Plans fully correct", f"{t['plans_all_correct']:.0%}", f"of {t['plans']} test documents"),
           ("Fields to fix per plan", f"{t['wrong_fields_per_plan']:.1f}",
            f"{t['flagged_fields_per_plan']:.1f} flagged for the analyst"),
           ("Complete on first pass", f"{t['first_pass_ok']:.0%}",
            f"{t['second_pass_fields_per_plan']:.1f} fields per plan filled in a second pass"),
           ("Time per plan", f"{t['seconds_per_plan']:.0f} s", "on this GPU")]
    vitals = "".join(f'<div class="mt-vital"><div class="k">{E(k)}</div><div class="v">{v}</div>'
                     f'<div class="s">{E(s)}</div></div>' for k, v, s in vit)
    rows = []
    for c, v in t["by_category"].items():
        bv = (b["by_category"].get(c) or {}).get("accuracy") if b else None
        bars = (f'<div class="mt-b base"><i style="width:{bv * 85:.1f}%"></i><span>{bv:.1%}</span></div>' if bv is not None else "")
        bars += f'<div class="mt-b tuned"><i style="width:{v["accuracy"] * 85:.1f}%"></i><span>{v["accuracy"]:.1%}</span></div>'
        if bv is not None:
            d = (v["accuracy"] - bv) * 100
            delta = f'<div class="mt-delta {"up" if d > 0.05 else "down" if d < -0.05 else "flat"}">{d:+.1f} pts</div>'
        else:
            delta = '<div class="mt-delta flat"></div>'
        rows.append(f'<div class="mt-row"><div class="name">{E(c)}<small>{v["n"]:,} fields</small></div>'
                    f'<div class="mt-bars">{bars}</div>{delta}</div>')
    err = t["errors"]
    weak = ", ".join(f"{E(w['label'])} ({w['accuracy']:.0%})" for w in t["weakest_fields"][:5])
    legend = ('<div class="mt-legend"><i style="background:#B8C4CE;margin-left:0"></i>Base model'
              '<i style="background:var(--val)"></i>Adapter</div>') if b else ""
    return (f'<div class="mt-cmp"><h3>{E(head)}</h3><div class="sub">{res["documents"]} test documents the adapter '
            f'never trained on, scored field by field against the configurations people entered '
            f'({E(res["system_title"])}).</div><div class="mt-vitals">{vitals}</div>{"".join(rows)}{legend}'
            f'<div class="mt-legend" style="margin-top:12px">Errors: {err["wrong"]} wrong values, {err["missing"]} left '
            f'empty, {err["extra"]} filled where people left the field empty. '
            f'{t.get("unsupported_per_plan", 0):.1f} values per plan could not be found in the document text.'
            + (f' Weakest fields: {weak}.' if weak else '') + '</div></div>')


def review_stats_html(st: dict) -> str:
    if not st["reviewed"]:
        return f'<div class="mt-ds"><div class="sub">{st["items"]} configurations waiting for review.</div></div>'
    cats = ", ".join(f"{E(k)} {v}" for k, v in list(st["changes_by_category"].items())[:5]) or "none"
    return (f'<div class="mt-ds"><h3>{st["reviewed"]} of {st["items"]} reviewed</h3>'
            f'<div class="mt-bar"><i style="width:{st["reviewed"] / st["items"] * 100:.0f}%"></i></div>'
            f'<div class="sub">{st["fields_changed"]} of {st["fields_checked"]:,} fields changed '
            f'({st["accepted_share"]:.1%} accepted as written); {st["accepted_unchanged"]} configurations needed no '
            f'change. Changes by area: {cats}.</div></div>')
