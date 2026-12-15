"""Payer report card: what a plan's configuration and compliance leads need to approve an adapter."""
from __future__ import annotations

import hashlib
import html
import json
import time
from pathlib import Path

from . import evaluate, review, schema
from .registry import system_of_run

E = lambda s: html.escape(str(s))

CSS = """
:root{--ink:#1B2A3A;--soft:#5A6B7B;--rule:#DDE3E7;--teal:#0F7C78;--bad:#B4233C;--chip:#EEF2F4;--accent:#0F7C78}
*{box-sizing:border-box} body{margin:0;background:#F5F7F8;color:var(--ink);font:15px/1.5 "Public Sans",system-ui,sans-serif;
font-variant-numeric:tabular-nums} main{max-width:900px;margin:0 auto;padding:32px 20px 60px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;border-bottom:3px solid var(--accent);
padding-bottom:14px;margin-bottom:22px;flex-wrap:wrap} header img{max-height:44px}
h1{font-size:28px;line-height:1.15;margin:0;letter-spacing:-.01em} .sub{color:var(--soft);font-size:14px}
h2{font-size:18px;margin:30px 0 8px} section{background:#fff;border:1px solid var(--rule);border-radius:6px;padding:18px 20px;margin-top:14px}
.lead{font-size:19px;font-weight:600;max-width:62ch;margin:0 0 6px}
.vitals{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin-top:12px}
.vitals div{padding:6px 12px 6px 0} .vitals b{display:block;font-size:24px} .vitals span{color:var(--soft);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:14px} th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--soft);font-weight:600} td.n{text-align:right;white-space:nowrap}
.bar{height:10px;background:var(--chip);border-radius:2px;min-width:120px} .bar i{display:block;height:100%;background:var(--accent);border-radius:2px}
.bar i.base{background:#B8C4CE} .mono{font-family:ui-monospace,monospace;font-size:12.5px}
.sign{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:10px} .sign div{border-top:1px solid var(--ink);padding-top:6px;color:var(--soft);font-size:13px}
.note{border-left:3px solid var(--bad);background:rgba(180,35,60,.06);padding:10px 12px;font-size:14px;margin-top:10px}
small{color:var(--soft)} @media print{body{background:#fff} section{break-inside:avoid}}
@media (max-width:600px){.sign{grid-template-columns:1fr}}
"""


def _sha(p: Path) -> str | None:
    f = p / "adapter" / "adapter_model.safetensors"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None


def _bar(v: float | None, cls: str = "") -> str:
    if v is None:
        return ""
    return f'<div class="bar"><i class="{cls}" style="width:{v * 100:.1f}%"></i></div>'


def generate(run_dir: Path, home: Path, meta: dict) -> tuple[Path, str]:
    """meta: owner, logo (data URI), accent, approval, approved_by, intended_use, manual_minutes, review_minutes,
    minutes_per_fix, plans_per_year"""
    run_dir = Path(run_dir)
    ev = evaluate.load(run_dir)
    if not ev:
        raise ValueError("Run the field-by-field evaluation for this adapter first.")
    sysname, data_dir = system_of_run(run_dir)
    system = schema.get_system(home, sysname)
    cfg = json.loads((run_dir / "config.json").read_text())
    ds = json.loads((data_dir / "stats.json").read_text())
    t, b = ev["tuned"], ev.get("base")
    accent = meta.get("accent") or "#0F7C78"

    # review history for this run
    sets = [review.load_set(home, s) for s in review.list_sets(home)]
    sets = [s for s in sets if s["run"] == run_dir.name]
    rv = [review.stats(s, system) for s in sets]
    reviewed = sum(r["reviewed"] for r in rv)
    changed = sum(r["fields_changed"] for r in rv)
    checked = sum(r["fields_checked"] for r in rv)

    # time estimate (assumptions are printed beside it)
    manual = float(meta.get("manual_minutes") or 90)
    rev_min = float(meta.get("review_minutes") or 15)
    per_fix = float(meta.get("minutes_per_fix") or 2)
    plans = int(meta.get("plans_per_year") or 0)
    assisted = rev_min + per_fix * t["wrong_fields_per_plan"]
    saved = max(0.0, manual - assisted)

    lead = (f"On {ev['documents']} test documents it never trained on, the adapter set {t['accuracy']:.1%} of "
            f"{system.get('title')} fields exactly as people had configured them")
    if b:
        d = (t["accuracy"] - b["accuracy"]) * 100
        lead += (f", up from {b['accuracy']:.1%} for the base model." if d > 0.05 else
                 f", down from {b['accuracy']:.1%} for the base model." if d < -0.05 else ", the same as the base model.")
    else:
        lead += "."
    from ..train import DEFAULTS
    cfg = {**DEFAULTS, **cfg}
    sub = " · ".join(x for x in (run_dir.name, system.get("title"), meta.get("owner"), time.strftime("%d %b %Y")) if x)

    cats = "".join(
        f"<tr><td>{E(c)}</td><td class='n'>{v['n']:,}</td><td>{_bar(v['accuracy'])}</td><td class='n'><b>{v['accuracy']:.1%}</b></td>"
        + (f"<td class='n'>{(b['by_category'].get(c) or {}).get('accuracy', 0):.1%}</td>" if b else "") + "</tr>"
        for c, v in t["by_category"].items())
    weak = "".join(f"<tr><td>{E(w['label'])} <small class='mono'>{E(w['field'])}</small></td>"
                   f"<td class='n'>{w['accuracy']:.0%}</td></tr>" for w in t["weakest_fields"])
    ex = "".join(f"<tr><td>{E(x['document'])}</td><td>{E(x['label'])}</td><td>{E(x['expected'])}</td>"
                 f"<td>{E(x['got'])}</td><td>{E(x['type'])}</td></tr>" for x in t["examples"][:15])
    src = "".join(f"<tr><td>{E({'sample': 'Made-up sample plans', 'import': 'Your past configurations', 'review': 'Analyst corrections'}.get(k, k))}</td>"
                  f"<td class='n'>{v:,}</td></tr>" for k, v in ds.get("by_source", {}).items())
    prov = ds.get("provenance", {})
    sha = _sha(run_dir)
    logo = f'<img src="{meta["logo"]}" alt="">' if meta.get("logo") else ""
    sample_note = ""
    if set(ds.get("by_source", {})) <= {"sample"}:
        sample_note = ("<div class='note'>This adapter was trained and tested only on made-up sample plans. The figures show "
                       "the method works; they say nothing yet about accuracy on your real documents.</div>")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Configuration report card</title><style>{CSS.replace('--accent:#0F7C78', '--accent:' + accent)}</style></head><body><main>
<header><div><h1>Configuration report card</h1><div class="sub">{E(sub)}</div></div>{logo}</header>
<section><p class="lead">{E(lead)}</p>
<div class="vitals"><div><b>{t['accuracy']:.1%}</b><span>fields correct</span></div>
<div><b>{t['plans_all_correct']:.0%}</b><span>plans with every field correct</span></div>
<div><b>{t['wrong_fields_per_plan']:.1f}</b><span>fields to fix per plan</span></div>
<div><b>{t['first_pass_ok']:.0%}</b><span>complete on the first pass</span></div>
<div><b>{t['seconds_per_plan']:.0f} s</b><span>per plan</span></div></div>{sample_note}</section>

<h2>Accuracy by benefit area</h2><section><table><tr><th>Area</th><th class='n'>Fields tested</th><th></th>
<th class='n'>Adapter</th>{"<th class='n'>Base model</th>" if b else ""}</tr>{cats}</table>
<p><small>Errors: {t['errors']['wrong']} wrong values, {t['errors']['missing']} left empty, {t['errors']['extra']} filled where
the configuration has no value. {t['flagged_fields_per_plan']:.1f} fields per plan were flagged for the analyst, and
{t.get('unsupported_per_plan', 0):.1f} values per plan could not be found in the document text.</small></p>
{"<h3 style='font-size:15px;margin:14px 0 4px'>Weakest fields</h3><table>" + weak + "</table>" if weak else ""}</section>

<h2>Time per plan (estimate)</h2><section>
<p class="lead">About {saved:.0f} minutes saved per plan: {manual:.0f} minutes to configure by hand, against
{assisted:.0f} minutes to review and fix the adapter's output.</p>
<small>Assumptions, set when this card was generated: {rev_min:.0f} minutes to review a generated configuration and
{per_fix:.0f} minutes per field fixed, with {t['wrong_fields_per_plan']:.1f} fields to fix per plan as measured above.
{f"At {plans:,} plans a year that is about {saved * plans / 60:,.0f} analyst hours." if plans else ""}
Replace these with your team's own timings.</small></section>

<h2>Analyst review</h2><section>{f"<p>{reviewed} configurations reviewed by {', '.join(map(E, sorted({x for r in rv for x in r['reviewers']}))) or 'analysts'}; "
f"{changed} of {checked:,} fields changed ({1 - changed / checked:.1%} accepted as written).</p>" if checked else
"<p>No analyst review recorded for this adapter yet.</p>"}</section>

<h2>Data and training</h2><section><table>
<tr><th>Base model</th><td>{E(cfg.get('base_model'))}</td></tr>
<tr><th>Method</th><td>LoRA adapter (rank {cfg.get('lora_r')}){', 4-bit QLoRA' if cfg.get('load_4bit') else ''}{', continued from ' + E(Path(cfg['init_adapter']).parent.name) if cfg.get('init_adapter') else ''}</td></tr>
<tr><th>Dataset</th><td>{E(data_dir.name)}: {ds['train']:,} training documents, {ds['eval_config']} held-out test documents
{'(same test set as ' + E(prov['test_set_from']) + ')' if prov.get('test_set_from') else ''}</td></tr>
<tr><th>Personal data</th><td>Masked on upload (pattern-based); {prov.get('skipped_pairs_with_problems', 0)} pairs with invalid values left out</td></tr>
<tr><th>Built</th><td>{E(prov.get('built_at', ''))} by {E(prov.get('built_by') or 'unknown')}</td></tr>
<tr><th>Adapter fingerprint</th><td class="mono">{sha or 'not saved'}</td></tr></table>
<table style="margin-top:10px"><tr><th>Training data</th><th class='n'>Documents</th></tr>{src}</table></section>

<h2>Example differences</h2><section><table><tr><th>Document</th><th>Field</th><th>Configured by people</th>
<th>Adapter</th><th>Type</th></tr>{ex or '<tr><td colspan=5>None</td></tr>'}</table></section>

<h2>Use and approval</h2><section><table>
<tr><th>Intended use</th><td>{E(meta.get('intended_use') or 'Drafts benefit configurations for analyst review. Every configuration is checked by a configuration analyst before it is loaded.')}</td></tr>
<tr><th>Status</th><td>{E(meta.get('approval') or 'Pilot')}</td></tr></table>
<div class="sign"><div>Configuration lead{(': ' + E(meta['approved_by'])) if meta.get('approved_by') else ''}</div><div>Compliance</div></div>
</section></main></body></html>"""
    out = run_dir / "payer_report.html"
    out.write_text(page, encoding="utf-8")
    return out, page
