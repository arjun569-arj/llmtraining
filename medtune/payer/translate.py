"""Benefit document -> target-system configuration, with output that is always complete and well-formed.

1. The model writes the whole configuration as JSON (the answer is forced to start with '{"').
2. Every key/value it wrote is read back even if the JSON as a whole is broken, then checked against the
   system's field types, allowed values and patterns.
3. Any field that is missing or invalid gets a second, focused pass: the model continues from the exact text
   '{..., "FIELD": ' with everything before it filled in, and only that value is read.
4. A field that still has no valid value is left empty and flagged for the analyst.

So the result always has every key and only valid values; flags show where a person must look.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import schema
from .store import _plain, build_messages

_DEC = json.JSONDecoder()
_KEY = re.compile(r'"([A-Za-z0-9_.\-]+)"\s*:\s*')


def read_pairs(text: str) -> tuple[dict, bool]:
    """All "key": value pairs in model output, tolerating truncation and stray text. (values, parsed_cleanly)"""
    s = text.strip()
    try:
        obj = json.loads(s[s.index("{"): s.rindex("}") + 1])
        if isinstance(obj, dict):
            return obj, True
    except (ValueError, json.JSONDecodeError):
        pass
    out = {}
    for m in _KEY.finditer(s):
        try:
            v, _ = _DEC.raw_decode(s, m.end())
        except json.JSONDecodeError:
            raw = re.match(r"[^,}\n]+", s[m.end():])
            if not raw:
                continue
            v = raw.group().strip()
        if not isinstance(v, (dict, list)):
            out.setdefault(m.group(1), v)
    return out, False


def _first_value(text: str):
    t = text.lstrip()
    try:
        v, _ = _DEC.raw_decode(t)
        return v
    except json.JSONDecodeError:
        m = re.match(r"[^,}\n]+", t)
        return m.group().strip().strip('"') if m else None


class Translator:
    """Holds one model in memory (the base model plus a run's adapter)."""

    def __init__(self, run_dir: str | Path | None = None, session=None):
        if session is None:
            from ..serve import ChatSession
            session = ChatSession(run_dir)
        self.session = session

    def translate(self, system: dict, name: str, text: str, use_adapter: bool = True) -> dict:
        from ..modeling import render_prompt
        t0 = time.time()
        msgs = build_messages(system, name, text)
        budget = max(256, sum(10 + len(f["key"]) // 3 for f in system["fields"]) + 12 * len(system["fields"]))
        raw = '{"' + self.session.generate(msgs, use_adapter=use_adapter, max_new_tokens=budget, temperature=0,
                                           repetition_penalty=1.0, prefix='{"')
        values, clean = read_pairs(raw)
        cfg, problems = schema.coerce_config(system, values)
        first_pass_ok = clean and not problems
        flags: dict[str, str] = {}
        if problems:
            base = render_prompt(self.session.tok, msgs)
            order = [f["key"] for f in system["fields"]]
            fields = {f["key"]: f for f in system["fields"]}
            for i, k in enumerate(order):
                if k not in problems:
                    continue
                before = ", ".join(f'"{kk}": {json.dumps(_plain(cfg[kk]), ensure_ascii=False)}' for kk in order[:i])
                prefix = "{" + before + (", " if before else "") + f'"{k}": '
                out = self.session.complete(base + prefix, use_adapter=use_adapter, max_new_tokens=24)
                v, ok = schema.normalize(fields[k], _first_value(out))
                if ok:
                    cfg[k] = v
                    flags[k] = "filled in a second pass"
                else:
                    cfg[k] = None
                    flags[k] = "no valid value"
        for f in system["fields"]:
            if f.get("required") and cfg.get(f["key"]) is None:
                flags[f["key"]] = "required, empty"
        return {"config": cfg, "flags": flags, "first_pass_ok": first_pass_ok, "raw": raw,
                "errors": schema.validate(system, cfg), "seconds": round(time.time() - t0, 1)}

    def close(self):
        self.session.close()
