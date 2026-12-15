"""Where in the document does a configured value come from?

For amounts, percentages and named values, find the place in the document that shows the value, preferring the
place closest to the field's own words (e.g. "$25" near "primary care"). A value that appears nowhere in the
document is flagged: either the model made it up, or it was worked out (for example a family amount derived from
an individual one) and a person should check it.
"""
from __future__ import annotations

import re

from . import schema

_STOP = {"visit", "care", "services", "service", "the", "and", "for", "with", "from", "applies", "required",
         "individual", "family", "network", "in-network", "out-of-network", "copay", "coinsurance", "deductible",
         "maximum", "limit", "plan", "per", "year", "drugs", "tests"}


def _patterns(field: dict, v) -> list[str]:
    t = field.get("type")
    if v is None or isinstance(v, bool) or t in ("bool", "code", "text"):
        return []
    if t == "money":
        v = float(v)
        if v == 0:
            return [r"\$\s?0(?:\.00)?(?![\d,])", r"\bno charge\b", r"\bcovered in full\b"]
        whole = f"{v:,.0f}".replace(",", ",?")
        cents = r"(?:\.\d{2})?" if v.is_integer() else ""
        num = whole if v.is_integer() else f"{v:,.2f}".replace(",", ",?")
        return [r"\$\s?" + num + cents + r"(?![\d,])"]
    if t == "percent":
        return [r"(?<![\d.])" + re.escape(f"{float(v):g}") + r"(?:\.0+)?\s?%"]
    if t == "int":
        return [r"(?<![\d$.,])" + str(int(v)) + r"(?![\d,%])"]
    if t == "enum":
        return [r"\b" + re.escape(str(v)) + r"\b"]
    return []


def _keywords(field: dict) -> list[str]:
    label = field.get("label", "").split(":")[0].lower()
    words = re.findall(r"[a-z][a-z/-]{2,}", label)
    keep = [w for w in words if w not in _STOP]
    return keep or words


def find(field: dict, value, text: str) -> tuple[str | None, bool]:
    """(snippet showing the value, found). found is True for values that cannot be looked up (yes/no, codes)."""
    pats = _patterns(field, value)
    if not pats:
        return None, True
    hits = []
    for p in pats:
        hits += [m for m in re.finditer(p, text, re.I)]
    if not hits:
        return None, False
    kws = _keywords(field)

    def score(m):
        window = text[max(0, m.start() - 160): m.start()].lower()
        return sum(window.count(k) for k in kws), -m.start()
    m = max(hits, key=score)
    a, b = max(0, m.start() - 70), min(len(text), m.end() + 50)
    snippet = " ".join(text[a:b].split())
    return ("…" if a else "") + snippet + ("…" if b < len(text) else ""), True


def check(system: dict, config: dict, text: str) -> dict[str, dict]:
    """key -> {"snippet": str | None, "found": bool} for every field with a value."""
    out = {}
    for f in system["fields"]:
        v = config.get(f["key"])
        if v is None:
            continue
        nv, _ = schema.normalize(f, v)
        snip, ok = find(f, nv, text)
        out[f["key"]] = {"snippet": snip, "found": ok}
    return out
