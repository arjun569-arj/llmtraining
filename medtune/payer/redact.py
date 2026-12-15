"""Find and mask personal data in plan documents before they are stored or used for training.

Benefit documents are mostly free of personal data, but riders, member-specific programs, letters and
exception approvals can name members. This is pattern-based: it catches the common formats and labelled
fields, and shows what it masked so a person can check. It is a safeguard, not a certified
de-identification method; use the client's approved de-identification process for regulated data.
"""
from __future__ import annotations

import re

# (kind, pattern, replacement). Labelled fields first, so "Member ID: ..." is caught as an ID, not a number.
PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("Name", re.compile(r"(?im)\b(member|subscriber|patient|dependent|insured|beneficiary|enrollee)([ \t]+name)?[ \t]*[:#-][ \t]*"
                        r"((?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?)[ \t]+)?[A-Z][a-z'’-]+(?:[ \t]+[A-Z]\.)?(?:[ \t]+[A-Z][a-z'’-]+){1,2}"),
     r"\1\2: [NAME]"),
    ("Member ID", re.compile(r"(?i)\b(member|subscriber|policy|medicare|medicaid|mbi|hicn|patient)\s*(id|number|no\.?|#)"
                             r"\s*[:#]?\s*[A-Z0-9][A-Z0-9-]{5,}"), r"\1 \2: [ID]"),
    ("Medical record number", re.compile(r"(?i)\b(MRN|medical record (?:number|no\.?))\s*[:#]?\s*[A-Z0-9-]{4,}"),
     r"\1: [MRN]"),
    ("Date of birth", re.compile(r"(?i)\b(DOB|date of birth|birth ?date)\s*[:#]?\s*"
                                 r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2},? \d{4})"),
     r"\1: [DOB]"),
    ("SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[SSN]"),
    ("Email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("Phone", re.compile(r"(?<![\d$])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),
    ("Street address", re.compile(r"(?i)\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|"
                                  r"Boulevard|Blvd|Court|Ct|Way)\b\.?"), "[ADDRESS]"),
]

# toll-free customer-service numbers are part of the plan document, not personal data
_KEEP_PHONE = re.compile(r"(?:\+?1[\s.-]?)?\(?8(00|33|44|55|66|77|88)\)?[\s.-]\d{3}[\s.-]\d{4}")


def redact(text: str) -> tuple[str, dict[str, int], list[dict]]:
    """(masked text, count per kind, examples [{kind, text}]) — examples are for the person checking, not stored."""
    counts: dict[str, int] = {}
    found: list[dict] = []
    for kind, pat, repl in PATTERNS:
        def sub(m, kind=kind, repl=repl):
            if kind == "Phone" and _KEEP_PHONE.fullmatch(m.group().strip()):
                return m.group()
            counts[kind] = counts.get(kind, 0) + 1
            if len(found) < 50:
                found.append({"kind": kind, "text": m.group()[:80]})
            return m.expand(repl)
        text = pat.sub(sub, text)
    return text, counts, found


def summary(counts: dict[str, int]) -> str:
    if not counts:
        return "No personal data found."
    return "Masked " + ", ".join(f"{n} {k.lower()}{'s' if n != 1 and not k.endswith('s') else ''}"
                                 for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) + "."
