"""Target-system definitions and value checking.

A target system is any claims or benefits platform a plan has to be configured in. Each is described by a
JSON file listing its fields: key, label, category, type, and optional allowed values or a pattern. The two
bundled systems are illustrative stand-ins that show the same plan configured two very different ways:

  sample-system-a   table-driven: one typed field per benefit value
  sample-system-b   code strings: accumulators and service lines packed into short codes

They are NOT the field layouts of any real product. A client supplies its own definitions (for example for
its Facets, NASCO or Medicare Advantage setups) through the Systems screen or as JSON/CSV files.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from . import payer_home

TYPES = ("money", "percent", "int", "bool", "enum", "code", "text")
CATEGORY_ORDER = ["Plan", "Deductible", "Out-of-pocket maximum", "Coinsurance", "Copays", "Deductible applies",
                  "Prior authorization", "Limits", "Service lines", "Accumulators", "Other"]

# --------------------------------------------------------------------------- the canonical benefit model
# A system-neutral description of a plan. The sample generator fills it; each sample system maps it to its own
# layout. Real imported data does not need it: real pairs are (document, target-system configuration).
SERVICES = [  # key, label, has_limit
    ("pcp", "Primary care visit", False),
    ("specialist", "Specialist visit", False),
    ("urgent", "Urgent care", False),
    ("er", "Emergency room", False),
    ("inpatient", "Inpatient hospital stay", False),
    ("outpatient_surgery", "Outpatient surgery", False),
    ("imaging", "Advanced imaging (MRI, CT, PET)", False),
    ("lab", "Lab tests", False),
    ("mental_health", "Outpatient mental health", False),
    ("pt", "Physical therapy", True),
    ("chiro", "Chiropractic care", True),
    ("rx_generic", "Generic drugs", False),
    ("rx_brand", "Preferred brand drugs", False),
]


def _f(key, label, category, type_, **kw):
    return {"key": key, "label": label, "category": category, "type": type_, **kw}


def _system_a() -> dict:
    fields = [
        _f("PLAN_NAME", "Plan name", "Plan", "text", required=True),
        _f("PRODUCT", "Product type", "Plan", "enum", allowed=["HMO", "PPO", "EPO", "HDHP"], required=True),
        _f("DED_IND_IN", "Deductible, individual, in-network", "Deductible", "money", required=True),
        _f("DED_FAM_IN", "Deductible, family, in-network", "Deductible", "money", required=True),
        _f("DED_IND_OUT", "Deductible, individual, out-of-network", "Deductible", "money"),
        _f("DED_FAM_OUT", "Deductible, family, out-of-network", "Deductible", "money"),
        _f("DED_EMBEDDED", "Embedded deductible", "Deductible", "bool", required=True),
        _f("OOP_IND_IN", "Out-of-pocket max, individual, in-network", "Out-of-pocket maximum", "money", required=True),
        _f("OOP_FAM_IN", "Out-of-pocket max, family, in-network", "Out-of-pocket maximum", "money", required=True),
        _f("OOP_IND_OUT", "Out-of-pocket max, individual, out-of-network", "Out-of-pocket maximum", "money"),
        _f("OOP_FAM_OUT", "Out-of-pocket max, family, out-of-network", "Out-of-pocket maximum", "money"),
        _f("COINS_IN", "Coinsurance, in-network (member pays)", "Coinsurance", "percent", required=True),
        _f("COINS_OUT", "Coinsurance, out-of-network (member pays)", "Coinsurance", "percent"),
    ]
    for k, label, has_limit in SERVICES:
        K = k.upper()
        fields.append(_f(f"{K}_COPAY", f"{label}: copay", "Copays", "money",
                         help="Empty when coinsurance applies instead of a copay"))
        fields.append(_f(f"{K}_DED", f"{label}: deductible applies", "Deductible applies", "bool", required=True))
        fields.append(_f(f"{K}_PA", f"{label}: prior authorization required", "Prior authorization", "bool",
                         required=True))
        if has_limit:
            fields.append(_f(f"{K}_LIMIT", f"{label}: visits per year", "Limits", "int"))
    return {"name": "sample-system-a", "title": "Sample system A (table-driven)",
            "description": "Illustrative layout with one typed field per benefit value. Not a real product's layout.",
            "bundled": True, "fields": fields}


SVC_CODES = {"pcp": "PCP", "specialist": "SPC", "urgent": "URG", "er": "EMR", "inpatient": "INP",
             "outpatient_surgery": "OPS", "imaging": "IMG", "lab": "LAB", "mental_health": "MHO", "pt": "PTH",
             "chiro": "CHR", "rx_generic": "RXG", "rx_brand": "RXB"}
# service line code: copay or coinsurance, deductible flag, prior-auth flag, optional visit limit
#   C025-D0-A1      $25 copay, deductible does not apply, prior authorization required
#   I20-D1-A0-L20   20% coinsurance after deductible, no prior auth, 20 visits a year
SVC_PATTERN = r"^(C\d{3}|I\d{2})-D[01]-A[01](-L\d{2,3})?$"
ACC_PATTERN = r"^[A-Z]{3}:\d{1,6}/\d{1,6}$|^NONE$"


def _system_b() -> dict:
    fields = [
        _f("PLNID", "Plan description", "Plan", "text", required=True),
        _f("PRDCD", "Product code", "Plan", "enum", allowed=["H1", "P1", "E1", "D1"], required=True,
           help="H1 = HMO, P1 = PPO, E1 = EPO, D1 = high-deductible health plan"),
        _f("ACC01", "Deductible accumulator, in-network (DED:individual/family)", "Accumulators", "code",
           pattern=ACC_PATTERN, required=True),
        _f("ACC02", "Deductible accumulator, out-of-network", "Accumulators", "code", pattern=ACC_PATTERN, required=True),
        _f("ACC03", "Out-of-pocket accumulator, in-network (OOP:individual/family)", "Accumulators", "code",
           pattern=ACC_PATTERN, required=True),
        _f("ACC04", "Out-of-pocket accumulator, out-of-network", "Accumulators", "code", pattern=ACC_PATTERN,
           required=True),
        _f("EMBFL", "Embedded deductible flag", "Accumulators", "enum", allowed=["Y", "N"], required=True),
        _f("CINPN", "Coinsurance in-network, member share %", "Coinsurance", "int", required=True),
        _f("CONPN", "Coinsurance out-of-network, member share % (0 = not covered)", "Coinsurance", "int",
           required=True),
    ]
    for k, label, _ in SERVICES:
        fields.append(_f(f"SL{SVC_CODES[k]}", f"Service line: {label}", "Service lines", "code",
                         pattern=SVC_PATTERN, required=True,
                         help="C### copay or I## coinsurance, D deductible flag, A prior-auth flag, L visit limit"))
    return {"name": "sample-system-b", "title": "Sample system B (code strings)",
            "description": "Illustrative layout that packs accumulators and service lines into short codes. "
                           "Not a real product's layout.", "bundled": True, "fields": fields}


BUNDLED = {s["name"]: s for s in (_system_a(), _system_b())}


# --------------------------------------------------------------------------- storage
def systems_dir(home: Path) -> Path:
    d = payer_home(home) / "systems"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundled() -> dict:
    """The built-in systems: two illustrative samples and the real CMS Marketplace filing layout."""
    from .cms import system_definition
    cms = system_definition()
    return {**BUNDLED, cms["name"]: cms}


def list_systems(home: Path) -> list[dict]:
    out = bundled()
    for p in sorted(systems_dir(home).glob("*.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            out[s["name"]] = s
        except Exception:
            continue
    return list(out.values())


def get_system(home: Path, name: str) -> dict:
    for s in list_systems(home):
        if s["name"] == name:
            return s
    raise KeyError(f"Unknown target system '{name}'")


def check_definition(s: dict) -> list[str]:
    errs = []
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,60}", s.get("name", "")):
        errs.append("name must be 2–60 lowercase letters, digits or hyphens")
    keys = [f.get("key") for f in s.get("fields", [])]
    if not keys:
        errs.append("no fields")
    if len(set(keys)) != len(keys):
        errs.append("field keys must be unique")
    for f in s.get("fields", []):
        if f.get("type") not in TYPES:
            errs.append(f"{f.get('key')}: type must be one of {', '.join(TYPES)}")
        if f.get("type") == "enum" and not f.get("allowed"):
            errs.append(f"{f.get('key')}: an enum needs allowed values")
        if f.get("pattern"):
            try:
                re.compile(f["pattern"])
            except re.error as e:
                errs.append(f"{f.get('key')}: bad pattern ({e})")
    return errs


def save_system(home: Path, s: dict) -> dict:
    s = {**s, "bundled": False}
    errs = check_definition(s)
    if errs:
        raise ValueError("; ".join(errs))
    if s["name"] in bundled():
        raise ValueError(f"'{s['name']}' is a bundled sample. Give your system another name.")
    (systems_dir(home) / f"{s['name']}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


def delete_system(home: Path, name: str):
    (systems_dir(home) / f"{name}.json").unlink(missing_ok=True)


def parse_definition(path: str | Path, name: str = "", title: str = "") -> dict:
    """A system definition from a JSON file (full definition) or a CSV of fields:
    key,label,category,type,allowed,pattern,required,help   (allowed values separated by |)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".json":
        s = json.loads(text)
        if name:
            s["name"] = name
        if title:
            s["title"] = title
        return s
    fields = []
    for row in csv.DictReader(io.StringIO(text)):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if not row.get("key"):
            continue
        f = {"key": row["key"], "label": row.get("label") or row["key"], "category": row.get("category") or "Other",
             "type": (row.get("type") or "text").lower()}
        if row.get("allowed"):
            f["allowed"] = [a.strip() for a in row["allowed"].split("|") if a.strip()]
        if row.get("pattern"):
            f["pattern"] = row["pattern"]
        if row.get("required", "").lower() in ("1", "y", "yes", "true"):
            f["required"] = True
        if row.get("help"):
            f["help"] = row["help"]
        fields.append(f)
    slug = re.sub(r"[^a-z0-9-]+", "-", (name or p.stem).lower()).strip("-")
    return {"name": slug, "title": title or name or p.stem, "description": "", "fields": fields}


TEMPLATE_CSV = ("key,label,category,type,allowed,pattern,required,help\n"
                "PLAN_NAME,Plan name,Plan,text,,,yes,\n"
                "PRODUCT,Product type,Plan,enum,HMO|PPO|EPO,,yes,\n"
                "DED_IND_IN,Deductible individual in-network,Deductible,money,,,yes,\n"
                "PCP_COPAY,Primary care copay,Copays,money,,,,Empty when coinsurance applies\n"
                "PCP_PA,Primary care prior authorization,Prior authorization,bool,,,yes,\n"
                "SL_PCP,Primary care service line,Service lines,code,,^C\\d{3}-D[01]$,yes,Copay code\n")


# --------------------------------------------------------------------------- values
_NULLS = {"", "none", "null", "n/a", "na", "-", "not covered", "not applicable"}
_TRUE = {"true", "yes", "y", "1", "required", "applies"}
_FALSE = {"false", "no", "n", "0", "not required", "waived", "does not apply"}


def normalize(field: dict, value):
    """(value in canonical form, ok). None is a valid value when the field is not required."""
    t = field.get("type", "text")
    nulls = {"", "null"} if t in ("code", "enum") else _NULLS     # "NONE" can be a real code value
    if value is None or (isinstance(value, str) and value.strip().lower() in nulls):
        return None, not field.get("required")
    try:
        if t == "money":
            v = float(re.sub(r"[,$\s]|usd", "", str(value), flags=re.I))
            return (round(v, 2), v >= 0)
        if t == "percent":
            v = float(str(value).replace("%", "").strip())
            if 0 < v < 1 and "." in str(value) and "%" not in str(value):
                v *= 100
            return (round(v, 2), 0 <= v <= 100)
        if t == "int":
            v = float(str(value).replace(",", "").strip())
            return (int(round(v)), v >= 0 and abs(v - round(v)) < 1e-6)
        if t == "bool":
            if isinstance(value, bool):
                return value, True
            s = str(value).strip().lower()
            if s in _TRUE:
                return True, True
            if s in _FALSE:
                return False, True
            return None, False
        if t == "enum":
            allowed = field.get("allowed", [])
            s = str(value).strip()
            for a in allowed:
                if s.lower() == str(a).lower():
                    return a, True
            return s, False
        if t == "code":
            s = str(value).strip().upper()
            pat = field.get("pattern")
            return s, (not pat) or re.fullmatch(pat, s) is not None
        return re.sub(r"\s+", " ", str(value)).strip(), True
    except (ValueError, TypeError):
        return value, False


def same(field: dict, a, b) -> bool:
    """Do two values mean the same thing for this field?"""
    na, _ = normalize(field, a)
    nb, _ = normalize(field, b)
    if field.get("type") == "money" and (na in (None, 0.0)) and (nb in (None, 0.0)):
        return na == nb                     # "no copay" (None) and "$0 copay" are different benefits
    if field.get("type") == "text" and isinstance(na, str) and isinstance(nb, str):
        return na.casefold() == nb.casefold()
    return na == nb


def coerce_config(system: dict, raw: dict) -> tuple[dict, dict]:
    """Normalise every field. Returns (config with every key, {key: problem})."""
    out, problems = {}, {}
    for f in system["fields"]:
        k = f["key"]
        if k not in raw:
            out[k] = None
            problems[k] = "missing"
            continue
        v, ok = normalize(f, raw[k])
        out[k] = v if ok else None
        if not ok:
            problems[k] = f"invalid value {raw[k]!r}"
    return out, problems


def validate(system: dict, config: dict) -> list[str]:
    errs = []
    for f in system["fields"]:
        v = config.get(f["key"])
        if v is None:
            if f.get("required"):
                errs.append(f"{f['key']} is required")
            continue
        nv, ok = normalize(f, v)
        if not ok:
            errs.append(f"{f['key']}: {v!r} is not a valid {f['type']}")
    return errs


def display(field: dict, v) -> str:
    if v is None:
        return ""
    t = field.get("type")
    if t == "money":
        return f"${v:,.0f}" if float(v).is_integer() else f"${v:,.2f}"
    if t == "percent":
        return f"{v:g}%"
    if t == "bool":
        return "Yes" if v else "No"
    return str(v)


def field_lines(system: dict) -> str:
    """Compact field list for the model's instructions."""
    lines = []
    for f in system["fields"]:
        extra = f"one of {'/'.join(map(str, f['allowed']))}" if f.get("allowed") else f["type"]
        if f.get("help"):
            extra += f"; {f['help']}"
        lines.append(f"{f['key']} ({extra}): {f['label']}")
    return "\n".join(lines)


def categories(system: dict) -> list[str]:
    cats = {f.get("category", "Other") for f in system["fields"]}
    return sorted(cats, key=lambda c: (CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 99, c))
