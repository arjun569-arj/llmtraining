"""Real public plan data from CMS (HealthCare.gov Marketplace) as training pairs.

Every insurer selling on HealthCare.gov files its plans with CMS, which publishes them as free Exchange Public Use
Files (PUFs). Two of them give the configuration of each plan:
  Plan Attributes PUF          plan type, metal level, deductibles, out-of-pocket maximums, and the URL of the
                               plan's Summary of Benefits and Coverage (SBC) on the insurer's website
  Benefits and Cost Sharing    copay, coinsurance and deductible rules per benefit
The insurer's own SBC PDF is the document; what the insurer filed with CMS is the configuration. Each pair is
checked: the SBC must show the filed deductible and out-of-pocket maximum, otherwise it is skipped (insurers
sometimes link a generic or out-of-date SBC).

Source: https://www.cms.gov/marketplace/resources/data/public-use-files . These are individual and small-group
Marketplace plans; large-employer plans are not published.
"""
from __future__ import annotations

import csv
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import payer_home, schema, store

# MEDTUNE_CMS_PUF_URL can point at an internal mirror, e.g. https://files.example.org/cms/{year}/{kind}.zip
PUF_URL = os.environ.get("MEDTUNE_CMS_PUF_URL", "https://download.cms.gov/marketplace-puf/{year}/{kind}.zip")
KINDS = {"plans": "plan-attributes-puf", "benefits": "benefits-and-cost-sharing-puf"}
YEARS = list(range(2027, 2020, -1))
SYSTEM = "cms-marketplace"
UA = "MedTune-Studio/1.0 (benefit configuration research; public CMS data)"

# Benefits shown on every SBC, matched by the words CMS uses in BenefitName
BENEFITS = [  # key, label, words in the CMS BenefitName (lower case)
    ("PCP", "Primary care visit", "primary care visit"),
    ("SPEC", "Specialist visit", "specialist visit"),
    ("URG", "Urgent care", "urgent care"),
    ("ER", "Emergency room", "emergency room"),
    ("INP", "Inpatient hospital stay", "inpatient hospital services"),
    ("OPS", "Outpatient surgery facility", "outpatient facility fee"),
    ("XRAY", "X-rays and diagnostic imaging", "x-rays and diagnostic imaging"),
    ("IMG", "Advanced imaging (CT/PET, MRI)", "imaging (ct/pet"),
    ("LAB", "Lab tests", "laboratory outpatient"),
    ("MHO", "Outpatient mental health", "mental/behavioral health outpatient"),
    ("REHAB", "Outpatient rehabilitation", "outpatient rehabilitation"),
    ("RXG", "Generic drugs", "generic drugs"),
    ("RXB", "Preferred brand drugs", "preferred brand drugs"),
]
STATES = ("AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY "
          "OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY").split()


def system_definition() -> dict:
    f = schema._f
    fields = [
        f("PLAN_TYPE", "Plan type", "Plan", "enum", allowed=["HMO", "PPO", "EPO", "POS", "Indemnity"], required=True),
        f("METAL", "Metal level", "Plan", "enum",
          allowed=["Bronze", "Expanded Bronze", "Silver", "Gold", "Platinum", "Catastrophic"], required=True),
        f("DED_IND_IN", "Deductible, individual, in-network", "Deductible", "money", required=True),
        f("DED_FAM_IN", "Deductible, family, in-network", "Deductible", "money"),
        f("DED_IND_OUT", "Deductible, individual, out-of-network", "Deductible", "money",
          help="Empty when out-of-network care is not covered"),
        f("OOP_IND_IN", "Out-of-pocket maximum, individual, in-network", "Out-of-pocket maximum", "money", required=True),
        f("OOP_FAM_IN", "Out-of-pocket maximum, family, in-network", "Out-of-pocket maximum", "money"),
        f("OOP_IND_OUT", "Out-of-pocket maximum, individual, out-of-network", "Out-of-pocket maximum", "money",
          help="Empty when out-of-network care is not covered or has no limit"),
    ]
    for k, label, _ in BENEFITS:
        fields.append(f(f"{k}_COPAY", f"{label}: copay", "Copays", "money",
                        help="0 for no charge; empty when coinsurance applies instead"))
        fields.append(f(f"{k}_COINS", f"{label}: coinsurance", "Coinsurance", "percent",
                        help="0 for no charge; empty when a copay applies instead"))
        fields.append(f(f"{k}_DED", f"{label}: deductible applies", "Deductible applies", "bool", required=True))
    return {"name": SYSTEM, "title": "CMS Marketplace filing (real public plans)",
            "description": "The values insurers file with CMS for HealthCare.gov plans (Exchange Public Use Files), "
                           "read from each plan's Summary of Benefits and Coverage. Real public data.",
            "bundled": True, "fields": fields}


# --------------------------------------------------------------------------- parsing CMS values
def _money(s: str) -> float | None:
    s = (s or "").strip()
    if not s or s.lower().startswith("not applicable") or s.lower() in ("n/a", "na"):
        return None
    if s.lower().startswith("no charge"):
        return 0.0
    m = re.search(r"\$?\s*([\d,]+(?:\.\d+)?)", s)
    return float(m.group(1).replace(",", "")) if m else None


def _pct(s: str) -> float | None:
    s = (s or "").strip()
    if not s or s.lower().startswith("not applicable"):
        return None
    if s.lower().startswith("no charge"):
        return 0.0
    m = re.search(r"([\d.]+)\s*%", s)
    return round(float(m.group(1)), 2) if m else None


def cost(copay_s: str, coins_s: str) -> tuple[float | None, float | None, bool]:
    """('$25.00 Copay after deductible', 'Not Applicable') -> (25.0, None, True)"""
    c, k = _money(copay_s), _pct(coins_s)
    text = f"{copay_s} {coins_s}".lower()
    ded = "after deductible" in text or "with deductible" in text
    if c == 0.0 and k not in (None, 0.0):      # "No Charge" copay alongside a real coinsurance = coinsurance applies
        c = None
    if k == 0.0 and c not in (None, 0.0):
        k = None
    return c, k, ded


def _plan_money(row: dict, *cols: str) -> float | None:
    for c in cols:
        v = _money(row.get(c, ""))
        if v is not None:
            return v
    return None


def plan_config(p: dict, benefits: dict[str, dict]) -> dict:
    """Plan Attributes row + this plan's Benefits and Cost Sharing rows -> configuration for the CMS system."""
    pt = (p.get("PlanType") or "").strip()
    metal = (p.get("MetalLevel") or "").strip().title().replace("Expanded Bronze", "Expanded Bronze")
    c = {"PLAN_TYPE": pt, "METAL": metal,
         # integrated medical + drug deductible (TEHB) when the plan has one, otherwise the medical one (MEHB)
         "DED_IND_IN": _plan_money(p, "TEHBDedInnTier1Individual", "MEHBDedInnTier1Individual"),
         "DED_FAM_IN": _plan_money(p, "TEHBDedInnTier1FamilyPerGroup", "MEHBDedInnTier1FamilyPerGroup"),
         "DED_IND_OUT": _plan_money(p, "TEHBDedOutOfNetIndividual", "MEHBDedOutOfNetIndividual"),
         "OOP_IND_IN": _plan_money(p, "TEHBInnTier1IndividualMOOP", "MEHBInnTier1IndividualMOOP"),
         "OOP_FAM_IN": _plan_money(p, "TEHBInnTier1FamilyPerGroupMOOP", "MEHBInnTier1FamilyPerGroupMOOP"),
         "OOP_IND_OUT": _plan_money(p, "TEHBOutOfNetIndividualMOOP", "MEHBOutOfNetIndividualMOOP")}
    for k, _, _ in BENEFITS:
        r = benefits.get(k)
        if not r or (r.get("IsCovered") or "").strip().lower() == "not covered":
            c[f"{k}_COPAY"], c[f"{k}_COINS"], c[f"{k}_DED"] = None, None, False
            continue
        cp, co, d = cost(r.get("CopayInnTier1", ""), r.get("CoinsInnTier1", ""))
        c[f"{k}_COPAY"], c[f"{k}_COINS"], c[f"{k}_DED"] = cp, co, d
    return c


# --------------------------------------------------------------------------- files
def cache_dir(home: Path, year: int) -> Path:
    d = payer_home(home) / "cms" / str(year)
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_puf(home: Path, year: int, kind: str, progress=None) -> Path:
    """Download one PUF zip once and keep it (Plan Attributes is tens of MB, Benefits a few hundred MB)."""
    import requests
    dest = cache_dir(home, year) / f"{KINDS[kind]}.zip"
    if dest.exists() and zipfile.is_zipfile(dest):
        return dest
    url = PUF_URL.format(year=year, kind=KINDS[kind])
    part = dest.with_suffix(".part")
    try:
        with requests.get(url, stream=True, timeout=60, headers={"User-Agent": UA}) as r:
            if r.status_code == 404:
                raise RuntimeError(f"CMS has not published the {kind} file for plan year {year} ({url}).")
            r.raise_for_status()
            total = int(r.headers.get("content-length") or 0)
            got = 0
            with open(part, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    got += len(chunk)
                    if progress and total:
                        progress(got / total, f"Downloading {KINDS[kind]} {year}: {got / 1e6:.0f} of {total / 1e6:.0f} MB")
    except requests.RequestException as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {url}: {e}. Check the internet connection or proxy, or download the "
                           "file in a browser and upload it below.") from e
    if not zipfile.is_zipfile(part):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{url} did not return a zip file. A proxy may have blocked it; download it in a browser "
                           "and upload it below.")
    part.replace(dest)
    return dest


def use_uploaded(home: Path, year: int, kind: str, path: str) -> Path:
    if not zipfile.is_zipfile(path) and not str(path).lower().endswith(".csv"):
        raise ValueError(f"{Path(path).name} is not the CMS zip (or CSV) file.")
    dest = cache_dir(home, year) / (f"{KINDS[kind]}.zip" if zipfile.is_zipfile(path) else f"{KINDS[kind]}.csv")
    dest.write_bytes(Path(path).read_bytes())
    return dest


def _rows(path: Path):
    """Iterate the rows of the CSV inside a PUF zip (or a CSV)."""
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        name = next((n for n in z.namelist() if n.lower().endswith(".csv")), None)
        if not name:
            raise ValueError(f"{path.name} has no CSV inside.")
        fh = io.TextIOWrapper(z.open(name), encoding="utf-8-sig", errors="replace", newline="")
    else:
        fh = open(path, encoding="utf-8-sig", errors="replace", newline="")
    with fh:
        yield from csv.DictReader(fh)


def _find(home: Path, year: int, kind: str) -> Path | None:
    for ext in ("zip", "csv"):
        p = cache_dir(home, year) / f"{KINDS[kind]}.{ext}"
        if p.exists():
            return p
    return None


def select_plans(path: Path, states: list[str], metals: list[str], markets: list[str], n: int, seed: int = 0):
    """Medical plans with an SBC link, the standard variant of each (no cost-sharing reductions)."""
    import random
    out, seen_cols = [], None
    for r in _rows(path):
        if seen_cols is None:
            seen_cols = set(r)
            need = {"PlanId", "StateCode", "MetalLevel", "PlanType", "URLForSummaryofBenefitsCoverage"}
            if not need <= seen_cols:
                raise ValueError("This does not look like the Plan Attributes PUF: missing "
                                 + ", ".join(sorted(need - seen_cols)))
        if states and r["StateCode"] not in states:
            continue
        if (r.get("DentalOnlyPlan") or "No").strip().lower() == "yes":
            continue
        if not r["PlanId"].endswith(("-01", "-00")):          # -02..-06 are cost-sharing-reduction variants
            continue
        if metals and (r["MetalLevel"] or "").strip().title() not in metals:
            continue
        mk = (r.get("MarketCoverage") or "").lower()
        if markets and not any(m in mk for m in markets):
            continue
        if not (r.get("URLForSummaryofBenefitsCoverage") or "").strip().lower().startswith("http"):
            continue
        out.append(r)
    # one row per plan: prefer the on-exchange variant (-01)
    best = {}
    for r in out:
        base = r["PlanId"][:-3]
        if base not in best or r["PlanId"].endswith("-01"):
            best[base] = r
    rows = list(best.values())
    random.Random(seed).shuffle(rows)
    return rows[: n * 3]          # extra candidates: some SBC links fail or do not match


def load_benefits(path: Path, plan_ids: set[str]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in _rows(path):
        pid = r.get("PlanId", "")
        if pid not in plan_ids:
            continue
        name = (r.get("BenefitName") or "").lower()
        for k, _, words in BENEFITS:
            if words in name:
                out.setdefault(pid, {}).setdefault(k, r)
    return out


# --------------------------------------------------------------------------- SBC documents
def fetch_sbc(url: str, dest: Path, session) -> str | None:
    """Download an SBC PDF. Returns None on success, else the reason it was skipped."""
    if dest.exists() and dest.stat().st_size > 1000:
        return None
    try:
        r = session.get(url, timeout=40, headers={"User-Agent": UA}, stream=True, allow_redirects=True)
        if r.status_code != 200:
            return f"link returned HTTP {r.status_code}"
        data = b""
        for chunk in r.iter_content(1 << 16):
            data += chunk
            if len(data) > 25_000_000:
                return "file larger than 25 MB"
        if not data.startswith(b"%PDF"):
            return "link opens a web page, not a PDF"
        dest.write_bytes(data)
        return None
    except Exception as e:
        return f"download failed ({type(e).__name__})"


def sbc_text(pages: list[str]) -> str:
    """The part of an SBC that holds the cost sharing: up to 'Excluded Services', at most the first 5 pages."""
    keep = []
    for t in pages[:5]:
        cut = re.search(r"Excluded Services\s*(&|and)\s*Other Covered Services", t, re.I)
        if cut:
            keep.append(t[:cut.start()])
            break
        keep.append(t)
    from .docs import joined
    return joined([k for k in keep if k.strip()])


def _amount_shown(v: float | None, text: str) -> bool:
    if v is None or v == 0:
        return True
    # as a dollar amount: "$3,000" or "$3000", not the "3000" in a plan name like "Silver 3000"
    num = f"{v:,.0f}".replace(",", ",?")
    return re.search(r"\$\s?" + num + r"(?![\d,])", text) is not None


def build_pairs(home: Path, year: int, states: list[str], metals: list[str], markets: list[str], n: int,
                user: str = "", progress=None, plans_file: str | None = None, benefits_file: str | None = None) -> dict:
    """Download (or use uploaded) PUFs, pick plans, fetch their SBCs and add verified pairs. Returns a report."""
    import requests
    say = (lambda f, d: progress(f, d)) if progress else (lambda f, d: None)
    sysdef = schema.get_system(home, SYSTEM)
    if plans_file:
        use_uploaded(home, year, "plans", plans_file)
    if benefits_file:
        use_uploaded(home, year, "benefits", benefits_file)
    pa = _find(home, year, "plans") or download_puf(home, year, "plans", lambda f, d: say(0.02 + 0.08 * f, d))
    bc = _find(home, year, "benefits") or download_puf(home, year, "benefits", lambda f, d: say(0.1 + 0.2 * f, d))
    say(0.32, "Choosing plans")
    cands = select_plans(pa, states, metals, markets, n)
    if not cands:
        raise ValueError(f"No medical plans with an SBC link for {', '.join(states) or 'any state'} in plan year {year}. "
                         "States that run their own exchange (for example CA, NY, PA, NJ) are not in the HealthCare.gov "
                         "files.")
    say(0.38, f"Reading cost sharing for {len(cands)} candidate plans")
    ben = load_benefits(bc, {r["PlanId"] for r in cands})
    # an SBC link shared by several selected plans cannot be matched to one of them
    by_url: dict[str, int] = {}
    for r in cands:
        by_url[r["URLForSummaryofBenefitsCoverage"].strip()] = by_url.get(r["URLForSummaryofBenefitsCoverage"].strip(), 0) + 1
    sbc_dir = cache_dir(home, year) / "sbc"
    sbc_dir.mkdir(exist_ok=True)
    skipped: dict[str, int] = {}
    added = []
    sess = requests.Session()

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    todo = []
    for r in cands:
        url = r["URLForSummaryofBenefitsCoverage"].strip()
        if by_url[url] > 1:
            skip("one SBC link shared by several plans")
            continue
        if r["PlanId"] not in ben:
            skip("no cost-sharing rows in the Benefits file")
            continue
        todo.append(r)

    def work(r):
        dest = sbc_dir / f"{r['PlanId']}.pdf"
        return r, dest, fetch_sbc(r["URLForSummaryofBenefitsCoverage"].strip(), dest, sess)

    from .docs import read_pages
    done = 0
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(todo), 12):                   # in small batches, stopping once there are enough
            if len(added) >= n:
                break
            for r, dest, err in ex.map(work, todo[i:i + 12]):
                done += 1
                say(0.4 + 0.58 * min(1, len(added) / n), f"SBCs: {done} checked, {len(added)} of {n} added")
                if len(added) >= n:
                    break
                if err:
                    skip(err)
                    continue
                try:
                    pages = read_pages(dest)
                except Exception:
                    skip("PDF has no readable text")
                    continue
                cfg = plan_config(r, ben[r["PlanId"]])
                if not (_amount_shown(cfg["DED_IND_IN"], sbc_text(pages)) and
                        _amount_shown(cfg["OOP_IND_IN"], sbc_text(pages))):
                    skip("SBC does not show the filed deductible or out-of-pocket maximum")
                    continue
                issuer = (r.get("IssuerMarketPlaceMarketingName") or r.get("IssuerId") or "").strip()
                name = f"{issuer} - {(r.get('PlanMarketingName') or r['PlanId']).strip()} ({r['PlanId']}).pdf"
                doc = store.add_document(home, dest, user, do_redact=True)
                rec = store.add_pair(home, sysdef, r["PlanId"], name, sbc_text(doc["pages"]), cfg, f"cms:PY{year}",
                                     user, {"plan_id": r["PlanId"], "state": r["StateCode"], "issuer": issuer,
                                            "sbc_url": r["URLForSummaryofBenefitsCoverage"].strip(),
                                            "sha256": doc["sha256"]})
                if rec["problems"]:
                    skip("filed values do not fit the field rules")
                    continue
                added.append({"plan": name, "state": r["StateCode"], "metal": cfg["METAL"], "type": cfg["PLAN_TYPE"],
                              "issuer": issuer})
            time.sleep(0.5)                                  # be polite to insurers' websites
    say(1.0, "Done")
    return {"year": year, "candidates": len(cands), "added": added, "skipped": skipped,
            "issuers": len({a["issuer"] for a in added})}
