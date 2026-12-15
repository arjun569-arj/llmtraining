"""Made-up benefit plans for demos and tests.

Each sample is one fictional plan written as a document (three different layouts and many phrasings, some with
an employer rider that overrides the schedule), plus the configuration a person would enter for each sample
system. No real plan, group or member data is used; carrier and group names are invented.
"""
from __future__ import annotations

import random

from .schema import SERVICES, SVC_CODES

GROUPS = ["Lakeview Tool & Die", "Harbor Point Logistics", "Cedar Ridge School District", "Northgate Credit Union",
          "Riverbend Foods", "Summit Valley Clinic Staff", "Blue Heron Hospitality", "Ironwood Fabrication",
          "Maple Street Retail Group", "Prairie Wind Energy", "Oak Hollow County", "Coastal Freight Partners",
          "Silver Creek Dental Group", "Granite Peak Engineering", "Willow Lane Senior Living", "Redstone Printing"]
CARRIER = "Example Health Plan"
METALS = ["Bronze", "Silver", "Gold", "Platinum"]
PRODUCT_CODES = {"HMO": "H1", "PPO": "P1", "EPO": "E1", "HDHP": "D1"}


def _money(v) -> str:
    return f"${v:,.0f}"


def make_plan(rng: random.Random) -> dict:
    product = rng.choices(["PPO", "HMO", "EPO", "HDHP"], weights=[4, 3, 1, 2])[0]
    metal = rng.choice(METALS)
    if product == "HDHP":
        ded = rng.choice([1650, 2000, 2500, 3000, 3300])
    else:
        ded = rng.choice([0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000])
    oop = rng.choice([x for x in (3000, 4000, 5000, 6000, 6500, 7500, 8000, 9100) if x > ded + 500])
    has_out = product in ("PPO", "HDHP") and not (product == "HDHP" and rng.random() < 0.3)
    coins_in = rng.choice([0, 10, 20, 30]) if product != "HDHP" else rng.choice([10, 20, 30])
    p = {
        "group": rng.choice(GROUPS), "metal": metal, "product": product,
        "name": f"{metal} {product} {ded if ded else 'No Deductible'}".replace(" 0 ", " "),
        "ded_ind_in": ded, "ded_fam_in": ded * 2, "embedded": rng.random() < 0.7,
        "ded_ind_out": ded * 2 if has_out else None, "ded_fam_out": ded * 4 if has_out else None,
        "oop_ind_in": oop, "oop_fam_in": oop * 2,
        "oop_ind_out": oop * 2 if has_out else None, "oop_fam_out": oop * 4 if has_out else None,
        "coins_in": coins_in, "coins_out": rng.choice([40, 50]) if has_out else None,
        "services": {}, "rider": [],
    }
    if has_out and ded == 0:
        p["ded_ind_out"], p["ded_fam_out"] = 500, 1000
    hd = product == "HDHP"

    def svc(copay=None, ded=False, pa=False, limit=None):
        return {"copay": copay, "ded": ded, "pa": pa, "limit": limit}

    r = rng
    s = p["services"]
    s["pcp"] = svc(None if hd else r.choice([0, 10, 15, 20, 25, 30, 35, 40]), hd)
    s["specialist"] = svc(None if hd else r.choice([30, 40, 50, 60, 75, 80]), hd)
    s["urgent"] = svc(None if hd else r.choice([50, 60, 75, 100]), hd)
    s["er"] = svc(None if hd else r.choice([150, 200, 250, 300, 400, 500]), hd or r.random() < 0.4)
    s["inpatient"] = svc(None if hd or r.random() < 0.75 else r.choice([250, 500, 750]), ded > 0, True)
    s["outpatient_surgery"] = svc(None if hd or r.random() < 0.7 else r.choice([150, 250, 350]), ded > 0, True)
    s["imaging"] = svc(None if hd or r.random() < 0.5 else r.choice([150, 200, 250, 300]), hd or r.random() < 0.6,
                       r.random() < 0.85)
    s["lab"] = svc(None if hd else r.choice([0, 0, 10, 20]), hd)
    s["mental_health"] = svc(None if hd else s["pcp"]["copay"], hd)
    s["pt"] = svc(None if hd else r.choice([30, 40, 50, 60]), hd, r.random() < 0.3, r.choice([20, 25, 30, 40, 60]))
    s["chiro"] = svc(None if hd else r.choice([30, 40, 50]), hd, False, r.choice([12, 15, 20, 24, 30]))
    s["rx_generic"] = svc(None if hd and r.random() < 0.6 else r.choice([5, 10, 15, 20]), hd)
    s["rx_brand"] = svc(None if hd and r.random() < 0.6 else r.choice([30, 35, 40, 50, 60]), hd)

    # an employer rider that changes a few lines of the standard schedule (the document shows both)
    if not hd and rng.random() < 0.35:
        options = [("pcp", "copay", max(0, (s["pcp"]["copay"] or 20) - rng.choice([5, 10, 15]))),
                   ("pt", "limit", (s["pt"]["limit"] or 20) + rng.choice([10, 20])),
                   ("chiro", "limit", (s["chiro"]["limit"] or 12) + rng.choice([6, 12])),
                   ("imaging", "pa", False),
                   ("specialist", "copay", max(10, (s["specialist"]["copay"] or 50) - rng.choice([10, 20])))]
        for k, attr, new in rng.sample(options, rng.choice([1, 1, 2])):
            p["rider"].append({"service": k, "attr": attr, "old": s[k][attr], "new": new})
    return p


def effective(p: dict) -> dict:
    """The plan after the rider is applied: what the configuration must say."""
    import copy
    q = copy.deepcopy(p)
    for ch in p["rider"]:
        q["services"][ch["service"]][ch["attr"]] = ch["new"]
    return q


# --------------------------------------------------------------------------- configurations
def config_system_a(p: dict) -> dict:
    q = effective(p)
    c = {"PLAN_NAME": q["name"], "PRODUCT": q["product"],
         "DED_IND_IN": q["ded_ind_in"], "DED_FAM_IN": q["ded_fam_in"],
         "DED_IND_OUT": q["ded_ind_out"], "DED_FAM_OUT": q["ded_fam_out"], "DED_EMBEDDED": q["embedded"],
         "OOP_IND_IN": q["oop_ind_in"], "OOP_FAM_IN": q["oop_fam_in"],
         "OOP_IND_OUT": q["oop_ind_out"], "OOP_FAM_OUT": q["oop_fam_out"],
         "COINS_IN": q["coins_in"], "COINS_OUT": q["coins_out"]}
    for k, _, has_limit in SERVICES:
        s, K = q["services"][k], k.upper()
        c[f"{K}_COPAY"] = s["copay"]
        c[f"{K}_DED"] = s["ded"]
        c[f"{K}_PA"] = s["pa"]
        if has_limit:
            c[f"{K}_LIMIT"] = s["limit"]
    return c


def config_system_b(p: dict) -> dict:
    q = effective(p)
    acc = lambda tag, a, b: f"{tag}:{int(a)}/{int(b)}" if a is not None else "NONE"
    c = {"PLNID": q["name"], "PRDCD": PRODUCT_CODES[q["product"]],
         "ACC01": acc("DED", q["ded_ind_in"], q["ded_fam_in"]), "ACC02": acc("DED", q["ded_ind_out"], q["ded_fam_out"]),
         "ACC03": acc("OOP", q["oop_ind_in"], q["oop_fam_in"]), "ACC04": acc("OOP", q["oop_ind_out"], q["oop_fam_out"]),
         "EMBFL": "Y" if q["embedded"] else "N", "CINPN": q["coins_in"], "CONPN": q["coins_out"] or 0}
    for k, _, _ in SERVICES:
        s = q["services"][k]
        code = f"C{int(s['copay']):03d}" if s["copay"] is not None else f"I{q['coins_in']:02d}"
        code += f"-D{int(s['ded'])}-A{int(s['pa'])}"
        if s["limit"]:
            code += f"-L{int(s['limit']):02d}"
        c[f"SL{SVC_CODES[k]}"] = code
    return c


CONFIGS = {"sample-system-a": config_system_a, "sample-system-b": config_system_b}


# --------------------------------------------------------------------------- documents
LABELS = {"pcp": ["Primary care visit to treat an injury or illness", "Primary Care Physician office visit",
                  "Office visit, primary care provider"],
          "specialist": ["Specialist visit", "Specialist office visit", "Office visit, specialist"],
          "urgent": ["Urgent care", "Urgent care center visit", "Urgent care facility"],
          "er": ["Emergency room care", "Emergency room services", "Hospital emergency room visit"],
          "inpatient": ["Facility fee (e.g., hospital room)", "Inpatient hospital services",
                        "Inpatient admission (facility)"],
          "outpatient_surgery": ["Outpatient surgery facility fee", "Outpatient surgical services",
                                 "Ambulatory surgery center"],
          "imaging": ["Imaging (CT/PET scans, MRIs)", "Advanced imaging (MRI, CT, PET)", "High-tech imaging"],
          "lab": ["Diagnostic test (x-ray, blood work)", "Laboratory services", "Lab and blood work"],
          "mental_health": ["Outpatient mental health services", "Behavioral health office visit",
                            "Mental health and substance use outpatient visit"],
          "pt": ["Rehabilitation services (physical therapy)", "Outpatient physical therapy", "Physical therapy"],
          "chiro": ["Chiropractic care", "Spinal manipulation (chiropractic)", "Chiropractic services"],
          "rx_generic": ["Generic drugs (Tier 1)", "Tier 1 generic prescription drugs", "Generic drugs"],
          "rx_brand": ["Preferred brand drugs (Tier 2)", "Tier 2 preferred brand drugs", "Preferred brand drugs"]}
EVENTS = {"pcp": "If you visit a health care provider's office or clinic", "specialist": "",
          "urgent": "If you need immediate medical attention", "er": "", "inpatient": "If you have a hospital stay",
          "outpatient_surgery": "If you have outpatient surgery", "imaging": "If you have a test", "lab": "",
          "mental_health": "If you need mental health or substance abuse services",
          "pt": "If you need help recovering or have other special health needs", "chiro": "",
          "rx_generic": "If you need drugs to treat your illness or condition", "rx_brand": ""}


def _cost(p: dict, s: dict, rng: random.Random, rx=False) -> str:
    if s["copay"] is not None:
        unit = ("prescription", "fill") if rx else ("visit", "visit")
        if s["copay"] == 0:
            base = rng.choice(["$0 copay", "$0 copay", "Covered in full with no copay"])
        else:
            base = rng.choice([f"{_money(s['copay'])} copay", f"{_money(s['copay'])} copay per {unit[0]}",
                               f"{_money(s['copay'])} copay/{unit[1]}"])
    else:
        base = "No charge" if p["coins_in"] == 0 and not s["ded"] else f"{p['coins_in']}% coinsurance"
    if s["ded"]:
        base += rng.choice([" after deductible", ", deductible applies", " (after deductible)"])
    elif s["copay"] is not None or p["coins_in"]:
        base += rng.choice(["; deductible does not apply", " (deductible waived)", ", deductible does not apply", ""]) \
            if p["ded_ind_in"] else ""
    return base


def _notes(s: dict, rng: random.Random) -> str:
    bits = []
    if s["pa"]:
        bits.append(rng.choice(["Preauthorization is required.", "Prior authorization required.",
                                "Must be pre-certified; benefits may be reduced without prior authorization."]))
    if s["limit"]:
        bits.append(rng.choice([f"Coverage is limited to {s['limit']} visits per calendar year.",
                                f"Limited to {s['limit']} visits per year.", f"{s['limit']} visit annual maximum."]))
    return " ".join(bits) or rng.choice(["None", "—", "None"])


def _out(p: dict) -> str:
    return f"{p['coins_out']}% coinsurance" if p["coins_out"] else "Not covered"


def _ded_sentence(p: dict, rng: random.Random) -> str:
    if p["ded_ind_in"] == 0:
        s = "There is no deductible for network providers."
    else:
        s = (f"{_money(p['ded_ind_in'])} individual / {_money(p['ded_fam_in'])} family for network providers")
        s += (f"; {_money(p['ded_ind_out'])} individual / {_money(p['ded_fam_out'])} family for out-of-network "
              f"providers." if p["ded_ind_out"] else "; out-of-network care is not covered.")
    if p["ded_ind_out"] and p["ded_ind_in"] == 0:
        s += (f" Out-of-network: {_money(p['ded_ind_out'])} individual / {_money(p['ded_fam_out'])} family.")
    if p["ded_ind_in"]:
        s += " " + (rng.choice(["Each family member only needs to meet their own individual deductible before the "
                                "plan pays (embedded deductible).",
                                "The individual deductible is embedded within the family deductible."])
                    if p["embedded"] else
                    rng.choice(["The overall family deductible must be met before the plan begins to pay for any "
                                "family member (non-embedded).",
                                "This plan uses an aggregate (non-embedded) family deductible."]))
    return s


def _oop_sentence(p: dict) -> str:
    s = f"{_money(p['oop_ind_in'])} individual / {_money(p['oop_fam_in'])} family for network providers"
    s += (f"; {_money(p['oop_ind_out'])} individual / {_money(p['oop_fam_out'])} family for out-of-network providers."
          if p["oop_ind_out"] else ".")
    return s


def _header(p: dict, rng: random.Random, title: str) -> str:
    year = rng.choice([2025, 2026, 2027])
    return (f"{CARRIER}\n{title}\nGroup: {p['group']}\nPlan: {p['name']} ({p['product']})\n"
            f"Coverage period: 01/01/{year} - 12/31/{year}\n")


def _rider(p: dict, rng: random.Random) -> str:
    if not p["rider"]:
        return ""
    lines = [f"\nEMPLOYER RIDER - {p['group'].upper()}",
             "Notwithstanding anything to the contrary in the Schedule of Benefits above, the following "
             "provisions apply to members of this group:"]
    for ch in p["rider"]:
        name = LABELS[ch["service"]][1]
        if ch["attr"] == "copay":
            lines.append(f"- {name}: the copay is {_money(ch['new'])} per visit (replaces {_money(ch['old'])}).")
        elif ch["attr"] == "limit":
            lines.append(f"- {name}: the annual visit limit is increased to {ch['new']} visits.")
        elif ch["attr"] == "pa":
            lines.append(f"- {name}: prior authorization is waived for this group.")
    return "\n".join(lines) + "\n"


def doc_sbc(p: dict, rng: random.Random) -> str:
    out = [_header(p, rng, "Summary of Benefits and Coverage: What this Plan Covers & What You Pay for Covered Services"),
           "Important Questions | Answers | Why This Matters",
           f"What is the overall deductible? | {_ded_sentence(p, rng)} | Generally, you must pay all of the costs "
           "from providers up to the deductible amount before this plan begins to pay.",
           f"What is the out-of-pocket limit for this plan? | {_oop_sentence(p)} | The out-of-pocket limit is the "
           "most you could pay in a year for covered services.",
           f"What is your coinsurance after the deductible? | {p['coins_in']}% for network providers; "
           f"{(str(p['coins_out']) + '% for out-of-network providers') if p['coins_out'] else 'out-of-network care is not covered'}. | ",
           "",
           "Common Medical Event | Services You May Need | Network Provider (You will pay the least) | "
           "Out-of-Network Provider (You will pay the most) | Limitations, Exceptions, & Other Important Information"]
    for k, _, _ in SERVICES:
        s = p["services"][k]
        out.append(f"{EVENTS[k]} | {LABELS[k][0]} | {_cost(p, s, rng, k.startswith('rx'))} | {_out(p)} | {_notes(s, rng)}")
    out.append(_rider(p, rng))
    return "\n".join(out)


def doc_schedule(p: dict, rng: random.Random) -> str:
    out = [_header(p, rng, "SCHEDULE OF BENEFITS"), "PLAN PROVISIONS"]
    out.append(f"Product type ........ {p['product']}")
    if p["ded_ind_in"]:
        out.append(f"Calendar year deductible (in-network) ........ {_money(p['ded_ind_in'])} per person / "
                   f"{_money(p['ded_fam_in'])} per family ({'embedded' if p['embedded'] else 'non-embedded'})")
    else:
        out.append("Calendar year deductible (in-network) ........ None")
    if p["ded_ind_out"]:
        out.append(f"Calendar year deductible (out-of-network) ........ {_money(p['ded_ind_out'])} per person / "
                   f"{_money(p['ded_fam_out'])} per family")
    out.append(f"Out-of-pocket maximum (in-network) ........ {_money(p['oop_ind_in'])} / {_money(p['oop_fam_in'])}")
    if p["oop_ind_out"]:
        out.append(f"Out-of-pocket maximum (out-of-network) ........ {_money(p['oop_ind_out'])} / "
                   f"{_money(p['oop_fam_out'])}")
    out.append(f"Plan coinsurance ........ Member pays {p['coins_in']}% in-network"
               + (f", {p['coins_out']}% out-of-network" if p["coins_out"] else "; no out-of-network benefits"))
    out.append("\nCOVERED SERVICES (in-network member cost share)")
    order = [k for k, _, _ in SERVICES]
    for k in order:
        s = p["services"][k]
        note = _notes(s, rng)
        note = "" if note in ("None", "—") else f" [{note}]"
        out.append(f"{LABELS[k][1]} ........ {_cost(p, s, rng, k.startswith('rx'))}{note}")
    out.append("\nOut-of-network services: " + (f"member pays {p['coins_out']}% coinsurance after the out-of-network "
                                                 "deductible." if p["coins_out"] else "not covered except emergencies."))
    out.append(_rider(p, rng))
    return "\n".join(out)


def doc_narrative(p: dict, rng: random.Random) -> str:
    s = p["services"]
    paras = [_header(p, rng, "Benefit Summary")]
    paras.append(f"This {p['product']} plan for {p['group']} has the following cost sharing. "
                 f"Deductible: {_ded_sentence(p, rng)} Out-of-pocket maximum: {_oop_sentence(p)} After the deductible, "
                 f"members pay {p['coins_in']}% coinsurance for covered network services"
                 + (f" and {p['coins_out']}% out of network." if p["coins_out"] else
                    "; services from out-of-network providers are not covered except emergencies."))

    def line(k):
        sv = s[k]
        n = _notes(sv, rng)
        n = "" if n in ("None", "—") else " " + n
        return f"{LABELS[k][2]}: {_cost(p, sv, rng, k.startswith('rx'))}.{n}"
    groups = [("Doctor visits", ["pcp", "specialist", "mental_health", "urgent"]),
              ("Hospital and emergency care", ["er", "inpatient", "outpatient_surgery"]),
              ("Tests", ["lab", "imaging"]), ("Therapy", ["pt", "chiro"]), ("Pharmacy", ["rx_generic", "rx_brand"])]
    rng.shuffle(groups)
    for title, ks in groups:
        paras.append(f"{title}. " + " ".join(line(k) for k in ks))
    paras.append(_rider(p, rng))
    return "\n\n".join(x for x in paras if x)


STYLES = {"sbc": doc_sbc, "schedule": doc_schedule, "narrative": doc_narrative}


def generate(n: int, seed: int = 7) -> list[dict]:
    """[{id, name, style, text, configs: {system: config}}]"""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = make_plan(rng)
        style = rng.choice(list(STYLES))
        text = STYLES[style](p, rng).strip()
        out.append({"id": f"sample-{seed}-{i:04d}", "name": f"{p['group']} - {p['name']} ({style}).txt",
                    "style": style, "text": text, "has_rider": bool(p["rider"]),
                    "configs": {name: fn(p) for name, fn in CONFIGS.items()}})
    return out
