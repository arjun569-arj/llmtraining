"""Branding, users (login) and a summary of every run, stored in the workspace folder."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
from pathlib import Path


# ----------------------------------------------------------------------------- branding
def load_branding(home: Path) -> dict:
    p = Path(home) / "branding.json"
    try:
        b = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        b = {}
    return {"org": b.get("org", ""), "accent": b.get("accent", "#0F7C78"), "logo": b.get("logo")}


def save_branding(home: Path, org: str, accent: str, logo_file: str | None, remove_logo: bool = False) -> dict:
    home = Path(home)
    b = load_branding(home)
    b["org"] = (org or "").strip()
    if accent and accent.startswith("#") and len(accent) in (4, 7):
        b["accent"] = accent
    if remove_logo:
        b["logo"] = None
    elif logo_file:
        src = Path(logo_file)
        dst = home / f"brand_logo{src.suffix.lower()}"
        shutil.copy(src, dst)
        b["logo"] = dst.name
    (home / "branding.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
    return b


def logo_data_uri(home: Path, b: dict) -> str | None:
    if not b.get("logo"):
        return None
    p = Path(home) / b["logo"]
    if not p.exists():
        return None
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
            ".webp": "image/webp"}.get(p.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


# ----------------------------------------------------------------------------- users
def _users_path(home: Path) -> Path:
    return Path(home) / "users.json"


def list_users(home: Path) -> list[str]:
    try:
        return sorted(json.loads(_users_path(home).read_text(encoding="utf-8")))
    except Exception:
        return []


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()


def add_user(home: Path, name: str, password: str, role: str = "admin"):
    from .access import ROLES
    name = name.strip()
    if not name or len(password) < 8:
        raise ValueError("Enter a user name and a password of at least 8 characters.")
    if role not in ROLES:
        raise ValueError(f"Role must be one of {', '.join(ROLES)}.")
    p = _users_path(home)
    users = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if not users and role != "admin":
        raise ValueError("The first user must be an admin, so someone can manage access.")
    salt = secrets.token_hex(16)
    users[name] = {"salt": salt, "hash": _hash(password, salt), "role": role}
    p.write_text(json.dumps(users, indent=2), encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except Exception:
        pass


def remove_user(home: Path, name: str):
    p = _users_path(home)
    if p.exists():
        users = json.loads(p.read_text(encoding="utf-8"))
        users.pop(name, None)
        p.write_text(json.dumps(users, indent=2), encoding="utf-8")


def get_role(home: Path, name: str) -> str | None:
    try:
        u = json.loads(_users_path(home).read_text(encoding="utf-8")).get(name)
    except Exception:
        return None
    return (u.get("role") or "admin") if u else None      # users from before roles existed are admins


def users_with_roles(home: Path) -> list[tuple[str, str]]:
    return [(n, get_role(home, n) or "admin") for n in list_users(home)]


def check_login(home: Path, name: str, password: str) -> bool:
    try:
        u = json.loads(_users_path(home).read_text(encoding="utf-8")).get(name)
    except Exception:
        return False
    return bool(u) and secrets.compare_digest(u["hash"], _hash(password, u["salt"]))


# ----------------------------------------------------------------------------- runs summary
def run_summary(home: Path, run_dir: Path) -> dict:
    """One row of the overview leaderboard."""
    from . import feedback as fb
    from .train import read_status

    def rd(p):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    cfg = rd(run_dir / "config.json") or {}
    st = read_status(run_dir)
    ev = rd(run_dir / "eval_results.json")
    meta = rd(run_dir / "report_meta.json")
    row = {"run": run_dir.name, "base": cfg.get("base_model", ""), "method": cfg.get("method", "sft"),
           "parent": cfg.get("parent_run"), "state": st.get("state", "?"), "updated": st.get("updated", 0),
           "dataset": Path(cfg.get("data_dir", "")).name, "acc_base": None, "acc_tuned": None, "own_acc": None,
           "reviews": 0, "pref": None, "unsafe": 0, "report": meta.get("approval") if meta and (run_dir / "report_card.html").exists() else None}
    if ev and "tuned" in ev:
        row["acc_tuned"] = ev["tuned"]["ALL"]["accuracy"]
        row["acc_base"] = ev.get("base", {}).get("ALL", {}).get("accuracy")
        own = [v for k, v in ev["tuned"].items() if k.startswith("file:")]
        if own:
            row["own_acc"] = sum(v["accuracy"] * v["n"] for v in own) / sum(v["n"] for v in own)
    sets = [d for d in (fb.load_set(home, s) for s in fb.list_sets(home)) if d.get("run") == run_dir.name]
    if sets:
        s = fb.merge_stats(sets)
        comps = sum(s["pref"].values())
        row.update(reviews=s["reviews"], pref=s["pref"]["tuned"] / comps if comps else None, unsafe=s["unsafe"]["tuned"])
    return row


def all_runs(home: Path) -> list[dict]:
    runs = Path(home) / "runs"
    if not runs.exists():
        return []
    rows = [run_summary(home, p) for p in runs.iterdir() if (p / "config.json").exists()]
    return sorted(rows, key=lambda r: -r["updated"])
