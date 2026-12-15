"""Append-only audit log: who did what, when, on which data or model.

Each line is a JSON record that carries the SHA-256 of the previous line ("hash chain"), so deleting or editing
a past entry is detectable with verify(). Records hold names, file fingerprints and settings, never document
text, passwords or tokens. The log lives in <workspace>/audit/audit.jsonl; ship it to the client's log system
(SIEM) for long-term retention.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()
GENESIS = "0" * 64


def _path(home: Path) -> Path:
    d = Path(home) / "audit"
    d.mkdir(parents=True, exist_ok=True)
    return d / "audit.jsonl"


def _digest(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _last_hash(p: Path) -> str:
    if not p.exists() or p.stat().st_size == 0:
        return GENESIS
    with open(p, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        tail = fh.read().decode("utf-8", "replace").strip().split("\n")[-1]
    try:
        return json.loads(tail)["hash"]
    except Exception:
        return GENESIS


def log(home: Path, user: str, action: str, target: str = "", **details) -> dict:
    """Record one action. Never pass document text or secrets in details."""
    p = _path(home)
    with _LOCK:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "user": user or "local", "action": action,
               "target": str(target), "details": details, "prev": _last_hash(p)}
        rec["hash"] = _digest(rec)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec


def read(home: Path, limit: int = 300, user: str = "", action: str = "") -> list[dict]:
    p = _path(home)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if (not user or r["user"] == user) and (not action or action in r["action"]):
            rows.append(r)
    return rows[::-1][:limit]


def verify(home: Path) -> tuple[bool, int, str]:
    """(intact, entries checked, message)"""
    p = _path(home)
    if not p.exists():
        return True, 0, "The audit log is empty."
    prev, n = GENESIS, 0
    for i, line in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            return False, n, f"Line {i} is not valid JSON."
        if r.get("prev") != prev:
            return False, n, f"Line {i} does not follow line {i - 1}: an entry was removed or reordered."
        if _digest(r) != r.get("hash"):
            return False, n, f"Line {i} was changed after it was written."
        prev, n = r["hash"], n + 1
    return True, n, f"All {n} entries are intact."


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time", "user", "action", "target", "details", "hash"])
    for r in rows:
        w.writerow([r["ts"], r["user"], r["action"], r["target"], json.dumps(r["details"], ensure_ascii=False), r["hash"]])
    return buf.getvalue()
