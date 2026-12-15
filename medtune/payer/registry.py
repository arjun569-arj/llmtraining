"""One base model, one small adapter per target system: which run is active for each system."""
from __future__ import annotations

import json
from pathlib import Path

from . import payer_home


def system_of_run(run_dir: str | Path) -> tuple[str | None, Path | None]:
    """The target system a run was trained for, read from its dataset."""
    try:
        cfg = json.loads((Path(run_dir) / "config.json").read_text())
        data_dir = Path(cfg["data_dir"])
        st = json.loads((data_dir / "stats.json").read_text())
        return (st.get("system") if st.get("task") == "payer_config" else None), data_dir
    except Exception:
        return None, None


def _path(home: Path) -> Path:
    return payer_home(home) / "registry.json"


def active_map(home: Path) -> dict:
    try:
        return json.loads(_path(home).read_text())
    except Exception:
        return {}


def set_active(home: Path, system: str, run: str):
    m = active_map(home)
    m[system] = run
    _path(home).write_text(json.dumps(m, indent=2))


def list_adapters(home: Path, runs_dir: Path) -> list[dict]:
    act = active_map(home)
    rows = []
    for rd in sorted(Path(runs_dir).glob("*/config.json"), key=lambda p: -p.stat().st_mtime):
        rd = rd.parent
        sysname, data_dir = system_of_run(rd)
        if not sysname:
            continue
        try:
            st = json.loads((rd / "status.json").read_text())
        except Exception:
            st = {}
        ev = None
        if (rd / "payer_eval.json").exists():
            ev = json.loads((rd / "payer_eval.json").read_text())
        cfg = json.loads((rd / "config.json").read_text())
        rows.append({"run": rd.name, "system": sysname, "state": st.get("state", "?"),
                     "base_model": cfg.get("base_model"), "dataset": data_dir.name if data_dir else "",
                     "accuracy": ev["tuned"]["accuracy"] if ev else None,
                     "has_adapter": (rd / "adapter" / "adapter_config.json").exists(),
                     "active": act.get(sysname) == rd.name, "refined_from": cfg.get("init_adapter")})
    return rows


def active_run(home: Path, runs_dir: Path, system: str) -> str | None:
    """The chosen run for a system, else its most accurate finished run."""
    rows = [r for r in list_adapters(home, runs_dir) if r["system"] == system and r["has_adapter"]]
    for r in rows:
        if r["active"]:
            return r["run"]
    rows.sort(key=lambda r: -(r["accuracy"] or 0))
    return rows[0]["run"] if rows else None
