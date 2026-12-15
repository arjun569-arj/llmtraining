"""Hand a file to the browser without exposing the data folder.

The web framework only serves files from the app folder or the system temp folder. On a server the data lives
elsewhere (e.g. /opt/medtune/data), and allowing that whole folder would also expose users.json and the audit log
to anyone signed in. So each download is copied into its own fresh temp folder and served from there.
"""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(tempfile.gettempdir()) / "medtune-downloads"


def deliver(path: str | Path) -> str:
    src = Path(path)
    ROOT.mkdir(parents=True, exist_ok=True)
    _tidy()
    d = Path(tempfile.mkdtemp(dir=ROOT))
    dest = d / src.name
    shutil.copy2(src, dest)
    return str(dest)


def _tidy(max_age_s: int = 6 * 3600):
    """Remove download copies older than six hours."""
    now = time.time()
    for d in ROOT.iterdir():
        try:
            if now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
