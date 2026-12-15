"""Roles and permission checks for the web app.

With login off (no users yet) the app is in single-user local mode and everything is allowed. Once users exist,
each has a role. Users created before roles existed are treated as admins.
"""
from __future__ import annotations

from pathlib import Path

ROLES = {
    "admin": "Everything, including users and the audit log",
    "trainer": "Data, training, evaluation, chat, translation, review and export",
    "reviewer": "Review generated configurations and answers; translate documents",
    "viewer": "Look only: dashboards, results and report cards",
}
PERMS = {
    "admin": {"*"},
    "trainer": {"data", "train", "evaluate", "chat", "translate", "review", "export"},
    "reviewer": {"review", "translate", "chat"},
    "viewer": set(),
}
LABELS = {"data": "change datasets or documents", "train": "start or stop training", "evaluate": "run evaluations",
          "chat": "chat with models", "translate": "translate documents", "review": "submit reviews",
          "export": "export models or report cards", "admin": "manage users, settings and the audit log"}


def user_of(request) -> str:
    u = getattr(request, "username", None) if request is not None else None
    return u or "local"


def role_of(home: Path, user: str) -> str:
    from . import workspace as ws
    if not ws.list_users(home):
        return "admin"
    return ws.get_role(home, user) or "viewer"


def allowed(home: Path, user: str, perm: str) -> bool:
    p = PERMS.get(role_of(home, user), set())
    return "*" in p or perm in p


def require(home: Path, request, perm: str) -> str:
    """Raise a readable error in the UI if the signed-in user may not do this; return the user name."""
    user = user_of(request)
    if not allowed(home, user, perm):
        import gradio as gr
        raise gr.Error(f"Your role ({role_of(home, user)}) cannot {LABELS.get(perm, perm)}. Ask an admin.")
    return user
