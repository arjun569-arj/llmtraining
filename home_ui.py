"""'Overview' tab: where each model is in its journey, a leaderboard of all models, branding and login."""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

import ui_render
from medtune import access, audit
from medtune.downloads import deliver
from medtune import workspace as ws


def build(HOME: Path, list_datasets, header_fn):
    def render(run):
        rows = ws.all_runs(HOME)
        row = next((r for r in rows if r["run"] == run), None) or (rows[0] if rows else None)
        return ui_render.journey_html(row, len(list_datasets())), ui_render.leaderboard_html(rows), \
            gr.update(choices=[r["run"] for r in rows], value=row["run"] if row else None)

    def save_brand(org, accent, logo, remove, request: gr.Request = None):
        user = access.require(HOME, request, "admin")
        ws.save_branding(HOME, org, accent, logo if isinstance(logo, str) or logo is None else logo.name, bool(remove))
        audit.log(HOME, user, "settings.branding", org)
        return header_fn(), "Saved. The header and new report cards now use your branding."

    def add(name, pw, role, request: gr.Request = None):
        user = access.require(HOME, request, "admin")
        try:
            ws.add_user(HOME, name, pw, role)
        except ValueError as e:
            raise gr.Error(str(e))
        audit.log(HOME, user, "user.add", name.strip(), role=role)
        return users_md(), "", ""

    def remove(name, request: gr.Request = None):
        user = access.require(HOME, request, "admin")
        if name:
            if name == user:
                raise gr.Error("You cannot remove your own account while signed in with it.")
            ws.remove_user(HOME, name)
            audit.log(HOME, user, "user.remove", name)
        return users_md()

    def users_md():
        u = ws.users_with_roles(HOME)
        if not u:
            return ("**Login is off.** Anyone who can open this page can use it. Add an admin user below, then restart "
                    "the app: from then on everyone must sign in and can only do what their role allows.")
        return (f"**Login is on** for {len(u)} user(s): " + ", ".join(f"{n} ({r})" for n, r in u) +
                ". New users can sign in straight away; if you added the first user just now, restart the app.\n\n"
                + "  \n".join(f"**{r.title()}**: {d}" for r, d in access.ROLES.items()))

    def show_audit(who, what, request: gr.Request = None):
        user = access.require(HOME, request, "admin")
        rows = audit.read(HOME, 500, who.strip(), what.strip())
        ok, n, msg = audit.verify(HOME)
        audit.log(HOME, user, "audit.view")
        df = pd.DataFrame([{"Time": r["ts"], "User": r["user"], "Action": r["action"], "Target": r["target"],
                            "Details": ", ".join(f"{k}={v}" for k, v in r["details"].items())} for r in rows])
        path = HOME / "audit" / "audit_export.csv"
        path.write_text(audit.to_csv(rows), encoding="utf-8")
        return (("✅ " if ok else "⚠️ ") + msg + f" Showing the latest {len(rows)}."), df, deliver(path)

    with gr.Row():
        pick = gr.Dropdown([], allow_custom_value=True, label="Model", scale=3)
        refresh = gr.Button("↻ Refresh", scale=0, min_width=110)
    journey = gr.HTML()
    gr.Markdown("**All models**: compare every run on the held-out benchmark, your own test questions and clinician "
                "review, then choose which one to take forward.")
    board = gr.HTML()
    with gr.Accordion("Branding and access", open=False):
        gr.Markdown("Show your organisation's name and logo in the app and on report cards.")
        b = ws.load_branding(HOME)
        with gr.Row():
            org = gr.Textbox(b["org"], label="Organisation name", placeholder="City Hospital, Department of Medicine")
            accent = gr.ColorPicker(b["accent"], label="Accent colour")
            logo = gr.File(label="Logo (PNG, JPG or SVG)", file_types=[".png", ".jpg", ".jpeg", ".svg", ".webp"])
            rm = gr.Checkbox(False, label="Remove current logo")
        save_b = gr.Button("Save branding")
        brand_msg = gr.Markdown()
        gr.Markdown("---")
        u_md = gr.Markdown(users_md())
        with gr.Row():
            u_name = gr.Textbox(label="New user name")
            u_pw = gr.Textbox(type="password", label="Password (8+ characters)")
            u_role = gr.Dropdown(list(access.ROLES), value="admin" if not ws.list_users(HOME) else "trainer",
                                 label="Role")
            u_add = gr.Button("Add user", scale=0, min_width=110)
        with gr.Row():
            u_del = gr.Dropdown(ws.list_users(HOME), label="Remove user", allow_custom_value=True)
            u_rm = gr.Button("Remove", scale=0, min_width=110)

    with gr.Accordion("Audit log", open=False):
        gr.Markdown("Every sign-in, upload, dataset, training run, evaluation, review and export is recorded with who "
                    "did it and when. Each entry is chained to the one before it, so a removed or edited entry is "
                    "detected. Admins only.")
        with gr.Row():
            a_user = gr.Textbox(label="User (optional)", scale=2)
            a_act = gr.Textbox(label="Action contains (optional)", placeholder="e.g. train, payer, export", scale=2)
            a_btn = gr.Button("Show and check", scale=0, min_width=150)
        a_msg = gr.Markdown()
        a_df = gr.Dataframe(wrap=True, max_height=420)
        a_file = gr.File(label="Download as CSV")
    a_btn.click(show_audit, [a_user, a_act], [a_msg, a_df, a_file])

    pick.change(render, pick, [journey, board, pick])
    refresh.click(render, pick, [journey, board, pick])
    u_add.click(add, [u_name, u_pw, u_role], [u_md, u_name, u_pw]).then(
        lambda: gr.update(choices=ws.list_users(HOME)), None, u_del)
    u_rm.click(remove, u_del, u_md).then(
        lambda: gr.update(choices=ws.list_users(HOME), value=None), None, u_del)
    return dict(render=render, pick=pick, journey=journey, board=board, save_btn=save_b,
                save=(save_brand, [org, accent, logo, rm], brand_msg))
