"""Manage sign-in users from the command line (for servers, before the web app is reachable).

    python -m medtune.users add alice --role admin      # asks for the password twice
    python -m medtune.users list
    python -m medtune.users passwd alice               # new password, same role
    python -m medtune.users remove bob

Uses MEDTUNE_HOME like the app. Every change is written to the audit log.
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from . import audit
from . import workspace as ws
from .access import ROLES


def _home() -> Path:
    return Path(os.environ.get("MEDTUNE_HOME") or Path(__file__).resolve().parent.parent / "workspace")


def _password(stdin: bool) -> str:
    if stdin:
        return sys.stdin.readline().rstrip("\n")
    p1 = getpass.getpass("Password (8+ characters): ")
    p2 = getpass.getpass("Same password again: ")
    if p1 != p2:
        sys.exit("The passwords do not match.")
    return p1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m medtune.users", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a user")
    a.add_argument("name")
    a.add_argument("--role", default="admin", choices=list(ROLES))
    a.add_argument("--password-stdin", action="store_true", help="read the password from standard input")
    p = sub.add_parser("passwd", help="set a new password")
    p.add_argument("name")
    p.add_argument("--password-stdin", action="store_true")
    r = sub.add_parser("remove", help="remove a user")
    r.add_argument("name")
    sub.add_parser("list", help="list users and roles")
    args = ap.parse_args(argv)
    home = _home()
    home.mkdir(parents=True, exist_ok=True)
    who = f"cli:{getpass.getuser()}"
    try:
        if args.cmd == "list":
            users = ws.users_with_roles(home)
            print("\n".join(f"{n}\t{r}" for n, r in users) if users else "No users: login is off.")
        elif args.cmd == "add":
            if args.name in ws.list_users(home):
                sys.exit(f"'{args.name}' already exists. Use passwd to change the password.")
            ws.add_user(home, args.name, _password(args.password_stdin), args.role)
            audit.log(home, who, "user.add", args.name, role=args.role, via="command line")
            print(f"Added {args.name} ({args.role}). Login is on from the next app start.")
        elif args.cmd == "passwd":
            role = ws.get_role(home, args.name)
            if not role:
                sys.exit(f"No user called '{args.name}'.")
            ws.add_user(home, args.name, _password(args.password_stdin), role)
            audit.log(home, who, "user.passwd", args.name, via="command line")
            print(f"Password changed for {args.name}.")
        elif args.cmd == "remove":
            ws.remove_user(home, args.name)
            audit.log(home, who, "user.remove", args.name, via="command line")
            print(f"Removed {args.name}.")
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
