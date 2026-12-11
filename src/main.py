"""Command-line entry point for the email agent.

Usage:
    python -m src.main --check
    python -m src.main run --from a@b.com --subject "..." --body "..."
    python -m src.main inbox [--query "newer_than:1d"] [--limit 5]
    python -m src.main approve <draft_id>        # the ONLY path that sends mail
    python -m src.main feedback "prefer concise replies"
    python -m src.main auth                      # run Gmail OAuth proactively
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone

from src.config import (
    ALLOWED_SENDERS,
    AUDIT_LOG_PATH,
    GMAIL_SCOPES,
    LLM_BASE_URL,
    LLM_MODEL,
    POSTGRES_URI,
    PROJECT_ROOT,
    make_llm,
    read_active_server,
)


def _mask_uri(uri: str) -> str:
    return re.sub(r"(://[^:/@]+):[^@]+@", r"\1:***@", uri)


# --------------------------------------------------------------------- check
def run_dry_run() -> int:
    """GAP 4: run the full triage -> response graph on 3 synthetic emails.

    Uses an offline draft client (the Gmail API is NEVER called) and the real
    local LLM, proving the pipeline end-to-end before touching real email."""
    from src.agent.graph import build_graph
    from src.email.base import Draft, EmailClient
    from src.memory.checkpointer import postgres_checkpointer
    from src.memory.store import postgres_store

    fixtures_path = PROJECT_ROOT / "tests" / "fixtures" / "sample_emails.json"
    if not fixtures_path.is_file():
        print(f"[FAIL] fixture file missing: {fixtures_path}")
        return 1
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))

    class DryRunClient(EmailClient):
        """Offline stand-in for Gmail: drafts are synthetic, sending is impossible."""

        def __init__(self):
            self.drafts: list[Draft] = []

        def fetch_messages(self, query="", max_results=5):
            return []

        def create_draft(self, to, subject, body, thread_id=""):
            draft = Draft(
                id=f"dry-run-{len(self.drafts) + 1}",
                thread_id=thread_id,
                to=to,
                subject=subject,
            )
            self.drafts.append(draft)
            return draft

        def send_draft(self, draft_id):
            raise RuntimeError("dry-run: sending is disabled by design")

        def is_authorized(self):
            return False

    # Dry-run allowlist: newsletter + boss reach the LLM; the unknown sender
    # must be force-ignored BEFORE any LLM call.
    allowed = ["digest@dailynews.example", "boss@corp.example"]
    client = DryRunClient()
    all_ok = True
    print(f"== dry-run: {len(fixtures)} synthetic emails (Gmail API NOT called) ==")
    with postgres_store(POSTGRES_URI) as store:
        with postgres_checkpointer(POSTGRES_URI) as checkpointer:
            graph = build_graph(
                client=client,
                store=store,
                checkpointer=checkpointer,
                allowed_senders=allowed,
            )
            for fx in fixtures:
                result = graph.invoke(
                    {"email": fx["email"], "messages": []},
                    config={"configurable": {"thread_id": f"dry-run:{fx['id']}"}},
                )
                got = result.get("classification")
                want = fx["expect"]
                ok = got == want
                all_ok = all_ok and ok
                mark = "PASS" if ok else "FAIL"
                print(
                    f"  [{mark}] {fx['id']:<15} expected={want:<8} got={str(got):<8} "
                    f"draft={result.get('draft_id') or '-'}"
                )
                if result.get("reasoning"):
                    print(f"         reasoning: {result['reasoning']}")
    print("DRY-RUN:", "ALL EXPECTATIONS MATCH" if all_ok else "MISMATCH DETECTED")
    return 0 if all_ok else 1


def run_check() -> int:
    """Self-check: PostgreSQL + llama-server /v1/models + config summary."""
    ok = True
    print("== email-agent self-check ==")
    print()

    # 1) PostgreSQL
    try:
        import psycopg

        with psycopg.connect(POSTGRES_URI, connect_timeout=5) as conn:
            row = conn.execute("SELECT current_database(), version()").fetchone()
        print(f"[OK]   PostgreSQL: db={row[0]} ({row[1].split()[0]})")
    except Exception as exc:
        ok = False
        print(f"[FAIL] PostgreSQL: {exc}")
        print("       -> start it with:  docker compose up -d   (then retry)")

    # 2) llama-server OpenAI-compatible endpoint
    model_id = None
    try:
        with urllib.request.urlopen(f"{LLM_BASE_URL}/models", timeout=5) as resp:
            data = json.load(resp)
        model_id = data["data"][0]["id"]
        print(f"[OK]   LLM endpoint: {LLM_BASE_URL} -> model id '{model_id}'")
    except Exception as exc:
        ok = False
        print(f"[FAIL] LLM endpoint {LLM_BASE_URL}: {exc}")
        print("       -> start it with:  .\\start-llama-server.ps1")

    # 3) config summary
    active = read_active_server()
    print()
    print("-- config --")
    print(f"  LLM_BASE_URL     : {LLM_BASE_URL}")
    print(f"  LLM_MODEL        : {LLM_MODEL}")
    print(f"  server model id  : {model_id or 'n/a'}")
    print(f"  POSTGRES_URI     : {_mask_uri(POSTGRES_URI)}")
    print(
        "  ALLOWED_SENDERS  : "
        + (
            ", ".join(ALLOWED_SENDERS)
            if ALLOWED_SENDERS
            else "(empty -> allowlist filter DISABLED, all senders reach the LLM)"
        )
    )
    print(f"  Gmail OAuth scope: {', '.join(GMAIL_SCOPES)}  (NO gmail.send)")
    print(f"  audit log        : {AUDIT_LOG_PATH}")
    if active:
        print(
            f"  llama-server     : -ngl {active.get('ngl')}  -c {active.get('c')}  "
            f"port {active.get('port')}  (since {active.get('timestamp')})"
        )
    else:
        print(
            "  llama-server     : llama-server.active.json not found "
            "(run .\\start-llama-server.ps1)"
        )
    print()
    print("RESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------- commands
def _print_result(result: dict) -> None:
    print(f"  classification : {result.get('classification')}")
    if result.get("reasoning"):
        print(f"  reasoning      : {result['reasoning']}")
    print(f"  outcome        : {result.get('outcome')}")
    if result.get("draft_id"):
        print(f"  draft_id       : {result['draft_id']}")
        print(
            f"  -> approve manually:  python -m src.main approve {result['draft_id']}"
        )


def cmd_run(args: argparse.Namespace) -> int:
    from src.service import invoke_graph

    email = {
        "id": "manual",
        "from": args.sender,
        "to": "",
        "subject": args.subject,
        "date": args.date,
        "body": args.body,
        "snippet": args.body[:200],
        "thread_id": args.thread_id,
    }
    thread_id = args.thread_id or f"manual:{args.sender}:{args.subject}"[:180]
    print("Running triage + response graph ...")
    result = invoke_graph(email, thread_id)
    _print_result(result)
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    from src.service import process_emails

    results = process_emails(
        limit=args.limit, query=args.query, thread_id=args.thread_id
    )
    if not results:
        print("No messages matched.")
        return 0
    for rec in results:
        print(f"\n> {rec['subject']}  (from {rec['sender']})")
        if rec.get("error"):
            print(f"  ERROR          : {rec['error']}")
            continue
        _print_result(rec)
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    """MANUAL human approval: the one and only code path that sends email."""
    from src.service import approve_draft

    print(f"Sending draft {args.draft_id} (human-approved) ...")
    try:
        approve_draft(args.draft_id, source="CLI")
    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"[OK] Draft {args.draft_id} sent.")
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    from src.memory.store import postgres_store, update_memory

    with postgres_store(POSTGRES_URI) as store:
        merged = update_memory(store, make_llm(), args.text)
    print("Updated preferences (additive merge):")
    print(json.dumps(merged, ensure_ascii=False, indent=2))
    return 0


def cmd_auth(args: argparse.Namespace) -> int:
    from src.email.gmail import GmailClient

    GmailClient().authorize_interactive()
    return 0


# -------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Local AI email agent (llama.cpp + Gmail drafts-only).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="self-check: PostgreSQL + http://127.0.0.1:8000/v1/models + config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run 3 synthetic emails through the graph (no Gmail API calls)",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="triage one email; may create a draft")
    p_run.add_argument("--from", dest="sender", required=True)
    p_run.add_argument("--subject", default="")
    p_run.add_argument("--body", default="")
    p_run.add_argument("--date", default="")
    p_run.add_argument("--thread-id", default="")
    p_run.set_defaults(func=cmd_run)

    p_inbox = sub.add_parser("inbox", help="fetch recent mail and triage each")
    p_inbox.add_argument("--query", default="in:inbox")
    p_inbox.add_argument("--limit", type=int, default=5)
    p_inbox.add_argument("--thread-id", default="")
    p_inbox.set_defaults(func=cmd_inbox)

    p_approve = sub.add_parser(
        "approve", help="send an existing draft (human approval required)"
    )
    p_approve.add_argument("draft_id")
    p_approve.set_defaults(func=cmd_approve)

    p_feedback = sub.add_parser(
        "feedback", help="distill feedback into long-term memory (additive)"
    )
    p_feedback.add_argument("text")
    p_feedback.set_defaults(func=cmd_feedback)

    p_auth = sub.add_parser("auth", help="run the Gmail OAuth flow")
    p_auth.set_defaults(func=cmd_auth)

    args = parser.parse_args(argv)

    if args.check:
        return run_check()
    if getattr(args, "dry_run", False):
        return run_dry_run()
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        msg = str(exc).lower()
        if "postgres" in msg or "connection" in msg or "pool" in msg:
            print("       -> is PostgreSQL up?  docker compose up -d", file=sys.stderr)
        elif "refused" in msg or "8000" in msg:
            print(
                "       -> is llama-server up?  .\\start-llama-server.ps1",
                file=sys.stderr,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
