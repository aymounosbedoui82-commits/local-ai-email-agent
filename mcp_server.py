"""MCP server for the local AI email agent.

Exposes the agent's mailbox tools to any MCP client (Claude Desktop, MCP
Inspector, ...) over stdio:

    search_email            Gmail search (same tool the LangGraph agent uses)
    get_recent_emails       newest messages in the inbox
    create_draft            create a Gmail DRAFT -- nothing is ever sent
    get_triage_preferences  long-term preferences stored in PostgreSQL

Safety: there is deliberately NO send tool here, exactly like the agent.
Sending stays a human action: python -m src.main approve <draft_id>.
Every tool call is written to the audit log (logs/audit.jsonl).

Run for a quick check:  .venv\\Scripts\\python.exe mcp_server.py
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

# The MCP stdio transport uses STDOUT for protocol messages. Any print() from
# our own modules would corrupt it, so imports and tool calls send their
# prints to STDERR instead.
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)  # .env, credentials/ and logs/ are relative paths
sys.path.insert(0, str(PROJECT_ROOT))

with contextlib.redirect_stdout(sys.stderr):
    from mcp.server.mcpserver import MCPServer

    from src.config import POSTGRES_URI
    from src.email.gmail import GmailClient, sort_messages_newest_first
    from src.email.tools import _format_messages, audit_event, build_tools
    from src.memory.store import load_prefs, postgres_store

mcp = MCPServer(
    "email-agent",
    instructions=(
        "Tools for the user's Gmail mailbox. Drafts only: nothing is ever "
        "sent. Always search the mailbox for the real address before "
        "creating a draft; never invent an email address."
    ),
)

_client: GmailClient | None = None
_tools: dict | None = None


AUTH_HELP = (
    "Gmail authorization is missing or expired. In a terminal, run: "
    "python -m src.main auth  (then restart the MCP client)."
)


def _no_interactive_auth():
    """Under MCP, stdin carries the protocol, so the CLI's 'paste the code'
    prompt can never work here. Fail fast with a clear message instead."""
    raise RuntimeError(AUTH_HELP)


def _get_tools() -> dict:
    """Create the Gmail client and the agent tools once, on first use."""
    global _client, _tools
    if _tools is None:
        _client = GmailClient()
        _client.authorize_interactive = _no_interactive_auth
        if not _client.is_authorized():
            raise RuntimeError(AUTH_HELP)
        _tools = build_tools(_client)
    return _tools


def _safe(call):
    """Run a mailbox call and turn failures into a readable message for the
    AI client (MCP clients otherwise only see 'Error executing tool')."""
    try:
        return call()
    except Exception as exc:
        return f"ERROR: {exc}"


@mcp.tool()
def search_email(query: str, max_results: int = 5) -> str:
    """Search the user's Gmail mailbox with Gmail search syntax and return
    the matching emails, newest first. Examples: 'from:alice@company.com',
    'subject:invoice newer_than:7d', 'has:attachment filename:pdf'.
    Use 'in:anywhere from:<sender>' to count ALL emails from someone."""
    with contextlib.redirect_stdout(sys.stderr):
        return _safe(
            lambda: _get_tools()["search_email"].invoke(
                {"query": query, "max_results": max_results}
            )
        )


@mcp.tool()
def get_recent_emails(limit: int = 5) -> str:
    """Return the user's most recent emails (newest first) with sender,
    subject, date and body. limit: 1 to 25 (default 5)."""
    limit = max(1, min(int(limit), 25))
    def run() -> str:
        _get_tools()
        messages = sort_messages_newest_first(
            _client.fetch_messages(query="", max_results=limit)
        )
        result = _format_messages(messages, full_detail=True)
        audit_event("mcp.get_recent_emails", {"limit": limit}, result)
        return result

    with contextlib.redirect_stdout(sys.stderr):
        return _safe(run)


@mcp.tool()
def create_draft(to: str, subject: str, body: str, thread_id: str = "") -> str:
    """Create a Gmail DRAFT. NOTHING is sent: the user reviews and sends it
    himself. 'to' must be a real email address copied from search_email or
    get_recent_emails results, never a guessed one. Use 'Re: ...' as the
    subject for replies and pass the thread_id to keep the conversation."""
    with contextlib.redirect_stdout(sys.stderr):
        return _safe(
            lambda: _get_tools()["create_draft"].invoke(
                {"to": to, "subject": subject, "body": body, "thread_id": thread_id}
            )
        )


@mcp.tool()
def get_triage_preferences() -> dict:
    """Return the user's long-term email preferences learned by the agent
    (for example: reply style, senders to ignore), stored in PostgreSQL.
    Needs the database running: docker compose up -d."""
    with contextlib.redirect_stdout(sys.stderr):
        try:
            with postgres_store(POSTGRES_URI) as store:
                prefs = load_prefs(store)
        except Exception as exc:  # database down, wrong URI, ...
            return {"error": f"PostgreSQL is not reachable: {exc}"}
        audit_event("mcp.get_triage_preferences", {}, str(prefs))
        return {"preferences": prefs}


if __name__ == "__main__":
    mcp.run()
