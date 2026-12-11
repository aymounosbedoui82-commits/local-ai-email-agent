"""Shared service layer used by BOTH the CLI (`python -m src.main`) and the
Streamlit dashboard (`streamlit run app.py`).

Exposes:
    check_llm() / check_postgres() / check_gmail()   -> health probes
    process_emails(limit, query)                      -> triage pipeline
    approve_draft(draft_id)                           -> human approval send
    update_draft(draft_id, ...)                       -> edit a Gmail draft

Keeping these here guarantees the web UI and the CLI run the exact same
LangGraph pipeline and the same human-in-the-loop approval path; the agent
logic itself is never duplicated.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any

from src.config import GMAIL_SCOPES, LLM_BASE_URL, POSTGRES_URI


# ------------------------------------------------------------------- health
def check_llm(timeout: float = 5.0) -> tuple[bool, str]:
    """Ping the local llama-server OpenAI-compatible endpoint."""
    try:
        with urllib.request.urlopen(f"{LLM_BASE_URL}/models", timeout=timeout) as resp:
            data = json.load(resp)
        model_id = data["data"][0]["id"]
        return True, model_id
    except Exception as exc:  # connection refused, timeout, bad JSON, ...
        return False, str(exc)


def check_postgres(timeout: float = 5.0) -> tuple[bool, str]:
    """Open a short-lived connection to PostgreSQL (no secrets in the message)."""
    try:
        import psycopg

        with psycopg.connect(POSTGRES_URI, connect_timeout=timeout) as conn:
            row = conn.execute("SELECT current_database(), version()").fetchone()
        return True, f"db={row[0]} ({row[1].split()[0]})"
    except Exception as exc:
        return False, str(exc)


def check_gmail() -> tuple[bool, str]:
    """Check the saved OAuth token without touching the network.

    Never returns token contents -- only a status string.
    """
    from src.config import GMAIL_TOKEN_FILE

    if not GMAIL_TOKEN_FILE.is_file():
        return False, "not authorized - run: python -m src.main auth"
    try:
        info = json.loads(GMAIL_TOKEN_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable token file ({exc})"
    if not (info.get("refresh_token") or info.get("access_token")):
        return False, "token file has no credentials - re-run auth"
    return True, "authorized (gmail.modify)"


# ---------------------------------------------------------------- pipeline
def invoke_graph(email: dict, thread_id: str) -> dict:
    """Run the triage -> response graph for a single email dict."""
    from src.agent.graph import build_graph
    from src.email.gmail import GmailClient
    from src.memory.checkpointer import postgres_checkpointer
    from src.memory.store import postgres_store

    client = GmailClient()
    with postgres_store(POSTGRES_URI) as store:
        with postgres_checkpointer(POSTGRES_URI) as checkpointer:
            graph = build_graph(
                client=client, store=store, checkpointer=checkpointer
            )
            return graph.invoke(
                {"email": email, "messages": []},
                config={"configurable": {"thread_id": thread_id}},
            )


def _extract_draft_args(messages: Any) -> dict | None:
    """Recover the create_draft arguments from the agent's tool calls."""
    for msg in reversed(list(messages or [])):
        tool_calls = (
            msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
        )
        for tc in tool_calls or []:
            if isinstance(tc, dict) and tc.get("name") == "create_draft":
                args = tc.get("args") or {}
                return {
                    "to": args.get("to", ""),
                    "subject": args.get("subject", ""),
                    "body": args.get("body", ""),
                    "thread_id": args.get("thread_id", ""),
                }
    return None


def _resolve_draft(result: dict, client: Any) -> dict | None:
    """Draft shown in the UI: prefer the live Gmail draft, fall back to the
    text the agent passed to create_draft (no API call)."""
    draft_id = result.get("draft_id")
    if not draft_id:
        return None
    try:
        draft = client.get_draft(draft_id)
        draft["id"] = draft_id
        return draft
    except Exception:
        draft = _extract_draft_args(result.get("messages")) or {}
        draft["id"] = draft_id
        return draft


def process_emails(
    limit: int = 3,
    query: str = "in:inbox",
    thread_id: str = "",
    on_progress: Any = None,
) -> list[dict]:
    """Fetch up to `limit` messages and run the graph on each.

    Returns one record per email with the classification, the reasoning and
    (for 'respond') the draft to review. Per-email failures are recorded in
    the record instead of aborting the whole batch.

    on_progress, if given, is called as on_progress(index, total, subject)
    before each email is triaged (used by the Streamlit UI).
    """
    from src.email.gmail import GmailClient

    client = GmailClient()
    if not client.is_authorized():
        raise RuntimeError("Gmail not authorized - run: python -m src.main auth")

    messages = client.fetch_messages(query=query, max_results=limit)
    results: list[dict] = []
    if not messages:
        return results

    from src.agent.graph import build_graph
    from src.memory.checkpointer import postgres_checkpointer
    from src.memory.store import postgres_store

    with postgres_store(POSTGRES_URI) as store:
        with postgres_checkpointer(POSTGRES_URI) as checkpointer:
            graph = build_graph(
                client=client, store=store, checkpointer=checkpointer
            )
            for idx, msg in enumerate(messages, start=1):
                if on_progress is not None:
                    try:
                        on_progress(idx, len(messages), msg.subject)
                    except Exception:
                        pass  # a UI callback must never break the pipeline
                email = {
                    "id": msg.id,
                    "from": msg.sender,
                    "to": msg.recipient,
                    "subject": msg.subject,
                    "date": msg.date,
                    "body": msg.body,
                    "snippet": msg.body[:200],
                    "thread_id": msg.thread_id,
                }
                record = {
                    "id": msg.id,
                    "sender": msg.sender,
                    "recipient": msg.recipient,
                    "subject": msg.subject,
                    "date": msg.date,
                    "body": msg.body,
                    "thread_id": msg.thread_id,
                    "attachments": list(msg.attachments or []),
                    "classification": None,
                    "reasoning": "",
                    "outcome": "",
                    "draft_id": None,
                    "draft": None,
                    "error": None,
                }
                try:
                    result = graph.invoke(
                        {"email": email, "messages": []},
                        config={
                            "configurable": {
                                "thread_id": thread_id or f"gmail:{msg.id}"
                            }
                        },
                    )
                except Exception as exc:
                    record["error"] = str(exc)
                    record["outcome"] = f"ERROR: {exc}"
                    results.append(record)
                    continue

                record["classification"] = result.get("classification")
                record["reasoning"] = result.get("reasoning") or ""
                record["outcome"] = result.get("outcome") or ""
                record["draft_id"] = result.get("draft_id")
                if record["draft_id"]:
                    record["draft"] = _resolve_draft(result, client)
                results.append(record)
    return results


# --------------------------------------------------------- human approval
def approve_draft(draft_id: str, source: str = "CLI") -> str:
    """THE send path: only ever reached after explicit human approval."""
    from src.email.gmail import GmailClient
    from src.email.tools import audit_event

    client = GmailClient()
    try:
        client.send_draft(draft_id)
    except Exception as exc:
        audit_event(
            "approve_send",
            {"draft_id": draft_id, "source": source},
            f"ERROR: {exc}",
        )
        raise
    audit_event(
        "approve_send",
        {"draft_id": draft_id, "source": source},
        f"draft sent after explicit human approval via {source}",
    )
    return draft_id


def update_draft(
    draft_id: str,
    to: str,
    subject: str,
    body: str,
    thread_id: str = "",
) -> None:
    """Replace a draft's content in Gmail (still nothing is sent)."""
    from src.email.gmail import GmailClient
    from src.email.tools import audit_event

    GmailClient().update_draft(
        draft_id, to=to, subject=subject, body=body, thread_id=thread_id
    )
    audit_event(
        "update_draft",
        {"draft_id": draft_id},
        "draft edited by human in web UI (not sent)",
    )


__all__ = [
    "GMAIL_SCOPES",
    "approve_draft",
    "check_gmail",
    "check_llm",
    "check_postgres",
    "invoke_graph",
    "process_emails",
    "update_draft",
]
