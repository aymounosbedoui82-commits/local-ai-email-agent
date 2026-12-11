"""Shared agent state and email formatting helpers."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

Classification = Literal["ignore", "notify", "respond"]


class AgentState(TypedDict, total=False):
    email: dict[str, Any]  # {id, from, to, subject, date, body, snippet, thread_id}
    messages: list[Any]  # full LLM message history (ReAct trace)
    classification: Classification | None
    reasoning: str
    draft_id: str | None
    outcome: str  # human-readable final note


def email_block(email: dict, max_body: int = 6000) -> str:
    """Render an email dict as a plain-text block for the LLM."""
    body = (email.get("body") or email.get("snippet") or "").strip()
    return (
        f"From: {email.get('from') or email.get('sender') or ''}\n"
        f"To: {email.get('to') or ''}\n"
        f"Subject: {email.get('subject') or ''}\n"
        f"Date: {email.get('date') or ''}\n\n"
        f"{body[:max_body]}"
    )
