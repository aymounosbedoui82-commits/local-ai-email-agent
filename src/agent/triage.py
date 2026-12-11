"""Triage node: allowlist pre-filter -> structured RouterSchema classification.

classification: ignore | notify | respond
Long-term preferences (PostgresStore) are injected into the system prompt.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.state import AgentState, email_block
from src.config import ALLOWED_SENDERS, make_llm
from src.memory.store import load_prefs


class RouterSchema(BaseModel):
    reasoning: str = Field(
        description="One or two sentences explaining this triage decision."
    )
    classification: Literal["ignore", "notify", "respond"] = Field(
        description=(
            "ignore = spam/no action needed; notify = keep the user informed but "
            "no reply is needed; respond = a reply draft should be created."
        )
    )


TRIAGE_SYSTEM = """You are the triage router for a personal email assistant.
Decide exactly one classification for the incoming email:
- ignore: spam, newsletters, automated no-reply noise, or anything requiring no attention.
- notify: genuinely worth the user knowing about, but no reply is expected (e.g. an FYI).
- respond: a human reply is expected from the user.

{prefs_block}"""

_ADDRESS_RE = re.compile(r"<([^>]+)>|([\w.+-]+@[\w-]+\.[\w.-]+)")


def sender_address(raw: str) -> str:
    """Extract the bare email address from a From header."""
    raw = (raw or "").strip()
    m = _ADDRESS_RE.search(raw)
    if m:
        return (m.group(1) or m.group(2)).strip().lower()
    return raw.lower()


def make_triage_node(
    store: Any = None,
    llm: Any = None,
    allowed_senders: list[str] | None = None,
):
    _llm = llm or make_llm()
    if allowed_senders is None:
        _allowed = list(ALLOWED_SENDERS)
    else:
        _allowed = [s.strip().lower() for s in allowed_senders if s.strip()]

    def triage_node(state: AgentState) -> dict:
        email = state.get("email") or {}
        addr = sender_address(email.get("from") or email.get("sender") or "")

        # 1) Sender allowlist pre-filter: forced ignore with NO LLM call.
        #    Empty allowlist = filter disabled (every sender reaches the LLM).
        if _allowed and addr not in _allowed:
            return {
                "classification": "ignore",
                "reasoning": f"sender '{addr}' is not in ALLOWED_SENDERS (allowlist pre-filter, no LLM call)",
                "outcome": f"ignored (sender not allowlisted): {email.get('subject') or ''}",
            }
        if not _allowed:
            # Documented behavior: empty list disables the filter.
            import sys

            print(
                "[triage] ALLOWED_SENDERS is empty -> allowlist filter DISABLED "
                "(all senders go to the LLM).",
                file=sys.stderr,
            )

        # 2) Structured classification with long-term preferences injected.
        prefs = load_prefs(store)
        prefs_block = (
            "Long-term user preferences (apply them):\n"
            + json.dumps(prefs, ensure_ascii=False, indent=2)
            if prefs
            else ""
        )
        system = TRIAGE_SYSTEM.format(prefs_block=prefs_block)
        router = _llm.with_structured_output(RouterSchema)
        result: RouterSchema = router.invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=email_block(email, max_body=4000)),
            ]
        )
        return {
            "classification": result.classification,
            "reasoning": result.reasoning,
            "outcome": f"{result.classification}: {email.get('subject') or ''}",
        }

    return triage_node
