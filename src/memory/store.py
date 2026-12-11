"""Long-term memory: langgraph PostgresStore (user preferences).

Single record used by the agent:
    namespace ("email_assistant", "triage_preferences"), key "user_prefs"
    value: a JSON dict of DISTILLED preferences (e.g. "prefer concise replies").
Raw email bodies are never stored here.

update_memory() performs an ADDITIVE merge: existing keys are always preserved,
the LLM only proposes new/updated entries (delta).
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.postgres import PostgresStore
from pydantic import BaseModel, Field

PREFS_NS = ("email_assistant", "triage_preferences")
PREFS_KEY = "user_prefs"


@contextmanager
def postgres_store(uri: str) -> Iterator[PostgresStore]:
    """Yield a ready PostgresStore for either installed API shape
    (context-manager style or plain factory style), tables created via setup()."""
    obj = PostgresStore.from_conn_string(uri)
    if hasattr(obj, "__enter__"):  # context-manager API
        with obj as store:
            setup = getattr(store, "setup", None)
            if callable(setup):
                setup()
            yield store
    else:  # factory API
        setup = getattr(obj, "setup", None)
        if callable(setup):
            setup()
        try:
            yield obj
        finally:
            closer = getattr(obj, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass


def load_prefs(store: Any) -> dict:
    """Read the stored preference JSON ({} when missing / store unavailable)."""
    if store is None:
        return {}
    item = store.get(PREFS_NS, PREFS_KEY)
    value = item.value if item is not None else {}
    return value if isinstance(value, dict) else {}


def save_prefs(store: Any, prefs: dict) -> None:
    if store is None:
        return
    store.put(PREFS_NS, PREFS_KEY, prefs)


class MemoryDelta(BaseModel):
    """LLM response: only new/updated distilled preference entries."""

    preferences: dict[str, str] = Field(
        description="Short snake_case keys -> one-sentence distilled preference values."
    )


_UPDATE_SYSTEM = """You maintain a compact JSON of the user's distilled preferences for email triage and drafting.
Rules:
- Return ONLY new or updated preference entries as a JSON object under "preferences".
- NEVER remove or rename existing keys; never return the whole object back.
- Only distill durable preferences (tone, length, who matters, what to ignore).
- NEVER quote, summarize, or include raw email content or addresses.
- Values are single short sentences; keys are short snake_case.
- If the feedback adds nothing durable, return an empty object."""


def update_memory(store: Any, llm: Any, feedback: str) -> dict:
    """Additively merge new feedback into the stored preferences JSON.

    The LLM only proposes a delta; the merge itself is done in code so existing
    entries can never be lost or wholesale-overwritten.
    """
    existing = load_prefs(store)
    prompt = [
        SystemMessage(content=_UPDATE_SYSTEM),
        HumanMessage(
            content=(
                "Existing preferences JSON:\n"
                f"{json.dumps(existing, ensure_ascii=False, indent=2)}\n\n"
                f"New feedback from the user:\n{feedback}"
            )
        ),
    ]
    delta: MemoryDelta = llm.with_structured_output(MemoryDelta).invoke(prompt)
    new_entries = dict(delta.preferences or {})
    # Guardrail: keep values short (distilled preferences, not raw content).
    new_entries = {k: str(v)[:300] for k, v in new_entries.items()}
    merged = {**existing, **new_entries}  # additive: no existing key is removed
    save_prefs(store, merged)
    return merged
