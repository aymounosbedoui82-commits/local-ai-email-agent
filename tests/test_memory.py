"""Memory layer tests (require PostgreSQL: run `docker compose up -d` first)."""
from __future__ import annotations

import pytest

from src.config import POSTGRES_URI
from src.memory.checkpointer import postgres_checkpointer
from src.memory.store import (
    PREFS_KEY,
    PREFS_NS,
    load_prefs,
    postgres_store,
    save_prefs,
    update_memory,
)


class _FakeDeltaLLM:
    """Stands in for ChatOpenAI: returns a fixed preference delta."""

    def with_structured_output(self, schema):
        class _R:
            def invoke(self, msgs):
                return schema(preferences={"new_pref": "keep replies short"})

        return _R()


def test_checkpointer_setup_and_empty_get():
    with postgres_checkpointer(POSTGRES_URI) as checkpointer:
        cfg = {"configurable": {"thread_id": "pytest-checkpointer"}}
        # setup() ran inside the helper; an unknown thread has no checkpoint.
        assert checkpointer.get_tuple(cfg) is None


def test_store_roundtrip():
    with postgres_store(POSTGRES_URI) as store:
        original = load_prefs(store)  # preserve anything real exists
        try:
            save_prefs(store, {"pytest_pref": "roundtrip value"})
            assert load_prefs(store)["pytest_pref"] == "roundtrip value"
        finally:
            save_prefs(store, original)  # restore


def test_update_memory_is_additive():
    with postgres_store(POSTGRES_URI) as store:
        original = load_prefs(store)
        try:
            save_prefs(store, {"existing_pref": "old value"})
            merged = update_memory(store, _FakeDeltaLLM(), "please be concise")
            # additive: pre-existing key survives, new key added
            assert merged["existing_pref"] == "old value"
            assert merged["new_pref"] == "keep replies short"
            # stored JSON reflects the merge
            assert load_prefs(store) == merged
        finally:
            save_prefs(store, original)  # restore


def test_prefs_namespace_is_the_spec_one():
    # The agent must read exactly this namespace/key.
    assert PREFS_NS == ("email_assistant", "triage_preferences")
    assert PREFS_KEY == "user_prefs"
