"""Short-term memory: langgraph PostgresSaver checkpointer.

Shares POSTGRES_URI with the long-term store (src.memory.store).
Tables are created via setup() before yielding.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from langgraph.checkpoint.postgres import PostgresSaver


@contextmanager
def postgres_checkpointer(uri: str) -> Iterator[PostgresSaver]:
    """Yield a ready-to-use PostgresSaver for either installed API shape:
    context-manager style (`with PostgresSaver.from_conn_string(...) as cp`)
    or plain factory style (`PostgresSaver.from_conn_string(...)`)."""
    obj = PostgresSaver.from_conn_string(uri)
    if hasattr(obj, "__enter__"):  # context-manager API
        with obj as saver:
            setup = getattr(saver, "setup", None)
            if callable(setup):
                setup()
            yield saver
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
