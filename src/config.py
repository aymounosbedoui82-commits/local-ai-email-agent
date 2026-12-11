"""Central configuration for the email agent.

Every LLM endpoint reference goes through LLM_BASE_URL
(default http://127.0.0.1:8000/v1 -- local llama-server, port 8000).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- LLM (llama-server on port 8000) ------------------------------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5-7b-instruct")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))


def _normalize_postgres_uri(uri: str) -> str:
    """psycopg accepts postgresql:// but not SQLAlchemy-style +driver suffixes."""
    return uri.replace("postgresql+psycopg://", "postgresql://").replace(
        "postgresql+psycopg3://", "postgresql://"
    )


# ---- PostgreSQL (shared by PostgresSaver + PostgresStore) ----------------
POSTGRES_URI = _normalize_postgres_uri(
    os.getenv("POSTGRES_URI", "postgresql://postgres:postgres@127.0.0.1:5432/email_agent")
)

# ---- Triage allowlist (empty = filter disabled) --------------------------
ALLOWED_SENDERS = [
    s.strip().lower() for s in os.getenv("ALLOWED_SENDERS", "").split(",") if s.strip()
]

# ---- Audit log (one JSON line per tool call) ----------------------------
AUDIT_LOG_PATH = os.getenv("AUDIT_LOG_PATH", "./logs/audit.jsonl")


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


# GMAIL_CLIENT_SECRET_PATH / GMAIL_TOKEN_PATH are the documented names;
# *_FILE kept as a legacy alias.
GMAIL_CLIENT_SECRET_FILE = _resolve(
    os.getenv("GMAIL_CLIENT_SECRET_PATH")
    or os.getenv("GMAIL_CLIENT_SECRET_FILE")
    or "./credentials/client_secret.json"
)
GMAIL_TOKEN_FILE = _resolve(
    os.getenv("GMAIL_TOKEN_PATH") or os.getenv("GMAIL_TOKEN_FILE") or "./credentials/token.json"
)

# ONLY gmail.modify (read + drafts). NEVER gmail.send.
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]

ACTIVE_JSON_CANDIDATES = [
    PROJECT_ROOT / "llama-server.active.json",
    PROJECT_ROOT.parent / "llama-server.active.json",
]


def read_active_server() -> dict | None:
    """Read llama-server.active.json written by start-llama-server.ps1.

    Looks at ACTIVE_JSON env override first, then email-agent/, then the repo root
    (the launcher may also live one level up, next to llama-cpp\\ and models\\).
    """
    override = os.getenv("ACTIVE_JSON")
    paths = [Path(override)] if override else ACTIVE_JSON_CANDIDATES
    for p in paths:
        try:
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
    return None


def make_llm(
    request_timeout: float | None = None,
    max_retries: int | None = None,
) -> ChatOpenAI:
    """OpenAI-compatible client pointed at the local llama-server (port 8000).

    request_timeout: per-request HTTP timeout in seconds. When set, a hung
    llama-server (e.g. frozen mid-generation after a VRAM-OOM) raises after
    that many seconds instead of blocking the caller forever. None keeps the
    old no-timeout behavior.

    max_retries: SDK-level retries per request. The openai client defaults
    to 2, which TRIPLES a timeout (120s -> ~6min of spinner); callers that
    set request_timeout pass 0 so the first timeout surfaces immediately.
    None keeps the SDK default.
    """
    kwargs: dict = {}
    if request_timeout is not None:
        kwargs["request_timeout"] = request_timeout
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key="EMPTY",
        temperature=LLM_TEMPERATURE,
        # Anti-degeneration: a 7B can loop on repeated phrases for 100s+ of
        # generation. The penalties penalize token repetition; max_tokens is
        # a hard cap so a runaway generation stops well before the 120s
        # request timeout.
        frequency_penalty=0.5,
        presence_penalty=0.5,
        max_tokens=800,
        **kwargs,
    )
