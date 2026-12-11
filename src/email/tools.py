"""Agent tools: search_email + create_draft ONLY (there is never a send tool).

Every tool invocation is appended to the audit log
(default ./logs/audit.jsonl) as {timestamp, tool, args, result_summary}.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from src.email.base import EmailClient, EmailMessage

# Recipient validation for create_draft (Rule 10 enforcement): Gmail rejects
# a bare display name with a 400 "Invalid To header", and the 7B model loves
# to pass 'Sarah Martin' or a half-invented 'Sarah Martin@example.com'.
_ADDR = r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+"
_EMAIL_ADDR_RE = re.compile(rf"^{_ADDR}(?:\s*[,;]\s*{_ADDR})*$")
_DISPLAY_ADDR_RE = re.compile(rf"<{_ADDR}>")


def _valid_recipient(to: str) -> bool:
    """True for 'a@b.c', 'a@b.c, d@e.f' and 'Name <a@b.c>'.
    False for bare display names and hallucinated forms that Gmail
    rejects with a 400 -- those get actionable guidance instead."""
    t = (to or "").strip()
    return bool(_EMAIL_ADDR_RE.match(t) or _DISPLAY_ADDR_RE.search(t))


def _draft_key(to: str, subject: str) -> tuple[str, str]:
    """Dedup key: the bare address (display name stripped) + subject."""
    t = (to or "").strip().lower()
    m = re.search(r"<([^>]+)>", t)
    if m:
        t = m.group(1).strip()
    return t, (subject or "").strip().lower()


# Draft dedup (10 min): the 7B sometimes fires 26 IDENTICAL create_draft
# calls in one degenerate batch, and turn-retries re-send the same intent --
# without this, one request would create 26 Gmail drafts. Keyed on
# (recipient, subject) PER CLIENT (a fresh client = a fresh store, so
# separate mailboxes/tests never see each other's drafts). Only ever
# suppresses TRUE duplicates.
_DRAFT_CACHES: Any = None  # set below (weakref.WeakKeyDictionary)
_DRAFT_CACHE_TTL = 600.0


def _draft_store(client: EmailClient) -> dict:
    global _DRAFT_CACHES
    if _DRAFT_CACHES is None:
        import weakref

        _DRAFT_CACHES = weakref.WeakKeyDictionary()
    store = _DRAFT_CACHES.get(client)
    if store is None:
        store = {}
        _DRAFT_CACHES[client] = store
    return store


def _cached_draft_id(client: EmailClient, to: str, subject: str) -> str | None:
    store = _draft_store(client)
    key = _draft_key(to, subject)
    now = time.monotonic()
    for stale in [k for k, (_, t) in store.items() if now - t > _DRAFT_CACHE_TTL]:
        del store[stale]
    hit = store.get(key)
    return hit[0] if hit else None


def _cache_draft_id(client: EmailClient, to: str, subject: str, draft_id: str) -> None:
    store = _draft_store(client)
    if len(store) > 64:
        store.clear()
    store[_draft_key(to, subject)] = (draft_id, time.monotonic())


def _resolve_recipient(client: EmailClient, to: str) -> tuple[str | None, list[str]]:
    """Find the real address for a bare display name by SEARCHING the
    mailbox -- never guesses; returns only what Gmail actually returns.

    Returns (resolved, candidates):
      resolved  -> "Name <addr>" taken from the NEWEST matching email when
                   all matches share one display name (same person using
                   several addresses -- e.g. sarah.martin@example.com is the
                   newest of 3 Sarah Martin addresses);
      candidates -> up to 3 "Name <addr>" strings when matches belong to
                   DIFFERENT people (caller must let the model/user choose);
      (None, []) -> no mailbox match at all.
    """
    name_part = (to or "").split("@")[0].strip().strip('"')
    tokens = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'-]{1,}", name_part)
    if len(tokens) < 2:
        return None, []  # single-word names are too ambiguous to auto-resolve
    matches: list[str] = []
    for q in (f'from:"{name_part}"', f"from:{tokens[-1]}"):
        try:
            msgs = client.fetch_messages(query=q, max_results=8)
        except Exception:
            continue
        for m in msgs:
            s = (m.sender or "").strip()
            if s and s not in matches:
                matches.append(s)
        if matches:
            # Log the lookup so the audit trail shows a real mailbox search
            # BEFORE the draft (create_draft called this internally).
            audit_event(
                "search_email",
                {"query": q, "max_results": 8, "via": "create_draft recipient resolution"},
                f"{len(matches)} sender(s): " + "; ".join(matches)[:400],
            )
            break
    if not matches:
        return None, []
    display_names = {s.split("<")[0].strip().lower() for s in matches}
    if len(display_names) == 1:
        return matches[0], []  # list is newest-first -> newest address wins
    return None, matches[:3]


def audit_event(tool_name: str, args: dict, result_summary: str) -> None:
    """Append one JSON line to the audit log. Path resolved at call time."""
    path = Path(os.getenv("AUDIT_LOG_PATH", "./logs/audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool_name,
        "args": args,
        "result_summary": str(result_summary)[:500],
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _format_messages(messages: list[EmailMessage], full_detail: bool = True) -> str:
    if not messages:
        return "No messages matched the query."
    blocks = []
    for i, m in enumerate(messages):
        if not full_detail and i > 0:
            # Slim path (search_email): older matches are one line only.
            # Full bodies + attachment IDs for EVERY match overflow the local
            # model's fixed 4096-token window (system prompt ~1500 tokens +
            # 5 full blocks > 4000), so the generation gets cut mid-tool-call
            # and the turn dies. The model reads the NEWEST match (match 1);
            # for another match it can narrow the query and re-search.
            blocks.append(
                f"{i + 1}. [id={m.id}] {(m.sender or '')[:45]} | "
                f"{(m.subject or '')[:60]} | {(m.date or '')[:16]}"
            )
            continue
        body = (m.body or "").strip().replace("\r\n", "\n")
        # Slim path caps match 1's body too (the model reads ATTACHMENTS
        # for content, not the snippet) -- full mode keeps the old 1500.
        body_cap = 400 if not full_detail else 1500
        block = (
            f"[id={m.id}] From: {m.sender}\n"
            f"Subject: {m.subject}\n"
            f"Date: {m.date}\n"
            f"Body: {body[:body_cap]}"
        )
        atts = getattr(m, "attachments", None) or []
        if atts:
            # One line per attachment with the FULL, untruncated id, in a
            # copy-pasteable format the 7B model cannot misread:
            #   Attachment: voyage-sudx.pdf [ID: <FULL_ID>]
            # (gives the model both ids it needs for read_email_attachment:
            # the message id from [id=...] above and this attachment id.)
            block += "\n" + "\n".join(
                f"Attachment: {a.get('filename')} [ID: {a.get('id')}]"
                for a in atts
            )
        blocks.append(block)
    if full_detail:
        out = f"{len(messages)} message(s):\n\n" + "\n\n---\n\n".join(blocks)
    else:
        # Slim search output: header says where the full details live.
        out = (
            f"{len(messages)} message(s) -- newest first. Match 1 has full "
            "details + attachment IDs; matches 2+ are one-liners -- narrow "
            "the query (subject:, older:, newer:) for another match's IDs.\n\n"
            + "\n\n".join(blocks)
        )
    # Hard cap (~1000 tokens): tool output must leave room in the local
    # model's fixed 4096-token window for system prompt + history + the
    # current turn (e.g. an attachment's text). Cut only on a line boundary
    # so an attachment_id is NEVER sliced in half.
    if len(out) > 4000:
        cut = out[:4000]
        if not cut.endswith("\n"):
            cut = cut.rsplit("\n", 1)[0]
        out = cut + "\n... [TRUNCATED]"
    return out


def _format_exhaustive(messages: list[EmailMessage], capped: bool = False) -> str:
    """Compact, NUMBERED listing for `in:anywhere` count queries.

    No bodies: every match must fit under the 4000-char cap so the 7B model
    SEES all of them and cannot miscount. (Full-format output of the 10
    Free-Work newsletters truncated after ~3 blocks and the model answered
    '3' instead of the true 10.) The TOTAL is stated in the first AND last
    line, so it survives even if a cut ever happens.
    """
    total = len(messages)
    if total == 0:
        return (
            "TOTAL: 0 emails -- exhaustive search of ALL folders "
            "(Inbox + Archive + Spam + Trash) found no match."
        )
    head = (
        f"TOTAL: {total} emails -- EXHAUSTIVE search across ALL folders "
        "(Inbox + Archive + Spam + Trash)."
    )
    if capped:
        head += " NOTE: hit the 25-result cap; there may be MORE."
    lines = [head, ""]
    for i, m in enumerate(messages, 1):
        atts = getattr(m, "attachments", None) or []
        line = (
            f"{i}. [id={m.id}] {(m.sender or '')[:45]} | "
            f"{(m.subject or '')[:50]} | {(m.date or '')[:16]}"
        )
        if atts:
            line += " | Attach: " + ", ".join(
                (a.get("filename") or "?")[:30] for a in atts
            )
        lines.append(line)
    lines += ["", f"TOTAL: {total} emails (exhaustive count)."]
    out = "\n".join(lines)
    # Safety cap (line-safe): the header TOTAL survives any cut.
    if len(out) > 4000:
        out = out[:4000].rsplit("\n", 1)[0] + "\n... [TRUNCATED]"
    return out


def build_tools(client: EmailClient) -> dict[str, BaseTool]:
    """Build the tool set for the response agent (search + draft only)."""

    @tool
    def search_email(query: str, max_results: int = 5) -> str:
        """Search the user's mailbox using Gmail search syntax and return the
        raw results (the query string is passed to Gmail exactly as given).
        Examples: 'from:alice@example.com newer_than:2d', 'from:Lamis',
        'from:"Lamis Zarouk"' (partial names work too), 'subject:invoice',
        'filename:"Invoice March.pdf"', 'has:attachment filename:pdf'.
        For counting ('how many', ALL emails from someone) use
        'in:anywhere from:<sender>' -- it searches Archive, Spam and Trash
        too, and the tool then fetches up to 25 results so the reported
        total is complete. The first line of the output is the match count.
        Use this (NOT just get_recent_emails) whenever the user looks for a
        specific email or attachment by filename, subject, sender or date.
        Output lists the NEWEST match first with full details and attachment
        IDs; older matches are one-line summaries -- narrow the query
        (subject:, older:, newer:) if you need a different match's ID."""
        # Exhaustive searches answer "how many / is this all" questions:
        # raise the limit to the Gmail API cap (25) so the count is the TRUE
        # total, not the default first-5. (fetch_messages clamps at 25.)
        exhaustive = "in:anywhere" in (query or "").lower()
        if exhaustive:
            max_results = 25
        args = {"query": query, "max_results": max_results}
        try:
            messages = client.fetch_messages(query=query, max_results=max_results)
            if not messages:
                # Rule 22: a quoted full display name can miss Gmail's
                # sender index. Retry with the first name token (partial
                # matching), e.g. from:"Lamis Zarouk" -> from:Lamis.
                name_match = re.match(
                    r'^\s*from\s*:\s*"([^"]+)"\s*$', query or "", re.I
                )
                if name_match:
                    tokens = (name_match.group(1) or "").split()
                    if tokens:
                        retry_query = f"from:{tokens[0]}"
                        retry = client.fetch_messages(
                            query=retry_query, max_results=max_results
                        )
                        if retry:
                            audit_event(
                                "search_email",
                                {
                                    "query": retry_query,
                                    "max_results": max_results,
                                    "via": "partial-name fallback",
                                },
                                f"{len(retry)} match(es) for {retry_query}",
                            )
                            messages = retry
            if exhaustive:
                # Compact numbered list: ALL matches visible, no truncation,
                # TOTAL stated first+last -> the model cannot miscount.
                result = _format_exhaustive(
                    messages, capped=len(messages) >= 25
                )
            else:
                # Slim format: match 1 full (with attachment IDs), the rest
                # one-liners -- keeps round-2 prompts far below 4096 tokens.
                result = _format_messages(messages, full_detail=False)
        except Exception as exc:  # audit failures too, then propagate
            audit_event("search_email", args, f"ERROR: {exc}")
            raise
        audit_event("search_email", args, result)
        return result

    @tool
    def create_draft(to: str, subject: str, body: str, thread_id: str = "") -> str:
        """Create a Gmail DRAFT reply. NOTHING is sent to the recipient: a human
        must later run 'python -m src.main approve <draft_id>' to actually send it.
        Args: to (recipient EMAIL ADDRESS like 'sarah.martin@example.com' or
        'Name <a@b.c>' -- NEVER a bare display name), subject (use 'Re: ...'
        for replies), body (full plain-text reply), thread_id (optional Gmail
        thread to attach to). Returns JSON with the created draft_id.
        If you do not know the exact address, call get_recent_emails or
        search_email FIRST and copy the sender's address from the results."""
        args = {"to": to, "subject": subject, "body": body, "thread_id": thread_id}
        # Rule 10 defense in depth: a guessed placeholder address must NEVER
        # become a real draft. Reject these domains before any Gmail call.
        # (handle_tool_errors feeds the ValueError back to the model so it
        # can search the mailbox for the real address and retry.)
        if any(
            d in (to or "").lower()
            for d in ("example.com", "domain.com", "test.com")
        ):
            audit_event(
                "create_draft", args, "ERROR: placeholder recipient domain"
            )
            raise ValueError(
                "Invalid recipient. You must search for the real email address "
                "first. Call get_recent_emails or search_email NOW, then retry "
                "create_draft with the exact address you find (never ask the "
                "user for it)."
            )
        # Rule 10 enforcement: reject display names / invented addresses
        # BEFORE hitting Gmail (a bare 'Sarah Martin' -> 400 Invalid To
        # header, which the 7B then narrates as raw tool syntax). Instead of
        # a dead-end error, LOOK UP the real address in the mailbox (the
        # exact thing Rule 10 demands) and create the draft with it; return
        # a normal success JSON so the turn continues instead of looping.
        # Strings (never raises): the response agent's _extract_draft_id
        # json-loads or returns None safely.
        if not _valid_recipient(to):
            resolved, candidates = _resolve_recipient(client, to)
            if resolved:
                existing = _cached_draft_id(client, resolved, subject)
                if existing:
                    result = json.dumps(
                        {
                            "status": "duplicate",
                            "draft_id": existing,
                            "to": resolved,
                            "subject": subject,
                            "note": "a draft to this recipient with this subject "
                            "already exists; nothing new created, nothing sent",
                        },
                        ensure_ascii=False,
                    )
                    audit_event("create_draft", {**args, "resolved_to": resolved}, result)
                    return result
                draft = client.create_draft(
                    to=resolved, subject=subject, body=body, thread_id=thread_id
                )
                _cache_draft_id(client, resolved, subject, draft.id)
                result = json.dumps(
                    {
                        "status": "draft_created",
                        "draft_id": draft.id,
                        "to": resolved,
                        "subject": subject,
                        "note": f"'{to}' was not an email address; resolved to "
                        "this exact address from your mailbox (sender of the "
                        "most recent matching email). Awaiting human approval; "
                        "nothing was sent",
                    },
                    ensure_ascii=False,
                )
                audit_event("create_draft", {**args, "resolved_to": resolved}, result)
                return result
            if candidates:
                guidance = (
                    f"ERROR: '{to}' is not an email address. Several different "
                    "people in your mailbox match that name: "
                    + ", ".join(candidates)
                    + ". Call create_draft again with the exact address."
                )
            else:
                guidance = (
                    f"ERROR: '{to}' is not an email address and no matching "
                    "sender was found in your mailbox. Use get_recent_emails "
                    "or search_email first to find the exact address, then "
                    "call create_draft again -- never guess one (Rule 10)."
                )
            audit_event("create_draft", args, guidance)
            return guidance
        # Same recipient+subject drafted in the last 10 min (degenerate batch
        # or turn retry): return the EXISTING draft instead of duplicating.
        existing = _cached_draft_id(client, to, subject)
        if existing:
            result = json.dumps(
                {
                    "status": "duplicate",
                    "draft_id": existing,
                    "to": to,
                    "subject": subject,
                    "note": "a recent draft to this recipient with this subject "
                    "already exists; nothing new created, nothing sent",
                },
                ensure_ascii=False,
            )
            audit_event("create_draft", args, result)
            return result
        try:
            draft = client.create_draft(
                to=to, subject=subject, body=body, thread_id=thread_id
            )
            _cache_draft_id(client, to, subject, draft.id)
            result = json.dumps(
                {
                    "status": "draft_created",
                    "draft_id": draft.id,
                    "to": to,
                    "subject": subject,
                    "note": "awaiting human approval; nothing was sent",
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            audit_event("create_draft", args, f"ERROR: {exc}")
            raise
        audit_event("create_draft", args, result)
        return result

    return {"search_email": search_email, "create_draft": create_draft}


def build_attachment_tools(client: EmailClient) -> dict[str, BaseTool]:
    """Attachment reader for the CHAT agent ONLY.

    Deliberately a separate builder: `build_tools()` must keep returning
    exactly {search_email, create_draft} (the triage/response agents' tool
    set is asserted by tests/test_agent_flow.py). Failures never propagate --
    they come back as a 'Could not read attachment: ...' string so the LLM
    cannot hallucinate file contents.
    """

    @tool
    def read_email_attachment(
        message_id: str, attachment_id: str, filename: str
    ) -> str:
        """Read a PDF, Excel (xlsx) or Word (docx) attachment from an email
        and return its text (truncated to ~1500 tokens). You MUST use this
        tool to summarize or read ANY attachment the user asks about --
        NEVER tell the user to "open it yourself" (Rule 11). Excel/Word
        content is extracted automatically (all sheets included).
        Args: message_id and attachment_id (shown by get_recent_emails /
        search_email output) and filename (e.g. 'report.pdf')."""
        args = {
            "message_id": message_id,
            "attachment_id": attachment_id,
            "filename": filename,
        }
        # Gmail attachment ids are long base64url strings (A-Za-z0-9_-).
        # A 7B model that invents or truncates one (e.g. "0BwW...") would
        # only get a confusing Gmail 400 "Invalid attachment token" back --
        # catch it here with actionable guidance instead.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", attachment_id or ""):
            result = (
                "Could not read attachment: the attachment_id looks invented "
                "or truncated (ids are long base64url strings, never contain "
                "'...'). Copy the FULL [ID: ...] shown by get_recent_emails / "
                "search_email, or call get_recent_emails first."
            )
            audit_event("read_email_attachment", args, result)
            return result
        getter = getattr(client, "get_attachment_content", None)
        if getter is None:
            result = "Could not read attachment: this mail client cannot read attachments."
        else:
            try:
                result = str(
                    getter(
                        message_id=message_id,
                        attachment_id=attachment_id,
                        filename=filename,
                    )
                )
            except Exception as exc:
                # Graceful degradation: report, never invent content.
                result = f"Could not read attachment: {exc}"
        audit_event("read_email_attachment", args, result)
        return result

    return {"read_email_attachment": read_email_attachment}
