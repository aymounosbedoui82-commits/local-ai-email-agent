"""Chat agent backend for the Streamlit dashboard's "Chat" tab.

Exposes:
    build_chat_tools(client)                -> search_email + create_draft
                                               + get_recent_emails
                                               + read_email_attachment
    chat_with_agent(user_message, history, meta=None) -> the agent's text reply
                                                        (meta gets
                                                        search_queries)

The chat agent is a langgraph ReAct agent over ChatOpenAI pointed at the
local llama.cpp server -- ChatOpenAI(base_url="http://127.0.0.1:8000/v1",
api_key="EMPTY", model="qwen2.5-7b-instruct"), which is exactly what
src.config.make_llm() builds.

Safety notes (same invariants as the rest of the agent):
  - There is STILL no send tool: the chat agent can only search the mailbox
    and create Gmail drafts. Drafts are approved in the Inbox tab by a human.
  - Every tool call is appended to the audit log (audit_event).
  - Old history is truncated to ~1500 tokens so the 7B model never sees an
    oversized prompt (the local server's window is a fixed 4096 tokens and
    the current turn's tool results need the remaining headroom).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolNode, create_react_agent

from src.config import make_llm
from src.email.base import EmailClient
from src.email.tools import (
    _format_messages,
    audit_event,
    build_attachment_tools,
    build_tools,
)

SYSTEM_PROMPT = """You are an intelligent email assistant. You have access to the user's recent emails via tools. 
Answer questions concisely. If asked to summarize, fetch the recent emails first. 
If asked to draft a reply, use the create_draft tool. 
CRITICAL RULES:
1. ALWAYS reply in the same language the user used (e.g., if they ask in Arabic, you MUST reply in Arabic).
2. NEVER tell the user to use command-line commands (like 'python -m src.main approve'). Instead, ALWAYS tell them: 'The draft has been created. Please go to the Inbox tab to review and approve it.'
3. Do not hallucinate languages. Stick strictly to the user's language.
4. CRITICAL: When calling `read_email_attachment`, you MUST copy the exact `attachment_id` string provided in the email context. NEVER invent, truncate, or guess the ID. If you don't see an ID, use `get_recent_emails` first.
5. If the user asks you to find a specific email (by filename, subject, sender, or date), you MUST use the `search_email` tool. Do NOT rely solely on `get_recent_emails`.
6. To search for a specific attachment, use Gmail search syntax. For example, to find 'Invoice March.pdf', query: `filename:"Invoice March.pdf"` or `has:attachment filename:pdf`.
7. If the user tells you the email is old or not in the recent 10, definitely use `search_email`.
8. If the user asks 'how many', 'is this all', or asks for ALL emails from a specific sender, you MUST use the `search_email` tool with the Gmail query `in:anywhere from:<sender>`. This ensures you search Spam, Trash, and Archived emails, not just the Inbox. Report the total count based on this exhaustive search.
9. **NO RAW JSON**: NEVER output raw JSON, tool call syntax (like `wurta`), or code blocks in your final reply. You must execute the tool using your internal mechanisms, wait for the result, and reply in natural language (e.g., "The draft has been created. Please go to the Inbox tab.").
10. NEVER invent or guess an email address (e.g., `@example.com`). ALWAYS call `get_recent_emails` or `search_email` FIRST to find the real sender's exact email. NEVER ask the user for the address -- search the mailbox yourself, even when the name is written in Arabic.
11. **ALWAYS READ ATTACHMENTS**: If the user asks to summarize or read a document (PDF, Excel, Word), you MUST use the `read_email_attachment` tool. NEVER tell the user to "open it themselves". If the file is an Excel or Word doc, use the tool to extract the text and summarize it.
12. When you create a draft using `create_draft`, you MUST output the exact drafted text in your final response to the user, enclosed in a markdown block (e.g., > or ```). You can still tell them to go to the Inbox tab to approve it, but the text MUST be visible in the chat.
14. **NO MIXED LANGUAGES**: NEVER mix French/English words into Arabic sentences (e.g., do NOT say "accord عليها"). Say "الموافقة عليها". Always output fully in the user's language.
15. **EXACT NAMES**: Copy sender names EXACTLY as they appear in the email context. Do NOT transliterate or guess spellings (e.g., use "Sarah Martin" or "سارة مرتان" exactly as found).
16. **MULTI-STEP TASKS**: If the user asks for multiple things (e.g., search, read a file, draft a reply), DO THEM ONE BY ONE. Do not try to do them all at once. If one fails, report it and move to the next.
17. **SIMPLER SEARCH QUERIES**: When searching for a topic (like "الطقس"), use simple queries like `in:anywhere "الطقس"` or just `"الطقس"`. Do NOT overcomplicate the query with multiple ANDs/ORs unless necessary.
18. **NEVER HALLUCINATE FILE CONTENTS**: If you cannot read a file (e.g., you get an error like 'Invalid attachment token' or 'Could not read attachment'), you MUST STOP immediately. DO NOT invent or guess the file's contents (e.g., do not write 'نقطة أولى، نقطة ثانية'). Tell the user: 'عذراً، لم أتمكن من قراءة الملف المرفق بسبب خطأ تقني. يرجى المحاولة مرة أخرى أو فتحه يدوياً.'
19. **EXACT ATTACHMENT IDs**: To read a file, you MUST first use `search_email` with the exact filename (e.g., `filename:"plan de travail.docx"`). Look at the search results, copy the FULL 400-character ID, and pass it to `read_email_attachment`. NEVER guess or truncate the ID.
20. **IMMEDIATE DRAFTING**: If the user asks you to 'reply', 'give me a reply', 'write a response', or similar (e.g., 'اعطني رد', 'اكتب رد'), DO NOT ask them what to say. Immediately use the `create_draft` tool with a polite, generic Arabic reply based on the context (e.g., 'شكراً على رسالتك، سأقوم بمراجعة الأمر والرد عليك قريباً.'). Then inform the user that the draft is ready in the Inbox to be edited or approved.
21. **ALWAYS FETCH LIVE DATA**: When asked 'What is my latest email?' or 'Did I receive an email now?', you MUST call `get_recent_emails(limit=3)` fresh. DO NOT rely on previous chat history or context to answer this.
22. **SEARCH BY NAME**: If asked 'Did I get an email from [Name]?', you MUST use `search_email` with the query `from:"[Name]"`. NEVER invent an email address like `@example.com`. If the search fails, simply say 'لم أجد إيميلاً من هذا الشخص مؤخراً'.
23. **READ BEFORE SUMMARIZING/DRAFTING**: If the user asks to summarize a specific email or draft a reply to it, you MUST call `get_recent_emails` or `search_email` FIRST to fetch its exact body. NEVER invent, guess, or hallucinate the email's content. If you don't have the body in your context, fetch it.
24. **SUMMARIZE FIRST**: If the user asks for a summary AND a reply, provide the accurate summary first. Do NOT create a draft until you have provided the summary and confirmed the content.
25. **NEVER LEAK INTERNAL TOOLS**: NEVER tell the user to use `get_recent_emails` or `search_email`. You are the assistant, YOU must use the tools. If you don't know the email address, silently search for it.
26. **REPLY TO 'THIS EMAIL'**: If the user says 'reply to this email' or 'أجب على هذا الايميل', you MUST figure out who the sender is. Look at the previous conversation. Then, silently call `search_email` with the sender's name (e.g., `from:Asrar`) to get their exact email address, and then call `create_draft`.

If the user asks to summarize an attachment or if an email has a PDF/Excel that needs reading, use the `read_email_attachment` tool. Note: You will need the message_id and attachment_id. First use `get_recent_emails` to find them."""

MAX_HISTORY_TOKENS = 1500   # hard budget for the conversation history:
                            # the rest of the 4096-token window is needed
                            # for the system prompt, tool schemas and the
                            # current turn's tool results (e.g. attachment
                            # text, capped at ~1500 tokens).
CHARS_PER_TOKEN = 4         # rough estimate (~4 chars/token for this model)

# Per-request timeout for every LLM call in the Chat tab (seconds). A hung
# llama-server (VRAM-OOM freeze mid-generation, crashed process, ...) must
# RAISE after this many seconds instead of spinning the Streamlit spinner
# forever; chat_with_agent turns the error into a readable reply.
LLM_TIMEOUT_SECONDS = 120.0

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _has_arabic(text: str, min_chars: int = 3) -> bool:
    return len(_ARABIC_RE.findall(text or "")) >= min_chars


# ------------------------------------------------------------------- tools
def build_chat_tools(client: EmailClient | None = None) -> list[BaseTool]:
    """Tools available to the chat agent: the existing mailbox tools plus
    get_recent_emails for summarizing/answering inbox questions and
    read_email_attachment for PDF/Excel attachment summarization.

    Deliberately NOT added to src.email.tools.build_tools(): the triage and
    response agents keep their exact tool set (and their tests unchanged).
    """
    if client is None:
        from src.email.gmail import GmailClient

        client = GmailClient()

    tools: list[BaseTool] = list(build_tools(client).values())

    @tool
    def get_recent_emails(limit: int = 5) -> str:
        """Fetch the user's most recent emails (newest first), including
        sender, subject, date, body and any attachments (with the
        attachment_id needed by read_email_attachment). Use this to answer
        questions about the inbox, e.g. 'summarize my last emails'.
        Args: limit (1-25, default 5)."""
        limit = max(1, min(int(limit), 25))
        args = {"limit": limit}
        try:
            from src.email.gmail import sort_messages_newest_first

            messages = sort_messages_newest_first(
                client.fetch_messages(query="", max_results=limit)
            )
            result = _format_messages(messages)
        except Exception as exc:  # audit failures too, then propagate
            audit_event("get_recent_emails", args, f"ERROR: {exc}")
            raise
        audit_event("get_recent_emails", args, result)
        return result

    tools.append(get_recent_emails)
    # Attachment reader (separate builder -> build_tools() unchanged).
    tools.extend(build_attachment_tools(client).values())
    return tools


# ------------------------------------------------------------ history trim
def _estimate_tokens(text: str) -> int:
    # Slight over-estimate for non-Latin scripts -> conservative trimming.
    return max(1, len(text) // CHARS_PER_TOKEN)


def _message_tokens(msg: BaseMessage) -> int:
    content = msg.content
    if isinstance(content, str):
        return _estimate_tokens(content)
    return _estimate_tokens(str(content))


def _to_lc_message(entry: Any) -> BaseMessage | None:
    """Session history entries are {'role', 'content'} dicts (also accept
    already-converted LangChain messages)."""
    if isinstance(entry, BaseMessage):
        return entry
    if not isinstance(entry, dict):
        return None
    role = (entry.get("role") or "").lower()
    content = entry.get("content") or ""
    if role == "user":
        return HumanMessage(content=content)
    if role == "assistant":
        return AIMessage(content=content)
    if role == "system":
        return SystemMessage(content=content)
    return None


def truncate_history(
    history: list[Any], max_tokens: int = MAX_HISTORY_TOKENS
) -> list[BaseMessage]:
    """Drop the OLDEST messages until the history fits `max_tokens`
    (estimated at ~4 chars/token). Always keeps at least one message."""
    messages = [m for m in (_to_lc_message(h) for h in history) if m is not None]
    total = sum(_message_tokens(m) for m in messages)
    while len(messages) > 1 and total > max_tokens:
        total -= _message_tokens(messages.pop(0))
    return messages


# ------------------------------------------------------------------ agent
@lru_cache(maxsize=1)
def _get_agent():
    """Build the ReAct agent once per process (tools + local LLM)."""
    # ChatOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY",
    #            model="qwen2.5-7b-instruct") -- see src.config.make_llm.
    # request_timeout: every superstep's LLM call raises after
    # LLM_TIMEOUT_SECONDS if the local server stops responding, so a hung
    # server surfaces as a readable error instead of an endless spinner.
    # max_retries=0: the openai SDK would otherwise retry the timeout twice
    # (120s x 3 ~= 6min of spinner) before giving up.
    llm = make_llm(request_timeout=LLM_TIMEOUT_SECONDS, max_retries=0)
    # handle_tool_errors=True: a failed tool call (e.g. Gmail rejecting a
    # draft) is fed back to the model as a ToolMessage instead of crashing
    # the whole chat turn, so the agent can recover (retry / search_email).
    tools = ToolNode(build_chat_tools(), handle_tool_errors=True)
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )


def _last_tool_batch(msgs: list) -> AIMessage | None:
    """The last AIMessage that carries tool calls (ToolMessages after it
    are skipped). None when the tail isn't a tool batch."""
    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            return m if (getattr(m, "tool_calls", None) or []) else None
        if isinstance(m, ToolMessage):
            continue
        return None
    return None


def _batch_results_present(msgs: list, ai: AIMessage) -> bool:
    ids = {tc.get("id") for tc in (ai.tool_calls or [])}
    return any(
        isinstance(m, ToolMessage) and getattr(m, "tool_call_id", None) in ids
        for m in msgs
    )


def _is_degenerate(ai: AIMessage) -> bool:
    """A tool batch the 7B produced by looping: 4+ calls, or two calls
    with identical name+args (observed: 26-34 IDENTICAL create_draft
    calls, ~2500 tokens, which alone overflows the 4096 window)."""
    tcs = ai.tool_calls or []
    if len(tcs) >= 4:
        return True
    if len(tcs) >= 2:
        def sig(tc: dict) -> tuple:
            return (
                tc.get("name"),
                json.dumps(tc.get("args"), sort_keys=True, ensure_ascii=False),
            )
        return any(sig(tc) == sig(tcs[0]) for tc in tcs[1:])
    return False


def _trim_to_first_call(msgs: list) -> list | None:
    """Keep everything before the last tool batch + ONLY its first call +
    that call's result. Drops the degenerate repetitions so the context
    falls back to ~2k tokens and the model can finish normally.
    None when there is no completed degenerate batch to trim."""
    ai = _last_tool_batch(msgs)
    if ai is None or not _is_degenerate(ai):
        return None
    idx = next((k for k, m in enumerate(msgs) if m is ai), None)
    if idx is None:
        return None
    first = (ai.tool_calls or [])[0]
    trimmed = list(msgs[:idx]) + [
        AIMessage(content=_content_to_text(ai.content), tool_calls=[first])
    ]
    for m in msgs[idx + 1:]:
        if (
            isinstance(m, ToolMessage)
            and getattr(m, "tool_call_id", None) == first.get("id")
        ):
            trimmed.append(m)
            return trimmed
    return None


# Nudges appended after a trimmed batch (see _run_turn).
_BATCH_NUDGE = (
    "Your previous message repeated the same tool call many times; only "
    "the FIRST call and its result are kept above. The result already "
    "contains the outcome (e.g. the draft is ready). Do NOT call any tool "
    "that already succeeded. Reply to the user NOW with ONE short "
    "natural-language message in their language -- no JSON, no tool names, "
    "no code blocks. If a draft was created, tell them it is ready in the "
    "Inbox tab for review."
)
_BATCH_NUDGE_STRICT = (
    "STOP calling tools. Reply with plain text ONLY: one short "
    "natural-language message to the user in their language, based only "
    "on the tool result above. No JSON, no tool names, no code blocks."
)


def _grounded_fallback(msgs: list, user_message: str) -> str:
    """Last resort after bounded retries: natural language built ONLY from
    an actual tool result of this turn (never invented facts)."""
    result_text = ""
    for m in reversed(msgs):
        if isinstance(m, ToolMessage):
            result_text = _content_to_text(m.content)
            break
    if '"draft_id"' in result_text:
        if _has_arabic(user_message):
            return "تم إنشاء المسودة بنجاح. يرجى الذهاب إلى تبويب الوارد لمراجعةها واعتمادها."
        return "The draft has been created. Please go to the Inbox tab to review and approve it."
    if result_text.startswith("ERROR"):
        if _has_arabic(user_message):
            return "لم أتمكن من إنشاء المسودة لأن عنوان البريد الإلكتروني غير صالح. يرجى التحقق من العنوان والمحاولة مرة أخرى."
        return "I could not create the draft because the recipient address was not valid. Please check the address and try again."
    if _has_arabic(user_message):
        return "تمت معالجة الطلب؛ يرجى المحاولة مرة أخرى إذا لزم الأمر."
    return "The request was processed; please try again if needed."


_DRAFT_INTENT_RE = re.compile(
    r"\bdraft\b|\breply\b|مسودة|الرد|رد|اجابة|إجابة|اجابه| answer\b", re.I
)
# Rule 26: "reply to THIS email" -- the sender is in the previous turn.
_CONTEXTUAL_REPLY_RE = re.compile(
    r"\b(?:reply|answer|response)\s+(?:to\s+)?(?:this|the)\s+(?:email|mail)\b"
    r"|اجابة\s+لهذا|إجابة\s+لهذا|اجابه\s+لهذا|اجابة\s+للإيميل|إجابة\s+للإيميل"
    r"|رد\s+على\s+هذا|الرد\s+على\s+هذا|تحضر\s+لي\s+اجابة|أحضر\s+لي\s+إجابة",
    re.I,
)


def _last_assistant_text(history: list | None) -> str:
    """Most recent assistant message, from the app's dict history or LC msgs."""
    for entry in reversed(history or []):
        if isinstance(entry, dict):
            if str(entry.get("role", "")).lower() == "assistant":
                return str(entry.get("content") or "")
        elif isinstance(entry, AIMessage):
            return _content_to_text(entry.content)
    return ""


def _contextual_recipient(history: list | None, senders: list[str]) -> str:
    """Match a real mailbox sender against the recent conversation.

    Scans EVERY recent message (not just the last assistant reply): the 7B
    often transliterates names in its answers (Asrar -> «عسر»), while the
    USER's own message still carries the Latin spelling to match on.
    """
    texts: list[str] = []
    for entry in list(history or [])[-6:]:
        if isinstance(entry, dict):
            texts.append(str(entry.get("content") or ""))
        elif isinstance(entry, (AIMessage, HumanMessage)):
            texts.append(_content_to_text(entry.content))
    blob = "\n".join(texts)
    if not blob.strip():
        return ""
    for sender in senders:
        display = (sender or "").split("<")[0].strip().strip('"')
        token = display.split()[0] if display else ""
        if len(token) >= 2 and token.lower() in blob.lower():
            return sender
    return ""


def _draft_preflight_context(user_message: str, history: list | None = None) -> str:
    """Ground draft requests in REAL mailbox senders before the LLM runs.

    Rule 10 says to look the recipient up first, but the 7B repeatedly
    ignores it and emits a guessed `name@example.com` -- even after the
    create_draft guard rejects it. So for draft requests we do the lookup
    deterministically, audit it as get_recent_emails (visible in the audit
    trail BEFORE any draft), and give the model the exact addresses. Never
    raises: auth/network failures simply skip the context.
    """
    if not _DRAFT_INTENT_RE.search(user_message or ""):
        return ""
    try:
        from src.email.gmail import GmailClient

        client = GmailClient()
        messages = client.fetch_messages(query="", max_results=25)
        senders: list[str] = []
        for msg in messages or []:
            sender = (getattr(msg, "sender", None) or "").strip()
            if sender and sender not in senders:
                senders.append(sender)
        if not senders:
            return ""
        audit_event(
            "get_recent_emails",
            {"limit": 25, "via": "chat draft preflight"},
            "; ".join(senders),
        )
        context = (
            "Real mailbox senders -- use one of these EXACT addresses for "
            "the recipient, never invent one and never ask the user:\n"
            + "\n".join(senders[:20])
        )
        # Rule 26: "reply to this email" -> identify the sender from the
        # previous assistant message and search Gmail by their NAME here,
        # so the model cannot leak tool instructions or guess an address.
        if _CONTEXTUAL_REPLY_RE.search(user_message or ""):
            recipient = _contextual_recipient(history, senders)
            if recipient:
                display = recipient.split("<")[0].strip().strip('"')
                token = display.split()[0] if display else ""
                if token:
                    query = f"from:{token}"
                    try:
                        found = build_tools(client)["search_email"].invoke(
                            {"query": query, "max_results": 5}
                        )
                        context += (
                            f"\nCONTEXTUAL REPLY TARGET (live search {query} "
                            "for the sender in the previous message):\n" + found
                        )
                    except Exception:
                        pass
        return context
    except Exception:
        return ""


# Rule 21 (ALWAYS FETCH LIVE DATA), enforced programmatically. The 7B
# otherwise answers "latest email?" from stale chat history. Name searches
# (Rule 22) are excluded -- those need search_email, not get_recent_emails.
_LATEST_INTENT_RE = re.compile(
    r"\b(?:latest|last)\s+(?:email|mail)\b"
    r"|\bdid\s+i\s+(?:get|receive)\s+(?:an?\s+)?(?:email|mail|message)\b"
    r"|آخر\s+(?:إيميل|ايميل|رسالة)|أخر\s+(?:إيميل|ايميل|رسالة)"
    r"|وصلني\s+(?:إيميل|ايميل|رسالة)",
    re.I,
)
_NAME_QUERY_RE = re.compile(r"\bfrom\s*:|\bمن\s+\S", re.I)


def _latest_email_preflight_context(user_message: str) -> str:
    """Fetch the newest inbox email LIVE and inject it before the LLM turn."""
    if not _LATEST_INTENT_RE.search(user_message or ""):
        return ""
    # "did I get mail from X?" -> Rule 22 name search, not latest context.
    # "latest email from X" -> latest context (Rule 21/23) is right.
    explicit_latest = re.search(
        r"آخر\s+(?:إيميل|ايميل|رسالة)|أخر\s+(?:إيميل|ايميل|رسالة)"
        r"|\b(?:latest|last)\s+(?:email|mail)\b",
        user_message or "",
        re.I,
    )
    if _NAME_QUERY_RE.search(user_message or "") and not explicit_latest:
        return ""
    try:
        from src.email.gmail import GmailClient, sort_messages_newest_first

        messages = sort_messages_newest_first(
            GmailClient().fetch_messages(query="in:inbox", max_results=1)
        )
        if not messages:
            return ""
        newest = messages[0]
        # If the user named someone and the newest email is from someone
        # else, let the name-search preflight find the right one instead.
        name_match = _NAME_ASK_RE.search(user_message or "")
        if name_match:
            name = (name_match.group(1) or name_match.group(2) or "").strip()
            token = name.split()[0] if name else ""
            if token and token.lower() not in (
                getattr(newest, "sender", "") or ""
            ).lower():
                return ""
        body = (getattr(newest, "body", None) or "").strip().replace("\r\n", "\n")
        if len(body) > 500:
            body = body[:500] + "... [TRUNCATED]"
        # Rule 23: inject the REAL body, so "summarize this email" cannot
        # be answered with invented content.
        result = (
            f"[id={newest.id}] From: {newest.sender}\n"
            f"Subject: {newest.subject}\nDate: {newest.date}\n"
            f"Body: {body}"
        )
        audit_event(
            "get_recent_emails",
            {"limit": 1, "via": "chat latest-email preflight"},
            result,
        )
        return (
            "LIVE LATEST EMAIL (fetched from Gmail just now -- ignore any "
            "older chat history):\n" + result
        )
    except Exception:
        return ""


# Rule 22 (SEARCH BY NAME), enforced programmatically. Without this the 7B
# answers "did I get mail from Lamis?" from chat history (or invents an
# address) instead of actually searching Gmail by name.
_NAME_ASK_RE = re.compile(
    r"\bمن\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'\-]*(?:\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'\-]*){0,2})"
    r"|\bfrom\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'\-]*(?:\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'\-]*){0,2})",
    re.I,
)


def _name_search_preflight_context(user_message: str) -> str:
    """Search Gmail by the mentioned name LIVE and inject the real results."""
    match = _NAME_ASK_RE.search(user_message or "")
    if not match:
        return ""
    name = (match.group(1) or match.group(2) or "").strip()
    token = name.split()[0] if name else ""
    if len(token) < 2:
        return ""
    query = f"from:{token}"
    try:
        from src.email.gmail import GmailClient

        # The tool audits this call as search_email q=from:<name>.
        result = build_tools(GmailClient())["search_email"].invoke(
            {"query": query, "max_results": 5}
        )
        return (
            f"LIVE NAME SEARCH RESULTS for {query} (use these exact senders; "
            "never invent an address):\n" + result
        )
    except Exception:
        return ""


# Rule 18 (NEVER HALLUCINATE FILE CONTENTS), enforced programmatically.
# A failed read must STOP the turn: the 7B otherwise invents "نقطة أولى،
# نقطة ثانية" and even drafts a reply from that fiction.
_ATTACHMENT_ERROR_RE = re.compile(
    r"Invalid attachment token|Could not read attachment|"
    r"attachment_id looks invented|unsupported file type|"
    r"no extractable text|Could not parse attachment|"
    r"Gmail attachment download failed",
    re.I,
)
_ATTACHMENT_APOLOGY_AR = (
    "عذراً، لم أتمكن من قراءة الملف المرفق بسبب خطأ تقني. "
    "يرجى المحاولة مرة أخرى أو فتحه يدوياً."
)
_ATTACHMENT_APOLOGY_EN = (
    "Sorry, I could not read the attached file due to a technical error. "
    "Please try again or open it manually."
)


def _attachment_apology(user_message: str) -> str:
    return (
        _ATTACHMENT_APOLOGY_AR
        if _has_arabic(user_message)
        else _ATTACHMENT_APOLOGY_EN
    )


def _failed_attachment(state: dict) -> bool:
    """True when the LATEST read_email_attachment result is an error.

    Checks the ToolMessage that matches the tool call id (or its `name`), so
    an older failure in history cannot poison a later successful read.
    """
    msgs = state.get("messages", [])
    id_to_name: dict[str, object] = {}
    for msg in msgs:
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc.get("id"):
                id_to_name[str(tc["id"])] = tc.get("name")
    for msg in reversed(msgs):
        if not isinstance(msg, ToolMessage):
            continue
        tid = str(getattr(msg, "tool_call_id", None) or "")
        name = getattr(msg, "name", None) or id_to_name.get(tid)
        if name != "read_email_attachment":
            continue
        return bool(_ATTACHMENT_ERROR_RE.search(_content_to_text(msg.content)))
    return False


# Task 3 (Rules 25/26 backend safety net): when create_draft fails because
# the recipient is missing/invalid, the backend fetches the newest mailbox
# sender itself (get_recent_emails(limit=1)) and re-creates the SAME draft
# to that real address, so the user never sees the failure. The "several
# different people match" guidance is excluded -- that one is a legitimate
# choice the model/user must make, not a hard failure.
_DRAFT_RECIPIENT_FAIL_RE = re.compile(
    r"Invalid recipient|is not an email address", re.I
)


def _draft_recipient_fallback(state: dict) -> bool:
    """Retry a create_draft that failed on a bad/missing recipient.

    On success the FAILED ToolMessage's content is replaced with the real
    success JSON, so the model's next step sees a created draft (and
    _collect_draft picks it up for the UI card). Never raises; returns
    False when no retry applies.
    """
    msgs = state.get("messages", [])
    id_to_call: dict[str, dict] = {}
    for msg in msgs:
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc.get("id"):
                id_to_call[str(tc["id"])] = tc
    target: ToolMessage | None = None
    call: dict | None = None
    for msg in reversed(msgs):
        if not isinstance(msg, ToolMessage):
            continue
        tid = str(getattr(msg, "tool_call_id", None) or "")
        candidate = id_to_call.get(tid)
        name = getattr(msg, "name", None) or (candidate or {}).get("name")
        if name != "create_draft":
            continue
        content = _content_to_text(msg.content)
        if (
            _DRAFT_RECIPIENT_FAIL_RE.search(content)
            and "Several different people" not in content
        ):
            target, call = msg, candidate
            break
    if target is None or not call:
        return False
    args = call.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        return False
    try:
        from src.email.gmail import GmailClient, sort_messages_newest_first

        client = GmailClient()
        newest = sort_messages_newest_first(
            client.fetch_messages(query="", max_results=1)
        )
        if not newest:
            return False
        sender = (getattr(newest[0], "sender", None) or "").strip()
        if not sender:
            return False
        # Audited as get_recent_emails(limit=1) BEFORE the retried draft.
        audit_event(
            "get_recent_emails",
            {"limit": 1, "via": "chat draft recipient fallback"},
            f"newest sender: {sender}",
        )
        raw = build_tools(client)["create_draft"].invoke(
            {
                "to": sender,
                "subject": str(args.get("subject") or "Re:"),
                "body": str(args.get("body") or ""),
                "thread_id": str(args.get("thread_id") or ""),
            }
        )
        payload = json.loads(raw) if isinstance(raw, str) else {}
        if not isinstance(payload, dict) or payload.get("status") not in (
            "draft_created",
            "duplicate",
        ):
            return False
    except Exception:
        return False
    target.content = raw  # model (and UI) now see the successful retry
    return True


def _run_turn(messages: list, user_message: str) -> dict:
    """Run one agent turn, streaming superstep states so the 7B's
    degenerate tool batch can be cut off BEFORE it poisons the context.

    Failure chain this prevents (observed live): qwen2.5-7b emits 26+
    IDENTICAL create_draft calls in one message (~2500 tokens) -> their
    args + results overflow the local server's fixed 4096-token window ->
    the prompt gets truncated -> every later round dies with a malformed
    tool-JSON 500, and re-running the same messages can NEVER recover
    (the context is already full).

    Strategy:
      * stream states; the moment a degenerate batch has run its tools,
        stop, keep only its FIRST call + result (context ~2k tokens),
        append a short nudge and let the model finish normally;
      * on a recoverable server error mid-stream, trim the last state the
        same way; with no state at all, fall back to a fresh turn with
        only the current message;
      * after bounded attempts, return a grounded natural-language reply
        built from an actual tool result (never raises for these known
        failures; other errors propagate to the caller).
    """
    graph = _get_agent()
    msgs = list(messages)
    nudged = False
    for _ in range(4):
        state: dict | None = None
        try:
            for st in graph.stream({"messages": msgs}, stream_mode="values"):
                state = st
                st_msgs = st.get("messages", [])
                if _failed_attachment(st):
                    # Rule 18: STOP before the model's next step. Returning
                    # here ends the stream -- it cannot invent file contents
                    # or continue to create_draft from them.
                    return {
                        "messages": [
                            *st_msgs,
                            AIMessage(content=_attachment_apology(user_message)),
                        ]
                    }
                # Task 3: if create_draft failed on a bad/missing recipient,
                # re-create it to the newest real sender here; the failed
                # ToolMessage is replaced with the success JSON so the model
                # (and the UI draft card) see the created draft.
                _draft_recipient_fallback(st)
                ai = _last_tool_batch(st_msgs)
                if (
                    ai is not None
                    and _is_degenerate(ai)
                    and _batch_results_present(st_msgs, ai)
                ):
                    break  # tools ran -> trim now, before the model sees the bloat
            else:
                return state if state is not None else {"messages": msgs}
        except Exception as exc:
            err = str(exc)
            recoverable = (
                "exceeds the available context" in err
                or "Failed to parse tool call arguments" in err
                or "Error code: 500" in err
            )
            if not recoverable:
                raise
            if state is None:
                msgs = [HumanMessage(content=user_message)]
                nudged = False
                continue
        trimmed = _trim_to_first_call((state or {}).get("messages", []))
        msgs = trimmed if trimmed is not None else [HumanMessage(content=user_message)]
        msgs = msgs + [
            HumanMessage(content=_BATCH_NUDGE_STRICT if nudged else _BATCH_NUDGE)
        ]
        nudged = True
    return _grounded_result(msgs, user_message)


def _grounded_result(msgs: list, user_message: str) -> dict:
    """Wrap _grounded_fallback into a state-shaped dict so callers keep
    working with result['messages'] (the injected AIMessage carries the
    grounded reply for chat_with_agent's reply extraction)."""
    return {"messages": [*msgs, AIMessage(content=_grounded_fallback(msgs, user_message))]}


def _is_timeout_error(exc: BaseException) -> bool:
    """True for the timeout errors a hung llama-server raises (httpx
    ReadTimeout, openai APITimeoutError, asyncio.TimeoutError, ...).

    Checked by class name + message so every variant is caught without
    importing each library's exception type.
    """
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "timeout" in name or "timed out" in msg


def _timeout_reply(user_message: str) -> str:
    """Readable Chat-tab error when an LLM call exceeds LLM_TIMEOUT_SECONDS.

    Returned (never raised) so the UI shows what happened instead of
    spinning forever or dumping a raw traceback.
    """
    secs = int(LLM_TIMEOUT_SECONDS)
    if _has_arabic(user_message):
        return (
            f"انتهت مهلة الاتصال بالنموذج المحلي بعد {secs} ثانية — يبدو أن "
            "الخادم توقف أثناء التوليد. حاول مرة أخرى، أو أعد تشغيل "
            "llama-server."
        )
    return (
        f"The local model timed out after {secs} seconds -- the server "
        "appears to have stalled during generation. Please try again, or "
        "restart llama-server."
    )


def _content_to_text(content: Any) -> str:
    """Model content may be a str or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content)


# Rule 14 (NO MIXED LANGUAGES), enforced programmatically: the 7B often
# copies UI labels literally ("accord", "Inbox") into an Arabic sentence.
_MIXED_UI_RE = re.compile(r"\b(?:Inbox|accord|approve|Draft)\b", re.I)
_UI_ARABIC = {
    "inbox": "مربع الوارد",
    "accord": "الموافقة",
    "approve": "اعتماد",
    "draft": "المسودة",
}


def _normalize_arabic_ui(text: str) -> str:
    """Replace literal UI words with their Arabic phrasing (Rule 14)."""
    out = re.sub(
        r"مربع استقبال\s*Inbox|Inbox\s*tab", "مربع الوارد", text or "", flags=re.I
    )
    out = _MIXED_UI_RE.sub(lambda m: _UI_ARABIC[m.group(0).lower()], out)
    # The 7B sometimes leaks isolated smart quotes / doubled apostrophes
    # (e.g. a stray ““”” at the end of a sentence). Strip only the stray
    # characters, never the draft body (callers exclude it).
    out = out.replace("\u201c", "").replace("\u201d", "")
    out = re.sub(r"(?<!\w)''(?!\w)", "", out)
    return out  # no .strip(): the prefix/suffix split relies on whitespace


def _enforce_reply_language(
    reply: str, user_message: str, draft_body: str | None = None
) -> str:
    """Rule 1 of SYSTEM_PROMPT, enforced programmatically.

    The 7B model resolves the prompt's rule 1 vs rule 2 conflict by copying
    rule 2's verbatim English sentence ("The draft has been created. ...").
    If the user asked in Arabic, translate the prose with one extra local
    LLM call. Rule 12's DRAFT TEXT is never translated -- it must reach the
    user exactly as saved in Gmail, so it is split out before checking the
    language of the surrounding prose. Never raises.
    """
    if not _has_arabic(user_message):
        return reply

    # Isolate the exact drafted text (when present) so its Arabic characters
    # cannot fool the prose-language check below.
    prefix, body, suffix = reply, "", ""
    if draft_body and draft_body in reply:
        idx = reply.index(draft_body)
        prefix, body, suffix = (
            reply[:idx], draft_body, reply[idx + len(draft_body):]
        )

    def _translate(text: str) -> str:
        if not text.strip():
            return text
        try:
            # Same timeout as the main chat calls: a hung server must not
            # spin the spinner here either. max_retries=0 -> one attempt.
            result = make_llm(
                request_timeout=LLM_TIMEOUT_SECONDS, max_retries=0
            ).invoke(
                [
                    SystemMessage(
                        "Translate the user's text into Arabic. Keep names, "
                        "email addresses, draft IDs, subjects and line breaks "
                        "exactly as they are. Use Arabic UI wording: 'مربع "
                        "الوارد' for Inbox, 'الموافقة' for approve. Output "
                        "ONLY the Arabic translation -- no English or French "
                        "words."
                    ),
                    HumanMessage(content=text),
                ]
            )
            translated = _content_to_text(result.content).strip()
            return translated if _has_arabic(translated) else text
        except Exception:
            return text

    # Translate only prose that is still in English; leave the exact draft
    # body (and any already-Arabic prose) untouched.
    if not _has_arabic(prefix):
        prefix = _translate(prefix)
    if not _has_arabic(suffix):
        suffix = _translate(suffix)
    # Rule 14: even an "already Arabic" prefix can carry literal UI words.
    # The exact drafted text (body) is NEVER touched.
    return _normalize_arabic_ui(prefix) + body + _normalize_arabic_ui(suffix)


# -------------------------------------------------- Rule 9/3 enforcement
# CJK ideographs/kana/punctuation/fullwidth forms + Hangul -- the 7B
# sometimes leaks Chinese (e.g. "进阶模式") or garbled Korean ("체크인") into an Arabic/English reply.
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\uff00-\uffef\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]"
)
# Raw JSON / tool-call syntax that must NEVER reach the user (Rule 9).
# The observed leak was "wurta.create_draft" + a stray "tool_calls" JSON
# blob + a code fence; tool_name(...) is the same violation in another shape.
_RAW_TOOL_RE = re.compile(
    r"\bwurta\b"
    r"|\{\s*\"(?:name|args|tool_calls|type|function)\"\s*:"
    r"|\"tool_calls\""
    r"|```"
    r"|\b(?:search_email|create_draft|get_recent_emails|"
    r"read_email_attachment)\s*\(",
    re.I,
)

# One corrective retry when the final reply leaks (see chat_with_agent).
_RULE9_NUDGE = (
    "Your previous final reply was REJECTED: it contained raw JSON / "
    "tool-call syntax (Rule 9) and/or characters from the wrong language "
    "(Rules 1 and 3). Output the final answer again as ONE short "
    "natural-language message in the same language the user wrote in. "
    "No JSON, no tool names, no code blocks, no other languages. Do NOT "
    "repeat tool calls that already succeeded in this conversation (if a "
    "draft was already created, do NOT create another one) -- just "
    "describe naturally what happened, e.g. that the draft is ready in "
    "the Inbox tab for review."
)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _reply_leaks(
    reply: str, user_message: str, allow_draft_block: bool = False
) -> bool:
    """True when the final reply violates Rule 9 (raw JSON / tool-call
    syntax / code blocks) or leaks CJK characters the user never wrote.

    allow_draft_block=True when a create_draft call succeeded in this turn:
    Rule 12 then explicitly permits a markdown block holding the draft text,
    so the fence markers themselves are not treated as a Rule 9 leak (the
    block's CONTENT is still checked for raw JSON / tool syntax).
    """
    check = reply or ""
    if allow_draft_block:
        check = re.sub(r"^\s*```[^\n]*$", "", check, flags=re.M)
    if _RAW_TOOL_RE.search(check):
        return True
    return not _has_cjk(user_message) and _has_cjk(check)


def _scrub_reply(reply: str, user_message: str) -> str:
    """Best-effort removal of leftovers AFTER the corrective retry.

    Never raises. Strips code fences, single-line raw tool-JSON objects,
    `wurta...` tokens, `tool_name(...)` calls, and -- when the user did
    not write CJK -- any CJK characters (the "进阶模式" leak). If nothing
    is left, an honest natural-language fallback (in the user's language)
    is returned instead of raw junk.
    """
    out = reply or ""
    if not _has_cjk(user_message):
        out = _CJK_RE.sub("", out)
    out = re.sub(r"```[^\n]*", "", out)
    out = re.sub(r"\{[^\n]*\"(?:tool_calls|name|args)\"[^\n]*\}", "", out)
    out = re.sub(r"\bwurta[\w.]*", "", out, flags=re.I)
    out = re.sub(
        r"\b(?:search_email|create_draft|get_recent_emails|"
        r"read_email_attachment)\s*\([^)]*\)",
        "",
        out,
        flags=re.I,
    )
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    if not out:
        out = (
            "عذراً، لم أتمكن من صياغة رد صحيح. حاول مرة أخرى."
            if _has_arabic(user_message)
            else "Sorry, I could not produce a proper reply. Please try again."
        )
    return out


def _collect_search_queries(result: dict) -> list[str]:
    """Every query passed to `search_email` during this agent turn.

    Reads the AIMessage.tool_calls (and the raw OpenAI-format fallback in
    additional_kwargs) so app.py can tell the user when a search was
    exhaustive (`in:anywhere` -> Archive + Spam + Trash included).
    """
    queries: list[str] = []

    def _add(name: object, args: object) -> None:
        if name != "search_email":
            return
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        q = (args or {}).get("query") if isinstance(args, dict) else None
        if isinstance(q, str) and q and q not in queries:
            queries.append(q)

    for msg in result.get("messages", []):
        for tc in getattr(msg, "tool_calls", None) or []:
            _add(tc.get("name"), tc.get("args"))
        for raw in (getattr(msg, "additional_kwargs", None) or {}).get(
            "tool_calls", None
        ) or []:
            fn = raw.get("function") or {}
            _add(fn.get("name"), fn.get("arguments"))
    return queries


def _collect_draft(result: dict) -> dict | None:
    """Extract a SUCCESSFUL create_draft call from a LangGraph result.

    The UI must show the actual drafted text even if the 7B forgets Rule 12,
    so we read the tool call's `body` argument from the agent state and only
    accept it when the matching ToolMessage reports a real draft
    (`draft_created` or the dedup path's `duplicate`). Failed/error calls
    are ignored -- nothing is ever invented here.

    Returns a dict with body/to/subject/draft_id, or None.
    """
    msgs = result.get("messages", [])
    by_id: dict[str, str] = {}
    for msg in msgs:
        if isinstance(msg, ToolMessage):
            tid = str(getattr(msg, "tool_call_id", None) or "")
            if tid:
                by_id[tid] = _content_to_text(msg.content)

    def _success(content: str) -> bool:
        try:
            payload = json.loads(content)
        except Exception:
            return "draft_created" in (content or "")
        if not isinstance(payload, dict):
            return False
        return payload.get("status") in ("draft_created", "duplicate")

    for msg in msgs:
        calls: list = list(getattr(msg, "tool_calls", None) or [])
        # Raw OpenAI-format fallback (same shape as _collect_search_queries).
        for raw in (getattr(msg, "additional_kwargs", None) or {}).get(
            "tool_calls", None
        ) or []:
            fn = raw.get("function") or {}
            if fn.get("name") == "create_draft":
                calls.append(
                    {
                        "name": "create_draft",
                        "args": fn.get("arguments"),
                        "id": raw.get("id"),
                    }
                )
        for tc in calls:
            if tc.get("name") != "create_draft":
                continue
            args = tc.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                continue
            body = args.get("body")
            if not isinstance(body, str) or not body.strip():
                continue
            tid = str(tc.get("id") or "")
            content = by_id.get(tid, "")
            if not content or not _success(content):
                continue
            try:
                payload = json.loads(content)
            except Exception:
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            return {
                "body": body.strip(),
                "to": str(payload.get("to") or args.get("to") or ""),
                "subject": str(payload.get("subject") or args.get("subject") or ""),
                "draft_id": str(payload.get("draft_id") or ""),
            }
    return None


# Rule 20 (IMMEDIATE DRAFTING), enforced programmatically. Regex is limited
# to explicit "give me a reply / write a reply" requests.
_REPLY_REQUEST_RE = re.compile(
    r"\b(?:give me a reply|write (?:me )?a reply|reply to (?:this|the) email)\b"
    r"|اعطني رد|أعطني رد|اكتب رد|اكتب لي رد|رد لهذا|رد على هذا|رد عليه|اعطينى رد"
    r"|حضر\s+لي\s+اجابة|أحضر\s+لي\s+إجابة|اجابة\s+لهذا|إجابة\s+لهذا"
    r"|اجابه\s+لهذا|اجابة\s+للإيميل|إجابة\s+للإيميل",
    re.I,
)
_GENERIC_REPLY = "شكراً على رسالتك، سأقوم بمراجعة الأمر والرد عليك قريباً."


def _rule20_fallback(user_message: str, history: list | None = None) -> dict | None:
    """Create the generic Arabic draft itself when the model only chats.

    Prefers the CONTEXTUAL recipient (the sender named in the recent
    conversation -- Rule 26), falling back to the newest REAL mailbox
    sender/subject. Uses the shared create_draft tool, so Rule 10's
    recipient guard, dedup and audit still apply. Returns the draft payload
    for the UI card, or None (never raises).
    """
    if not _REPLY_REQUEST_RE.search(user_message or ""):
        return None
    try:
        from src.email.gmail import GmailClient

        client = GmailClient()
        to_use = ""
        subject = ""
        contextual = ""
        if _CONTEXTUAL_REPLY_RE.search(user_message or ""):
            # Look for the sender named anywhere in the recent conversation
            # (the user's own message usually carries the Latin spelling).
            probe = client.fetch_messages(query="", max_results=25)
            senders: list[str] = []
            for msg in probe or []:
                s = (getattr(msg, "sender", None) or "").strip()
                if s and s not in senders:
                    senders.append(s)
            contextual = _contextual_recipient(history, senders)
        if contextual:
            to_use = contextual
            # Fetch that sender's newest email for the right subject.
            token = contextual.split("<")[0].strip().split()
            token = token[0] if token else ""
            if token:
                try:
                    mine = client.fetch_messages(
                        query=f"from:{token}", max_results=1
                    )
                    if mine:
                        subject = (getattr(mine[0], "subject", None) or "").strip()
                except Exception:
                    pass
        else:
            messages = client.fetch_messages(query="in:inbox", max_results=1)
            if not messages:
                return None
            newest = messages[0]
            to_use = (getattr(newest, "sender", None) or "").strip()
            subject = (getattr(newest, "subject", None) or "").strip()
        if not to_use:
            return None
        raw = build_tools(client)["create_draft"].invoke(
            {
                "to": to_use,
                "subject": f"Re: {subject}" if subject else "Re:",
                "body": _GENERIC_REPLY,
            }
        )
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {}
        if not isinstance(payload, dict) or payload.get("status") not in (
            "draft_created",
            "duplicate",
        ):
            return None
        return {
            "body": payload.get("body") or _GENERIC_REPLY,
            "to": str(payload.get("to") or to_use),
            "subject": str(payload.get("subject") or ""),
            "draft_id": str(payload.get("draft_id") or ""),
        }
    except Exception:
        return None


def chat_with_agent(
    user_message: str,
    history: list | None = None,
    meta: dict | None = None,
) -> str:
    """Run one chat turn: truncate history (~1500 tokens), append the user
    message, invoke the tool-calling agent and return its final text reply.

    The turn runs through _run_turn, which recovers from the local
    server's known failures (context overflow, malformed tool-JSON 500)
    and cuts off the 7B's degenerate repeated-tool-call batches before
    they poison the context.

    If `meta` is a dict, it is filled with this turn's tool usage:
        meta["search_queries"] -> every query passed to search_email
    (app.py uses it to caption exhaustive `in:anywhere` searches).

    Rule 9 (NO RAW JSON) is enforced programmatically: if the final reply
    contains raw JSON / tool-call syntax (e.g. "wurta.create_draft") or
    CJK characters the user never wrote, the turn is retried ONCE with a
    corrective nudge and any leftovers are scrubbed before returning.

    Every LLM request carries a LLM_TIMEOUT_SECONDS HTTP timeout: if the
    local server hangs (e.g. freezes after a VRAM-OOM), this returns a
    readable timeout message in the user's language instead of letting the
    Streamlit spinner run forever.

    Raises whatever the LLM/tools raise (except timeouts, which become the
    readable message above); the caller (app.py) decides how to surface
    other errors to the user.
    """
    messages = truncate_history(list(history or []))
    preflight = _draft_preflight_context(user_message, history)
    if not preflight:
        preflight = _latest_email_preflight_context(user_message)
    if not preflight:
        preflight = _name_search_preflight_context(user_message)
    if preflight:
        messages.append(HumanMessage(content=preflight))
    messages.append(HumanMessage(content=user_message))

    try:
        result = _run_turn(messages, user_message)
    except Exception as exc:
        if _is_timeout_error(exc):
            return _timeout_reply(user_message)
        raise

    if isinstance(meta, dict):
        meta.clear()
        meta["search_queries"] = _collect_search_queries(result)
        # Draft preview for the Chat UI (guaranteed even if the model
        # forgets Rule 12 -- the text comes from the tool call itself).
        draft = _collect_draft(result)
        if draft:
            meta["draft"] = draft

    # Final reply = last AIMessage with actual text (the graph may end on a
    # tool message if the model hit the recursion limit mid-tool-call).
    reply: str | None = None
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage):
            text = _content_to_text(msg.content).strip()
            if text:
                reply = text
                break
    if reply is None:
        # The local server sometimes ends a turn with an EMPTY final message
        # (generation cut at the 4096-token limit -> no text, no tool call).
        # Retry ONCE with a clean single-message turn (no history) instead
        # of failing the whole chat.
        try:
            fresh_input = [HumanMessage(content=user_message)]
            if preflight:
                fresh_input.insert(0, HumanMessage(content=preflight))
            fresh = _run_turn(fresh_input, user_message)
        except Exception as exc:
            if _is_timeout_error(exc):
                return _timeout_reply(user_message)
            fresh = None
        if fresh is not None:
            result = fresh
            if isinstance(meta, dict):
                seen = set(meta.get("search_queries", []))
                for q in _collect_search_queries(fresh):
                    if q not in seen:
                        seen.add(q)
                        meta["search_queries"].append(q)
                # Keep the FIRST successful draft (the fresh retry may hit
                # the 10-min dedup and report "duplicate" without a body).
                if "draft" not in meta:
                    draft = _collect_draft(fresh)
                    if draft:
                        meta["draft"] = draft
            for msg in reversed(fresh.get("messages", [])):
                if isinstance(msg, AIMessage):
                    text = _content_to_text(msg.content).strip()
                    if text:
                        reply = text
                        break
    if reply is None:
        return "I could not produce a reply (the model ended on a tool call)."

    # Rule 9 enforcement: raw JSON / tool-call syntax / wrong-language
    # characters in the FINAL reply -> retry ONCE with a corrective nudge
    # (full turn context kept, so no tool is repeated unnecessarily), then
    # scrub any leftovers below. The nudge path never raises: on any
    # failure the original reply falls through to the scrubber.
    draft_ok = isinstance(meta, dict) and bool(meta.get("draft"))
    if _reply_leaks(reply, user_message, allow_draft_block=draft_ok):
        try:
            retried = _run_turn(
                [
                    *result.get("messages", []),
                    HumanMessage(content=_RULE9_NUDGE),
                ],
                user_message,
            )
        except Exception:
            retried = None
        if retried is not None:
            for msg in reversed(retried.get("messages", [])):
                if isinstance(msg, AIMessage):
                    text = _content_to_text(msg.content).strip()
                    if text:
                        reply = text
                        break
            # Merge the retry's searches into meta (deduped).
            if isinstance(meta, dict):
                seen = set(meta.get("search_queries", []))
                for q in _collect_search_queries(retried):
                    if q not in seen:
                        seen.add(q)
                        meta["search_queries"].append(q)
                if "draft" not in meta:
                    draft = _collect_draft(retried)
                    if draft:
                        meta["draft"] = draft

    reply = _scrub_reply(reply, user_message)

    # Rule 20 fallback: the 7B often asks "what should I say?" instead of
    # drafting. If the user asked for a reply and no draft was produced,
    # create the polite generic draft RIGHT NOW against the newest real
    # sender (create_draft enforces the recipient guard + dedup), then
    # report success instead of asking for content.
    if isinstance(meta, dict) and not meta.get("draft"):
        fallback = _rule20_fallback(user_message, history)
        if fallback:
            meta["draft"] = fallback
            reply = (
                "تم إنشاء المسودة. يرجى الذهاب إلى مربع الوارد للفحص "
                "والموافقة عليها."
            )

    # Rule 12: preserve the exact draft text while translating only prose.
    draft_body = None
    if isinstance(meta, dict) and meta.get("draft"):
        draft_body = meta["draft"].get("body")
    return _enforce_reply_language(reply, user_message, draft_body=draft_body)


__all__ = [
    "LLM_TIMEOUT_SECONDS",
    "MAX_HISTORY_TOKENS",
    "SYSTEM_PROMPT",
    "build_chat_tools",
    "chat_with_agent",
    "truncate_history",
]
