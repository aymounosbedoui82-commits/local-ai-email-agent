"""Streamlit dashboard for the local AI email agent.

Run from the email-agent folder:

    streamlit run app.py

Two tabs:
  - 📥 Inbox: triage results, draft review and the human-approval send gate
  - 💬 Chat:  conversational agent over the mailbox (tools: search_email,
              get_recent_emails, create_draft -- never a send tool)

The dashboard only orchestrates the shared service layers (src.service for
inbox processing, src.chat_service for the Chat tab); all triage/response/
approval logic stays in the agent code, so the web UI and the CLI always
behave identically. Gmail remains drafts-only: the "Approve & Send" button
is the human-in-the-loop gate.
"""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.chat_service import chat_with_agent
from src.service import (
    approve_draft,
    check_gmail,
    check_llm,
    check_postgres,
    process_emails,
    update_draft,
)

# ------------------------------------------------------------------ setup
st.set_page_config(
    page_title="AI Email Agent",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

BADGES = {
    "ignore": "🔴 ignore",
    "notify": "🟡 notify",
    "respond": "🟢 respond",
}
BADGE_COLOR = {
    "ignore": "var(--red-70)",
    "notify": "var(--orange-70)",
    "respond": "var(--green-70)",
}


def _status_line(label: str, ok: bool, detail: str) -> None:
    """One colored health row: 🟢/🔴 + short label + non-sensitive detail."""
    icon = "🟢" if ok else "🔴"
    st.sidebar.markdown(f"**{icon} {label}**")
    st.sidebar.caption(detail)


def _summarize_attachment(
    message_id: str, attachment_id: str, filename: str
) -> tuple[str, str]:
    """Direct attachment summarization for the Inbox '📄 Summarize' button.

    Bypasses the chat agent's LLM tool-calling entirely: read the file with
    GmailClient.read_attachment_content(), then ONE plain LLM call with a
    fixed prompt. Returns (kind, text), kind in {"ok", "error"}; read
    failures come back as 'Could not read attachment: ...' so nothing can
    be hallucinated.
    """
    from src.config import make_llm
    from src.email.gmail import GmailClient

    try:
        text = GmailClient().read_attachment_content(
            message_id, attachment_id, filename
        )
    except Exception as exc:
        return "error", f"Could not read attachment: {exc}"
    if text.startswith("Could not read attachment"):
        return "error", text
    try:
        result = make_llm().invoke(f"Summarize this document in Arabic: {text}")
        content = getattr(result, "content", result)
        if isinstance(content, list):  # content blocks -> plain text
            content = "".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in content
            )
        summary = str(content).strip()
        if not summary:
            return "error", "Could not summarize: the model returned an empty reply."
        return "ok", summary
    except Exception as exc:
        return "error", f"Could not summarize the attachment: {exc}"


@st.cache_data(ttl=30, show_spinner=False)
def _health_snapshot() -> dict:
    """Cached so the sidebar doesn't re-ping every widget interaction."""
    llm_ok, llm_detail = check_llm()
    db_ok, db_detail = check_postgres()
    gm_ok, gm_detail = check_gmail()
    return {
        "llm": (llm_ok, llm_detail),
        "db": (db_ok, db_detail),
        "gmail": (gm_ok, gm_detail),
    }


# --------------------------------------------------------------- session
if "results" not in st.session_state:
    st.session_state.results = []          # last processed batch
if "sent_drafts" not in st.session_state:
    st.session_state.sent_drafts = set()   # draft ids already approved+sent
if "flash" not in st.session_state:
    st.session_state.flash = None          # one-shot success/error message
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []     # Chat tab conversation

# ---------------------------------------------------------------- sidebar
st.sidebar.title("AI Email Agent Control Panel")
st.sidebar.caption("Local llama.cpp · Gmail drafts-only · human approval")

if st.sidebar.button("🔄 Refresh status", use_container_width=True):
    _health_snapshot.clear()
    st.rerun()

health = _health_snapshot()
_status_line("LLM", *health["llm"])
_status_line("PostgreSQL", *health["db"])
_status_line("Gmail", *health["gmail"])

st.sidebar.divider()
limit = st.sidebar.number_input(
    "Number of emails to fetch",
    min_value=1,
    max_value=10,
    value=3,
    step=1,
)
query = st.sidebar.text_input("Gmail query", value="in:inbox")

st.sidebar.divider()
fetch_clicked = st.sidebar.button(
    "🔄 Fetch & Process Emails", type="primary", use_container_width=True
)

if fetch_clicked:
    if not health["llm"][0] or not health["db"][0] or not health["gmail"][0]:
        st.sidebar.error("Fix the red services above before fetching.")
    else:
        st.session_state.flash = None
        progress = st.sidebar.empty()
        try:
            results = process_emails(
                limit=int(limit),
                query=query,
                on_progress=lambda i, n, subj: progress.markdown(
                    f"⏳ *({i}/{n}) {subj[:48]}*"
                ),
            )
            st.session_state.results = results
            n_respond = sum(1 for r in results if r["classification"] == "respond")
            st.session_state.flash = (
                f"Processed {len(results)} email(s): "
                f"{n_respond} draft(s) awaiting approval."
                if results
                else "No messages matched."
            )
        except Exception as exc:
            st.session_state.flash = None
            st.session_state.results = []
            st.error(f"Processing failed: {exc}")
        progress.empty()
        st.rerun()

# ------------------------------------------------------------------ tabs
tab_inbox, tab_chat = st.tabs(["📥 Inbox", "💬 Chat"])

# =============================================================== Inbox tab
with tab_inbox:
    st.title("📥 Inbox")
    st.divider()

    if st.session_state.flash:
        st.success(st.session_state.flash)
        st.session_state.flash = None

    if not st.session_state.results:
        st.info(
            "No emails processed yet. Use **🔄 Fetch & Process Emails** "
            "in the sidebar to triage your inbox."
        )
    else:
        # -------------------------------------------------------- email cards
        for rec in st.session_state.results:
            cls = rec.get("classification") or "ignore"
            badge = BADGES.get(cls, f"⚪ {cls}")
            draft_id = rec.get("draft_id")
            already_sent = draft_id in st.session_state.sent_drafts

            with st.container(border=True):
                head_l, head_r = st.columns([6, 2])
                with head_l:
                    st.markdown(f"**{rec.get('subject') or '(no subject)'}**")
                    atts = rec.get("attachments") or []
                    if atts:
                        # Filenames under the subject, each with a direct
                        # '📄 Summarize' button (bypasses LLM tool-calling,
                        # so it can never hallucinate an attachment_id).
                        for i, a in enumerate(atts):
                            att_name = (
                                a.get("filename") if isinstance(a, dict) else str(a)
                            )
                            att_id = (
                                (a.get("id") if isinstance(a, dict) else "") or ""
                            )
                            name_c, btn_c = st.columns([5, 2])
                            with name_c:
                                st.caption(f"📎 {att_name}")
                            with btn_c:
                                if st.button(
                                    "📄 Summarize",
                                    key=f"sum_{rec.get('id', '')}_{i}",
                                    help=f"Read & summarize '{att_name}' directly",
                                ):
                                    with st.spinner(
                                        f"Reading {att_name[:32]}…"
                                    ):
                                        kind, text = _summarize_attachment(
                                            rec.get("id", ""), att_id, att_name
                                        )
                                    st.session_state[
                                        f"att_summary_{rec.get('id', '')}_{i}"
                                    ] = (kind, text, att_name)
                    st.caption(
                        f"From: {rec.get('sender') or '?'} · {rec.get('date') or ''}"
                    )
                with head_r:
                    st.markdown(
                        f"<h4 style='text-align:right; color:{BADGE_COLOR.get(cls, 'inherit')};"
                        f" margin:0'>{badge}</h4>",
                        unsafe_allow_html=True,
                    )

                if rec.get("error"):
                    st.error(f"Failed to process: {rec['error']}")
                    continue

                if rec.get("reasoning"):
                    st.caption(f"💡 {rec['reasoning']}")
                if rec.get("outcome"):
                    st.caption(f"Outcome: {rec['outcome']}")

                # '📄 Summarize' button results (direct attachment reads)
                for i in range(len(rec.get("attachments") or [])):
                    skey = f"att_summary_{rec.get('id', '')}_{i}"
                    if skey in st.session_state:
                        kind, text, att_name = st.session_state[skey]
                        if kind == "ok":
                            st.info(f"📄 **{att_name}** — summary\n\n{text}")
                        else:
                            st.error(text)

                # --------------------------------------- draft review + approval
                if cls == "respond" and draft_id:
                    st.divider()
                    draft = rec.get("draft") or {}
                    body_key = f"draft_body_{draft_id}"
                    if body_key not in st.session_state:
                        st.session_state[body_key] = draft.get("body", "")

                    dr_l, dr_r = st.columns([5, 3])
                    with dr_l:
                        st.markdown(f"✉️ **Draft reply** → `{draft.get('to') or '?'}`")
                    with dr_r:
                        st.caption(
                            f"Subject: {draft.get('subject') or ''} · id `{draft_id}`"
                        )

                    allow_edit = st.checkbox(
                        "Allow editing before sending",
                        key=f"edit_{draft_id}",
                        value=False,
                    )
                    st.text_area(
                        "Draft text",
                        key=body_key,
                        height=220,
                        disabled=not allow_edit,
                        label_visibility="collapsed",
                    )

                    act_l, act_m, act_r = st.columns([3, 2, 3])
                    with act_l:
                        if allow_edit:
                            if st.button("💾 Save draft", key=f"save_{draft_id}"):
                                try:
                                    update_draft(
                                        draft_id,
                                        to=draft.get("to", ""),
                                        subject=draft.get("subject", ""),
                                        body=st.session_state[body_key],
                                        thread_id=draft.get("thread_id", "")
                                        or rec.get("thread_id", ""),
                                    )
                                    st.success(
                                        "Draft updated in Gmail (still not sent)."
                                    )
                                except Exception as exc:
                                    st.error(f"Save failed: {exc}")
                    with act_r:
                        if already_sent:
                            st.button(
                                "✅ Sent", key=f"sent_{draft_id}",
                                disabled=True, use_container_width=True,
                            )
                        else:
                            if st.button(
                                "✉️ Approve & Send",
                                key=f"send_{draft_id}",
                                type="primary",
                                use_container_width=True,
                            ):
                                # Persist an unsent edit first so Gmail sends
                                # what the user actually saw in the text area.
                                try:
                                    if allow_edit:
                                        update_draft(
                                            draft_id,
                                            to=draft.get("to", ""),
                                            subject=draft.get("subject", ""),
                                            body=st.session_state[body_key],
                                            thread_id=draft.get("thread_id", "")
                                            or rec.get("thread_id", ""),
                                        )
                                    approve_draft(draft_id, source="Web UI")
                                    st.session_state.sent_drafts.add(draft_id)
                                    st.session_state.flash = (
                                        f"✅ Draft {draft_id} sent to "
                                        f"{draft.get('to') or 'recipient'} "
                                        "(human-approved)."
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Send failed: {exc}")
                elif cls == "respond" and not draft_id:
                    st.warning("Respond decision, but no draft was created.")

def _render_draft_card(draft: dict) -> None:
    """Show the ACTUAL generated draft text inside a chat turn.

    The payload comes from chat_service._collect_draft() -- the `body` of a
    successfully executed create_draft tool call -- never from the 7B's
    prose. This guarantees the user sees exactly what was saved in Gmail
    even if the model forgets Rule 12.
    """
    body = str(draft.get("body") or "").strip()
    if not body:
        return
    with st.container(border=True):
        st.info(f"**Draft Created**\n\n{body}", icon="📝")
        bits = []
        if draft.get("to"):
            bits.append(f"To: {draft['to']}")
        if draft.get("subject"):
            bits.append(f"Subject: {draft['subject']}")
        if draft.get("draft_id"):
            bits.append(f"ID: {draft['draft_id']}")
        if bits:
            st.caption(" · ".join(bits))


# ================================================================ Chat tab
with tab_chat:
    head_l, head_r = st.columns([8, 2])
    with head_l:
        st.title("💬 Chat")
        st.caption(
            "Ask about your inbox or ask me to draft a reply. Drafts are "
            "created in Gmail and still need your approval in the Inbox tab "
            "— nothing is sent automatically."
        )
    with head_r:
        if st.session_state.chat_history and st.button(
            "🧹 Clear chat", use_container_width=True
        ):
            st.session_state.chat_history = []
            st.rerun()
    st.divider()

    if not st.session_state.chat_history:
        st.info(
            'Try: **"Summarize my last 3 emails"** · **"Any unread mail '
            'from my boss?"** · **"Draft a reply to the last email"**'
        )

    # ------------------------------------------------------ conversation
    exhaustive_caption = (
        "🔍 Exhaustive search — results include Archive, Spam and Trash "
        "(`in:anywhere`), not just the Inbox."
    )
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("draft"):
                _render_draft_card(msg["draft"])
            if msg.get("exhaustive"):
                st.caption(exhaustive_caption)

    if prompt := st.chat_input("Ask me anything about your emails..."):
        st.session_state.chat_history.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        chat_meta: dict = {}
        with st.chat_message("assistant"):
            with st.spinner("Thinking… (may use mailbox tools)"):
                try:
                    reply = chat_with_agent(
                        prompt,
                        st.session_state.chat_history[:-1],
                        meta=chat_meta,
                    )
                except Exception as exc:
                    reply = f"⚠️ Sorry, something went wrong: {exc}"
            exhaustive = any(
                "in:anywhere" in q for q in chat_meta.get("search_queries", [])
            )
            st.markdown(reply)
            # Draft preview is rendered from the executed tool call, so the
            # drafted text is always visible in chat (Rule 12 backstop).
            draft_preview = chat_meta.get("draft")
            if draft_preview:
                _render_draft_card(draft_preview)
            if exhaustive:
                st.caption(exhaustive_caption)

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": reply,
                "exhaustive": exhaustive,
                "draft": draft_preview,
            }
        )

    st.caption(
        "Tip: The agent can search your entire inbox using Gmail search "
        "syntax (e.g., `filename:pdf`, `from:boss`)."
    )

# ---------------------------------------------------------------- footer
st.sidebar.divider()
st.sidebar.caption(
    f"Last run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · "
    f"{len(st.session_state.results)} email(s) in view · "
    f"{len(st.session_state.chat_history)} chat message(s)"
)
