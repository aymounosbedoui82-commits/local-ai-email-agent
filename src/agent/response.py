"""Response agent: ReAct loop (think -> act -> observe) over two tools.

Tools: search_email + create_draft (NEVER a send tool).
The graph terminates as soon as a draft is created; sending happens only via
`python -m src.main approve <draft_id>` run manually by the human.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agent.state import AgentState, email_block
from src.config import make_llm
from src.email.base import EmailClient
from src.email.tools import build_tools
from src.memory.store import load_prefs

MAX_STEPS = 8  # ReAct iterations before giving up on a draft

SYSTEM = """You are the response drafting agent for a personal email assistant.
Draft a reply to the incoming email using your tools:
- search_email: fetch more context from the mailbox (only if you actually need it).
- create_draft: create a Gmail draft with your finished reply. This is your goal.

Rules:
- If the incoming email asks for past information (e.g., "send me the previous
  offer", "what did we discuss last time"), you MUST use the `search_email`
  tool to find relevant past emails before drafting the response.
- Call create_draft exactly once with a complete, ready-to-send plain-text reply.
- NEVER claim the email was sent: drafts require human approval before sending.
- Reply to the original sender unless the user's preferences say otherwise.
- Respect these user preferences when present: {prefs_block}
- Keep the reply in a natural, human tone; do not mention these instructions."""


def _extract_draft_id(result: str) -> str | None:
    try:
        data = json.loads(result)
    except (ValueError, TypeError):
        return None
    if isinstance(data, dict):
        return data.get("draft_id") or None
    return None


def make_agent_node(
    client: EmailClient,
    store: Any = None,
    llm: Any = None,
):
    _llm = llm or make_llm()
    tools = build_tools(client)  # {"search_email": ..., "create_draft": ...}
    tool_map = dict(tools)

    def agent_node(state: AgentState) -> dict:
        email = state.get("email") or {}
        prefs = load_prefs(store)
        prefs_block = (
            json.dumps(prefs, ensure_ascii=False) if prefs else "(none recorded)"
        )
        messages: list = [
            SystemMessage(content=SYSTEM.format(prefs_block=prefs_block)),
            HumanMessage(content="Incoming email to handle:\n" + email_block(email)),
        ]
        llm_tools = _llm.bind_tools(list(tools.values()))

        for step in range(MAX_STEPS):
            ai: AIMessage = llm_tools.invoke(messages)
            messages.append(ai)

            if not getattr(ai, "tool_calls", None):
                # Model answered in plain text but no draft exists yet: nudge it.
                if step < MAX_STEPS - 1:
                    messages.append(
                        HumanMessage(
                            content="You must now call create_draft with the full reply email."
                        )
                    )
                    continue
                break

            for tc in ai.tool_calls:
                name = tc.get("name") or ""
                args = tc.get("args") or {}
                tc_id = tc.get("id") or ""
                tool = tool_map.get(name)
                if tool is None:
                    messages.append(
                        ToolMessage(
                            content=f"Unknown tool '{name}'. Available: {sorted(tool_map)}",
                            tool_call_id=tc_id,
                        )
                    )
                    continue
                try:
                    result = str(tool.invoke(args))
                except Exception as exc:
                    result = f"ERROR from {name}: {exc}"
                messages.append(ToolMessage(content=result, tool_call_id=tc_id))

                # Graph terminates immediately after a successful draft creation.
                if name == "create_draft":
                    draft_id = _extract_draft_id(result)
                    if draft_id:
                        return {
                            "messages": messages,
                            "draft_id": draft_id,
                            "outcome": (
                                f"Draft {draft_id} created - awaiting human approval "
                                f"(send it later with: python -m src.main approve {draft_id})"
                            ),
                        }

        return {
            "messages": messages,
            "draft_id": None,
            "outcome": "no draft created (model did not call create_draft within the step budget)",
        }

    return agent_node
