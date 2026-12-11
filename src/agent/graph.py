"""Graph assembly: START -> triage -> (ignore END | notify -> END | respond -> agent -> END).

The response agent only ever creates drafts; the graph terminates after
draft creation and never performs a send.
"""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent.response import make_agent_node
from src.agent.state import AgentState
from src.agent.triage import make_triage_node
from src.config import make_llm
from src.email.base import EmailClient

def notify_node(state: AgentState) -> dict:
    email = state.get("email") or {}
    subject = email.get("subject") or "(no subject)"
    sender = email.get("from") or email.get("sender") or "?"
    return {
        "outcome": f"notify: '{subject}' from {sender} (no reply sent, user informed only)",
    }


def _route(state: AgentState) -> str:
    classification = state.get("classification")
    if classification == "respond":
        return "agent"
    if classification == "notify":
        return "notify"
    return END  # ignore (and any unexpected value) -> terminate


def build_graph(
    client: EmailClient,
    store: Any = None,
    checkpointer: Any = None,
    llm: Any = None,
    allowed_senders: list[str] | None = None,
):
    """Compile the triage + response graph.

    client/store/checkpointer/llm are injectable so tests can run with fakes
    and no live LLM, Gmail, or Postgres."""
    _llm = llm or make_llm()

    graph = StateGraph(AgentState)
    graph.add_node(
        "triage",
        make_triage_node(
            store=store, llm=_llm, allowed_senders=allowed_senders
        ),
    )
    graph.add_node("notify", notify_node)
    graph.add_node(
        "agent", make_agent_node(client, store=store, llm=_llm)
    )

    graph.add_edge(START, "triage")
    graph.add_conditional_edges(
        "triage",
        _route,
        {"agent": "agent", "notify": "notify", END: END},
    )
    graph.add_edge("notify", END)
    graph.add_edge("agent", END)

    return graph.compile(checkpointer=checkpointer)
