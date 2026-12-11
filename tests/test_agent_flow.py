"""Graph behavior tests with fakes (no live LLM, no Gmail, no Postgres)."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage

from src.agent.graph import build_graph
from src.email.base import Draft, EmailClient, EmailMessage
from src.email.tools import build_tools

EMAIL = {
    "id": "m1",
    "from": "stranger@evil.example",
    "to": "me@example.com",
    "subject": "Exclusive offer!!!",
    "date": "",
    "body": "buy stuff",
    "snippet": "buy stuff",
    "thread_id": "t1",
}


class FakeEmailClient(EmailClient):
    def __init__(self):
        self.drafts: list[Draft] = []
        self.sent: list[str] = []
        self.searches: list[str] = []

    def fetch_messages(self, query="", max_results=5):
        self.searches.append(query)
        return [
            EmailMessage(
                id="m1",
                sender="alice@example.com",
                recipient="me@example.com",
                subject="Lunch?",
                date="",
                body="Lunch at noon?",
                thread_id="t1",
            )
        ]

    def create_draft(self, to, subject, body, thread_id=""):
        draft = Draft(id="draft-123", thread_id=thread_id, to=to, subject=subject)
        self.drafts.append(draft)
        return draft

    def send_draft(self, draft_id):
        self.sent.append(draft_id)
        return draft_id

    def is_authorized(self):
        return True


class ExplodingLLM:
    """Any LLM touch raises: proves the allowlist path made NO model call."""

    def with_structured_output(self, *a, **k):
        raise AssertionError("LLM MUST NOT be called on the allowlist path")

    def bind_tools(self, *a, **k):
        raise AssertionError("LLM MUST NOT be called on the allowlist path")


class FakeLLM:
    """Triage says 'respond', then the agent makes one create_draft tool call."""

    def __init__(self):
        self.triage_calls = 0
        self.agent_calls = 0

    def with_structured_output(self, schema):
        outer = self

        class _R:
            def invoke(self, msgs):
                outer.triage_calls += 1
                return schema(reasoning="test decision", classification="respond")

        return _R()

    def bind_tools(self, tools):
        outer = self

        class _B:
            def invoke(self, msgs):
                outer.agent_calls += 1
                if any(getattr(m, "type", "") == "tool" for m in msgs):
                    return AIMessage(content="Draft created; awaiting approval.")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_draft",
                            "args": {
                                "to": "alice@company.net",
                                "subject": "Re: Lunch?",
                                "body": "Noon works for me.",
                            },
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )

        return _B()


def test_allowlist_forces_ignore_without_llm(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    graph = build_graph(
        client=FakeEmailClient(),
        llm=ExplodingLLM(),
        allowed_senders=["boss@corp.example"],
    )
    state = graph.invoke({"email": dict(EMAIL), "messages": []})
    assert state["classification"] == "ignore"
    assert "ALLOWED_SENDERS" in state["reasoning"]
    # ignore path never reached the agent: no draft, no audit entries
    assert not (tmp_path / "audit.jsonl").exists()


def test_empty_allowlist_disables_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    llm = FakeLLM()
    graph = build_graph(
        client=FakeEmailClient(), llm=llm, allowed_senders=[]
    )
    state = graph.invoke({"email": dict(EMAIL), "messages": []})
    # empty list = disabled -> the LLM WAS consulted
    assert llm.triage_calls == 1
    assert state["classification"] == "respond"


def test_respond_creates_draft_and_graph_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    client = FakeEmailClient()
    llm = FakeLLM()
    graph = build_graph(client=client, llm=llm, allowed_senders=[])
    state = graph.invoke({"email": dict(EMAIL), "messages": []})

    assert state["classification"] == "respond"
    assert state["draft_id"] == "draft-123"
    assert client.drafts and client.drafts[0].to == "alice@company.net"
    assert client.sent == []  # nothing is ever sent automatically

    # ReAct loop terminated immediately after the draft was created:
    # exactly one agent LLM call (the one that emitted the create_draft tool call).
    assert llm.agent_calls == 1

    entries = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(e["tool"] == "create_draft" for e in entries)
    for e in entries:
        assert set(e) >= {"timestamp", "tool", "args", "result_summary"}
        assert e["tool"] in {"search_email", "create_draft", "approve_send"}


def test_tools_have_no_send_tool():
    tools = build_tools(FakeEmailClient())
    assert set(tools) == {"search_email", "create_draft"}
    assert not any("send" in name for name in tools)
