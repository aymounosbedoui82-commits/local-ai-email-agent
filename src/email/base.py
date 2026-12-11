"""Email client abstraction. Gmail implementation lives in .gmail."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class EmailMessage:
    id: str
    sender: str
    recipient: str
    subject: str
    date: str
    body: str
    thread_id: str = ""
    # File attachments as [{"filename": ..., "id": ...}] (Gmail attachment id),
    # empty when the message has none. Used by the Chat agent's
    # read_email_attachment tool and shown under the subject in the Inbox UI.
    attachments: list = field(default_factory=list)


@dataclass
class Draft:
    id: str
    thread_id: str
    to: str
    subject: str


class EmailClient(ABC):
    """Mailbox operations available to the agent.

    Note: send_draft() is NEVER exposed as an agent tool. It is only reachable
    from the manual CLI command: python -m src.main approve <draft_id>
    """

    @abstractmethod
    def fetch_messages(self, query: str = "", max_results: int = 5) -> list[EmailMessage]:
        """Search the mailbox (Gmail search syntax) and return parsed messages."""

    @abstractmethod
    def create_draft(
        self, to: str, subject: str, body: str, thread_id: str = ""
    ) -> Draft:
        """Create a Gmail draft. Nothing is sent to the recipient."""

    @abstractmethod
    def send_draft(self, draft_id: str) -> str:
        """Send an existing draft. Called ONLY by the human-approval CLI path."""

    @abstractmethod
    def is_authorized(self) -> bool:
        """True when a saved Gmail OAuth token exists (scope: gmail.modify)."""
