"""Gmail implementation of EmailClient.

OAuth scope: gmail.modify ONLY (read messages + manage drafts).
There is deliberately no automatic sending: send_draft() is only ever invoked
by `python -m src.main approve <draft_id>` (human approval).
"""
from __future__ import annotations

import base64
import io
import re
from email.message import EmailMessage as MimeEmailMessage
from email.utils import parsedate_to_datetime
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from src.config import GMAIL_CLIENT_SECRET_FILE, GMAIL_SCOPES, GMAIL_TOKEN_FILE
from src.email.base import Draft, EmailClient, EmailMessage


def sort_messages_newest_first(messages: list[EmailMessage]) -> list[EmailMessage]:
    """Sort by the real Date header (descending), not by Gmail's list order.

    Gmail's message order is not guaranteed for every query, and a stale
    order is exactly how "what is my latest email?" ends up answering from
    chat history instead of live data (Rule 21).
    """

    def key(msg: EmailMessage) -> float:
        try:
            return parsedate_to_datetime(msg.date or "").timestamp()
        except (TypeError, ValueError, OverflowError):
            return 0.0

    return sorted(messages, key=key, reverse=True)


class GmailClient(EmailClient):
    def __init__(
        self,
        client_secret: str | Path | None = None,
        token_file: str | Path | None = None,
    ) -> None:
        self._client_secret = Path(client_secret or GMAIL_CLIENT_SECRET_FILE)
        self._token_file = Path(token_file or GMAIL_TOKEN_FILE)
        self._creds: Credentials | None = None
        self._service = None

    # ------------------------------------------------------------------ auth
    def is_authorized(self) -> bool:
        return self._token_file.is_file()

    def authorize_interactive(self) -> Credentials:
        """Print the OAuth URL and wait for the user to paste the code."""
        if not self._client_secret.is_file():
            raise FileNotFoundError(
                f"Gmail OAuth client secrets not found: {self._client_secret}\n"
                "Fix: in Google Cloud Console enable the Gmail API, create an OAuth client ID\n"
                "(type: Desktop app), and save the JSON to that path."
            )
        flow = InstalledAppFlow.from_client_secrets_file(
            str(self._client_secret), GMAIL_SCOPES
        )
        flow.redirect_uri = "http://localhost"
        auth_url, _ = flow.authorization_url(prompt="consent", access_type="offline")
        print("=" * 78)
        print("GMAIL AUTHORIZATION REQUIRED (scope: gmail.modify only -- NO gmail.send)")
        print("Open this URL in your browser and approve access:\n")
        print(auth_url)
        print(
            "\nAfter approving, the browser may show 'site can't be reached' -- that is\n"
            "expected. Copy the 'code' parameter value from the address bar."
        )
        print("=" * 78)
        code = input("Paste the authorization code here: ").strip()
        flow.fetch_token(code=code)
        self._creds = flow.credentials
        self._save(self._creds)
        print("Gmail authorization saved to", self._token_file)
        # Print which mailbox was authorized (non-fatal if profile lookup fails).
        try:
            svc = build("gmail", "v1", credentials=self._creds, cache_discovery=False)
            profile = svc.users().getProfile(userId="me").execute()
            print(f"Gmail authorized for: {profile.get('address')}")
        except Exception:
            pass
        return self._creds

    def _save(self, creds: Credentials) -> None:
        self._token_file.parent.mkdir(parents=True, exist_ok=True)
        self._token_file.write_text(creds.to_json(), encoding="utf-8")

    def _load_or_authorize(self) -> Credentials:
        if self._creds is not None and self._creds.valid:
            return self._creds
        if self._token_file.is_file():
            creds: Credentials | None = None
            try:
                creds = Credentials.from_authorized_user_file(
                    str(self._token_file), GMAIL_SCOPES
                )
            except Exception:
                creds = None
            if creds is not None:
                if creds.expired and creds.refresh_token:
                    try:
                        creds.refresh(Request())
                        self._save(creds)
                    except Exception:
                        creds = None
                if creds is not None and creds.valid:
                    self._creds = creds
                    return creds
        return self.authorize_interactive()

    def _api(self):
        if self._service is not None:
            return self._service
        creds = self._load_or_authorize()
        self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def _call(self, op):
        """Run an API operation, re-authorizing once on 401/403."""
        try:
            return op()
        except HttpError as exc:
            status = getattr(getattr(exc, "resp", None), "status", None)
            if status in (401, 403):
                self._creds = None
                self._service = None
                return op()
            raise

    # -------------------------------------------------------------- messages
    def fetch_messages(self, query: str = "", max_results: int = 5) -> list[EmailMessage]:
        limit = max(1, min(int(max_results), 25))

        def op():
            svc = self._api()
            kwargs = {"userId": "me", "maxResults": limit}
            if query:
                kwargs["q"] = query
            resp = svc.users().messages().list(**kwargs).execute()
            out: list[EmailMessage] = []
            for meta in resp.get("messages", [])[:limit]:
                raw = (
                    svc.users()
                    .messages()
                    .get(userId="me", id=meta["id"], format="full")
                    .execute()
                )
                out.append(self._parse_message(raw))
            return sort_messages_newest_first(out)

        try:
            return self._call(op)
        except HttpError as exc:
            raise RuntimeError(f"Gmail message list failed: {exc}") from exc

    @staticmethod
    def _headers(payload: dict) -> dict:
        return {h["name"].lower(): h["value"] for h in payload.get("headers", [])}

    @classmethod
    def _decode_body(cls, payload: dict, prefer_plain: bool) -> str:
        if not payload:
            return ""
        mime = payload.get("mimeType", "")
        data = (payload.get("body") or {}).get("data") or ""
        if data:
            is_plain = mime.startswith("text/plain")
            if prefer_plain and not is_plain:
                return ""
            text = base64.urlsafe_b64decode(data.encode()).decode(
                "utf-8", errors="replace"
            )
            if mime == "text/html":
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text)
            return text
        for part in payload.get("parts") or []:
            text = cls._decode_body(part, prefer_plain)
            if text:
                return text
        return ""

    @classmethod
    def _body_text(cls, payload: dict) -> str:
        return cls._decode_body(payload, prefer_plain=True) or cls._decode_body(
            payload, prefer_plain=False
        )

    @classmethod
    def _attachments(cls, payload: dict) -> list[dict]:
        """Collect {filename, id} for every attachment part (recursive)."""
        found: list[dict] = []

        def walk(part: dict) -> None:
            name = part.get("filename") or ""
            att_id = (part.get("body") or {}).get("attachmentId") or ""
            if name and att_id:
                found.append({"filename": name, "id": att_id})
            for child in part.get("parts") or []:
                walk(child)

        walk(payload or {})
        return found

    @classmethod
    def _parse_message(cls, raw: dict) -> EmailMessage:
        payload = raw.get("payload", {})
        headers = cls._headers(payload)
        return EmailMessage(
            id=raw.get("id", ""),
            sender=headers.get("from", ""),
            recipient=headers.get("to", ""),
            subject=headers.get("subject", ""),
            date=headers.get("date", ""),
            body=cls._body_text(payload) or raw.get("snippet", ""),
            thread_id=raw.get("threadId", ""),
            attachments=cls._attachments(payload),
        )

    # ----------------------------------------------------------- attachments
    MAX_ATTACHMENT_CHARS = 6000  # ~1500 tokens: protects the 4096-token context

    @staticmethod
    def _extract_pdf(data: bytes) -> str:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    @staticmethod
    def _extract_excel(data: bytes) -> str:
        import pandas as pd

        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        parts = []
        for name, df in sheets.items():
            parts.append(f"## Sheet: {name}\n{df.to_csv(index=False)}")
        return "\n".join(parts)

    @staticmethod
    def _extract_docx(data: bytes) -> str:
        """Extract the paragraphs of a Word (.docx) document as plain text."""
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n".join(
            [p.text for p in document.paragraphs if p.text.strip()]
        )

    def get_attachment_content(
        self, message_id: str, attachment_id: str, filename: str
    ) -> str:
        """Download an attachment from Gmail and extract its text.

        PDFs -> pypdf.PdfReader, Excel (.xlsx/.xlsm/.xls/.ods) ->
        pandas.read_excel rendered as CSV per sheet, Word (.docx) ->
        python-docx paragraphs joined by newlines. The extracted text is
        truncated to MAX_ATTACHMENT_CHARS (~1500 tokens) with a
        '... [TRUNCATED]' marker so it can never blow the local model's
        4096-token context window. Raises RuntimeError on failure (the
        caller turns that into a graceful 'Could not read attachment').
        """

        def op():
            svc = self._api()
            return (
                svc.users()
                .messages()
                .attachments()
                .get(userId="me", messageId=message_id, id=attachment_id)
                .execute()
            )

        try:
            meta = self._call(op)
        except HttpError as exc:
            raise RuntimeError(f"Gmail attachment download failed: {exc}") from exc

        data = base64.urlsafe_b64decode((meta.get("data") or "").encode())
        name = (filename or "").lower()
        if not name.endswith(
            (".pdf", ".docx", ".xlsx", ".xlsm", ".xlsb", ".xls", ".ods",
             ".txt", ".csv", ".md", ".log", ".json")
        ):
            # Only PDF/Word/Excel (+ plain text) are supported: fail cleanly
            # instead of handing the model binary gibberish to summarize.
            raise RuntimeError(
                f"unsupported file type '{filename}' "
                "(only PDF, Word and Excel attachments can be read)"
            )
        try:
            if name.endswith(".pdf"):
                text = self._extract_pdf(data)
            elif name.endswith(".docx"):
                text = self._extract_docx(data)
            elif name.endswith((".xlsx", ".xlsm", ".xlsb", ".xls", ".ods")):
                text = self._extract_excel(data)
            else:
                text = data.decode("utf-8", errors="replace")
        except Exception as exc:
            raise RuntimeError(
                f"Could not parse attachment '{filename}': {exc}"
            ) from exc

        text = (text or "").strip()
        if not text:
            return "Could not read attachment: no extractable text found."
        if len(text) > self.MAX_ATTACHMENT_CHARS:
            text = text[: self.MAX_ATTACHMENT_CHARS].rstrip() + "\n... [TRUNCATED]"
        return text

    def read_attachment_content(
        self, message_id: str, attachment_id: str, filename: str
    ) -> str:
        """Alias of get_attachment_content() used by the dashboard's direct
        '📄 Summarize' button, which bypasses the LLM tool-calling loop."""
        return self.get_attachment_content(message_id, attachment_id, filename)

    # ---------------------------------------------------------------- drafts
    def create_draft(
        self, to: str, subject: str, body: str, thread_id: str = ""
    ) -> Draft:
        msg = MimeEmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()

        def op():
            svc = self._api()
            payload: dict = {"message": {"raw": raw}}
            if thread_id:
                payload["message"]["threadId"] = thread_id
            created = (
                svc.users().drafts().create(userId="me", body=payload).execute()
            )
            return Draft(
                id=created["id"],
                thread_id=created.get("message", {}).get("threadId", thread_id),
                to=to,
                subject=subject,
            )

        try:
            return self._call(op)
        except HttpError as exc:
            raise RuntimeError(f"Gmail draft creation failed: {exc}") from exc

    def get_draft(self, draft_id: str) -> dict:
        """Read a draft's to/subject/body back from Gmail (display only)."""

        def op():
            svc = self._api()
            d = (
                svc.users()
                .drafts()
                .get(userId="me", id=draft_id, format="full")
                .execute()
            )
            payload = d.get("message", {}).get("payload", {})
            headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
            return {
                "to": headers.get("to", ""),
                "subject": headers.get("subject", ""),
                "body": self._body_text(payload),
                "thread_id": d.get("message", {}).get("threadId", ""),
            }

        try:
            return self._call(op)
        except HttpError as exc:
            raise RuntimeError(f"Fetching draft {draft_id} failed: {exc}") from exc

    def update_draft(
        self, draft_id: str, to: str, subject: str, body: str, thread_id: str = ""
    ) -> None:
        """Replace a draft's content in Gmail. Nothing is sent to anyone."""

        msg = MimeEmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()

        def op():
            svc = self._api()
            payload: dict = {"message": {"raw": raw}}
            if thread_id:
                payload["message"]["threadId"] = thread_id
            (
                svc.users()
                .drafts()
                .update(userId="me", id=draft_id, body=payload)
                .execute()
            )

        try:
            self._call(op)
        except HttpError as exc:
            raise RuntimeError(f"Updating draft {draft_id} failed: {exc}") from exc

    def send_draft(self, draft_id: str) -> str:
        """Send an existing draft. ONLY reachable via the manual approve command."""

        def op():
            svc = self._api()
            svc.users().drafts().send(userId="me", body={"id": draft_id}).execute()
            return draft_id

        try:
            return self._call(op)
        except HttpError as exc:
            raise RuntimeError(
                f"Sending draft {draft_id} failed: {exc} (draft may have been deleted)"
            ) from exc
