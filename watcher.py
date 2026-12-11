"""Background email watcher with Windows desktop notifications.

Runs silently in a terminal, checks the mailbox every 15 minutes, triages the
latest emails and pops a notification for every `respond`/`notify` email it
has not notified about before.

SAFETY: this service only TRIAGES and (via process_emails) creates drafts.
It never imports or calls the approval/send path -- nothing is ever sent
automatically. A human still reviews and sends in the Inbox tab.

Run directly (foreground):  python -u watcher.py
Run in background:          powershell -File start-watcher.ps1
One cycle for testing:      $env:WATCHER_ONCE="1"; python -u watcher.py
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

from plyer import notification

from src.config import LLM_BASE_URL, POSTGRES_URI  # noqa: F401 (diagnostics)
from src.service import check_llm, check_postgres, process_emails

CHECK_INTERVAL_SECONDS = 900          # 15 minutes
NOTIFIED_FILE = Path(__file__).resolve().parent / "notified_emails.json"
INTERESTING = ("respond", "notify")
QUERY = os.getenv("WATCHER_QUERY", "in:inbox")
LIMIT = 5


def _load_notified() -> set[str]:
    """Email ids we already notified about (bad/missing file = empty set)."""
    try:
        data = json.loads(NOTIFIED_FILE.read_text(encoding="utf-8"))
        return {str(x) for x in data} if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def _save_notified(ids: set[str]) -> None:
    NOTIFIED_FILE.write_text(
        json.dumps(sorted(ids), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def notify_record(record: dict) -> bool:
    """Pop the Windows notification for one important email.

    Returns False when the desktop notification backend is unavailable so
    the id is NOT marked as notified (we will try again next cycle). The
    message is always printed as a fallback.
    """
    sender = record.get("sender") or "?"
    subject = record.get("subject") or "(بدون موضوع)"
    title = f"📧 إيميل مهم من {sender}"
    message = f"{subject} - يحتاج إلى مراجعة."
    try:
        notification.notify(
            title=title,
            message=message,
            app_name="AI Email Agent",
            timeout=10,
        )
    except Exception as exc:
        print(f"  Desktop notification unavailable: {exc}", flush=True)
        print(f"  {title} | {message}", flush=True)
        return False
    print(f"  Notified: {title} | {message}", flush=True)
    return True


def run_once(process_fn=process_emails) -> int:
    """Run ONE check cycle; returns the number of notifications sent.

    Never raises: an offline LLM/Postgres or a Gmail failure is printed and
    the caller's loop simply waits for the next 15-minute tick.
    """
    print(
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Checking emails...", flush=True
    )

    # Fast, explicit diagnostics for the two services the pipeline needs.
    for name, probe in (("LLM", check_llm), ("PostgreSQL", check_postgres)):
        try:
            ok, detail = probe()
        except Exception as exc:
            ok, detail = False, str(exc)
        if not ok:
            print(f"  {name} unavailable ({detail}); skipping this cycle.", flush=True)
            return 0

    try:
        records = process_fn(limit=LIMIT, query=QUERY) or []
    except Exception as exc:
        print(
            f"  Email check failed ({type(exc).__name__}: {exc}); "
            f"retrying in {CHECK_INTERVAL_SECONDS // 60} min.",
            flush=True,
        )
        return 0

    notified = _load_notified()
    sent = 0
    for record in records:
        if record.get("classification") not in INTERESTING:
            continue
        email_id = str(record.get("id") or "")
        if not email_id or email_id in notified:
            continue
        if notify_record(record):
            notified.add(email_id)
            sent += 1
    if sent:
        _save_notified(notified)

    print(
        f"  Checked {len(records)} email(s); {sent} new notification(s).",
        flush=True,
    )
    return sent


def main() -> None:
    print(
        "AI Email Agent watcher started - drafts only, nothing is ever sent.",
        flush=True,
    )
    print(
        f"  interval={CHECK_INTERVAL_SECONDS}s query={QUERY!r} limit={LIMIT} "
        f"llm={LLM_BASE_URL}",
        flush=True,
    )
    while True:
        try:
            run_once()
        except Exception as exc:  # last-resort guard: the loop must never die
            print(f"  Unexpected watcher error: {exc}", flush=True)
        time.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    if os.getenv("WATCHER_ONCE") == "1":
        run_once()
    else:
        main()
