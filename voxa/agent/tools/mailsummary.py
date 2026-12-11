"""The newest inbox message summarised by the brain: the "summarise" verb of #56.

"Summarise my latest email": the newest message of the configured IMAP account is
read strictly read-only - INBOX selected with ``readonly=True`` and every read
``BODY.PEEK``, like mailread and receiptsmail - handed to the shared brain as a
messages list, and the answer is spoken back. The brain is resolved at call time:
this module's own ``ask_model`` seam when one is set, else ``convosummary.ask_model``
(the relay window.py already wires, imported lazily inside the resolver to avoid an
import cycle with tools/__init__.py). When neither is wired, a rule-based summary -
the sender, the date, the subject and the body's first sentences - answers instead,
so the tool always answers.

"Summarise my inbox" / "summarise my recent emails": the newest INBOX_SCAN_COUNT
messages are read the same strictly read-only way and answered as one summary - the
brain's when one is wired, the per-message rule-based lines when none is.

Nothing is sent, deleted, moved or marked seen, no HTTP traffic is made, and mail
that is not configured or cannot be reached is a thing to say, not a crash. Triage
of the whole inbox stays open (a later slice of #56).
"""

from __future__ import annotations

import imaplib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from email import message_from_bytes, policy

from voxa.agent import mailread
from voxa.agent.mailread import _BODY_FETCH, Message, _fetch, _header, _plain_text, _search
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger(__name__)

REACH_ERROR = "I can't reach my brain right now."
NO_MESSAGES = "Your inbox is empty, so there is no email to summarise."
SIMULATED_SUMMARY = "Email summarising is simulated: your inbox is not being opened."

# The newest messages the inbox scan reads, newest first: a 400-message inbox must
# not become a monologue, so only a handful are ever fetched and spoken.
INBOX_SCAN_COUNT = 5

ask_model: Callable[[list[dict]], str] | None = None  # set by the window: messages -> text; None means no brain wired

SUMMARY_PROMPT = (
    "Summarise this email in at most 3 short sentences, under 60 words. "
    "Plain prose only: no headings, no bullet points, no questions back."
)

INBOX_SUMMARY_PROMPT = (
    "Summarise these emails in at most 5 short sentences, under 100 words. "
    "Plain prose only: no headings, no bullet points, no questions back."
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Newest:
    """What the newest-message scan found: the newest INBOX message and its
    plain-text body. ``message`` stays None for an empty inbox; ``readable`` is
    False when the mailbox could not be read at all."""

    message: Message | None = None
    body: str = ""
    readable: bool = True


@dataclass(frozen=True, slots=True)
class InboxScan:
    """What the inbox scan found: the newest INBOX_SCAN_COUNT INBOX messages and
    their plain-text bodies, newest first, as ``(message, body)`` pairs. ``items``
    stays empty for an empty inbox; ``readable`` is False when the mailbox could
    not be read at all."""

    items: tuple[tuple[Message, str], ...] = ()
    readable: bool = True


def _mail_settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _mail_configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def _brain() -> Callable[[list[dict]], str] | None:
    """The brain callable at call time: this module's own ``ask_model`` seam when
    one is set, else ``convosummary.ask_model`` - the relay window.py already
    wires, imported lazily to avoid an import cycle with tools/__init__.py. None
    when neither is wired, and the rule-based summary answers instead."""
    if ask_model is not None:
        return ask_model
    from voxa.agent.tools import convosummary

    return convosummary.ask_model


def _chat_messages(message: Message, body: str) -> list[dict]:
    """The messages list the brain receives: the summary prompt, then the email."""
    lines = []
    if message.sender:
        lines.append(f"From: {message.sender}")
    if message.when is not None:
        lines.append(f"Date: {message.when.strftime('%a, %d %b %Y %H:%M')}")
    if message.subject:
        lines.append(f"Subject: {message.subject}")
    lines.append("")
    lines.append(body)
    return [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _inbox_entry(message: Message, body: str) -> str:
    """One compact entry for the inbox brain: the From / Date / Subject lines and
    the body's first sentences, so the messages list stays small."""
    lines = []
    if message.sender:
        lines.append(f"From: {message.sender}")
    if message.when is not None:
        lines.append(f"Date: {message.when.strftime('%a, %d %b %Y %H:%M')}")
    if message.subject:
        lines.append(f"Subject: {message.subject}")
    opening = _first_sentences(body)
    if opening:
        lines.append(opening)
    return "\n".join(lines)


def _chat_inbox_messages(items: tuple[tuple[Message, str], ...]) -> list[dict]:
    """The messages list the brain receives for the inbox: the summary prompt, then
    one compact entry per message, newest first."""
    return [
        {"role": "system", "content": INBOX_SUMMARY_PROMPT},
        {"role": "user", "content": "\n\n".join(_inbox_entry(message, body) for message, body in items)},
    ]


def _first_sentences(body: str, count: int = 2) -> str:
    """The body's first ``count`` sentences with the whitespace collapsed; "" when
    the body carries no text."""
    text = " ".join(body.split())
    if not text:
        return ""
    return " ".join(_SENTENCE_END.split(text)[:count])


def _rule_summary(message: Message, body: str) -> str:
    """The no-brain answer: who it is from, when, what it is about, and the body's
    first sentences - so the tool always answers even with no brain wired."""
    who = message.sender or message.address or "someone"
    head = f"From {who}"
    if message.when is not None:
        head += f" on {message.when.strftime('%d %B %Y')}"
    if message.subject:
        head += f", about {message.subject}"
    opening = _first_sentences(body)
    if opening:
        return f"{head}: {opening}"
    return f"{head}. There is no readable body in it."


def _newest(client: object) -> Newest:
    """The newest INBOX message and its plain-text body, strictly read-only:
    ``readonly=True`` and ``BODY.PEEK`` leave the server untouched, so nothing is
    sent, deleted, moved or marked seen. Never raises: a mailbox that cannot be
    read comes back ``readable=False``, an empty inbox comes back with ``message``
    left None."""
    try:
        if client.select("INBOX", readonly=True)[0] != "OK":  # type: ignore[attr-defined]
            return Newest(readable=False)
        numbers = _search(client, "ALL")
        if not numbers:
            return Newest()
        number = numbers[-1]  # the newest message in the mailbox
        message = _header(client, number)
        raw = _fetch(client, number, _BODY_FETCH)
        body = _plain_text(message_from_bytes(raw, policy=policy.default)) if raw else ""
        return Newest(message=message, body=body)
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: summarise scan failed: %s", exc)
        return Newest(readable=False)


def _recent(client: object) -> InboxScan:
    """The newest INBOX_SCAN_COUNT INBOX messages with their plain-text bodies,
    strictly read-only: ``readonly=True`` and ``BODY.PEEK`` leave the server
    untouched, so nothing is sent, deleted, moved or marked seen. Never raises:
    a mailbox that cannot be read comes back ``readable=False``, an empty inbox
    comes back with ``items`` empty."""
    try:
        if client.select("INBOX", readonly=True)[0] != "OK":  # type: ignore[attr-defined]
            return InboxScan(readable=False)
        numbers = _search(client, "ALL")
        if not numbers:
            return InboxScan()
        items: list[tuple[Message, str]] = []
        for number in reversed(numbers[-INBOX_SCAN_COUNT:]):  # the newest, newest first
            message = _header(client, number)
            raw = _fetch(client, number, _BODY_FETCH)
            body = _plain_text(message_from_bytes(raw, policy=policy.default)) if raw else ""
            items.append((message, body))
        return InboxScan(items=tuple(items))
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: inbox scan failed: %s", exc)
        return InboxScan(readable=False)


def _summarize_email_handler(args: dict[str, str]) -> ToolResult:
    settings = _mail_settings()
    if not _mail_configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_SUMMARY)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        newest = _newest(client)
    finally:
        mailread.close(client)
    if not newest.readable:
        return ToolResult.failure(mailread.UNREADABLE)
    if newest.message is None:
        return ToolResult.success(NO_MESSAGES, detail="0 messages")
    message, body = newest.message, newest.body
    brain = _brain()
    if brain is None:
        return ToolResult.success(_rule_summary(message, body), detail="rule-based: no brain wired")
    try:
        reply = brain(_chat_messages(message, body))
    except Exception:
        return ToolResult.failure(REACH_ERROR)
    text = (reply or "").strip()
    if not text:
        return ToolResult.success(_rule_summary(message, body), detail="empty brain answer, rule-based")
    return ToolResult.success(text, detail=f"AI summary of message {message.number}")


def _rule_lines(items: tuple[tuple[Message, str], ...]) -> str:
    """The no-brain answer for the inbox: one rule-based line per message, newest
    first, so the tool always answers even with no brain wired."""
    return " ".join(_rule_summary(message, body) for message, body in items)


def _summarize_inbox_handler(args: dict[str, str]) -> ToolResult:
    settings = _mail_settings()
    if not _mail_configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_SUMMARY)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        scan = _recent(client)
    finally:
        mailread.close(client)
    if not scan.readable:
        return ToolResult.failure(mailread.UNREADABLE)
    if not scan.items:
        return ToolResult.success(NO_MESSAGES, detail="0 messages")
    count = len(scan.items)
    brain = _brain()
    if brain is None:
        return ToolResult.success(_rule_lines(scan.items), detail=f"rule-based: no brain wired, {count} messages")
    try:
        reply = brain(_chat_inbox_messages(scan.items))
    except Exception:
        return ToolResult.failure(REACH_ERROR)
    text = (reply or "").strip()
    if not text:
        return ToolResult.success(_rule_lines(scan.items), detail=f"empty brain answer, rule-based, {count} messages")
    return ToolResult.success(text, detail=f"AI summary of {count} messages")


def mailsummary_tools() -> list[Tool]:
    return [
        Tool(
            name="summarize_email",
            description=(
                "Summarise the newest email in the inbox: who it is from, when, what it is "
                "about and what it says, read strictly read-only."
            ),
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_summarize_email_handler,
        ),
        Tool(
            name="summarize_inbox",
            description=(
                "Summarise the newest emails in the inbox: who each is from, when and what "
                "each is about, read strictly read-only."
            ),
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_summarize_inbox_handler,
        ),
    ]