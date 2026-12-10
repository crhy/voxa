"""Email triage: a spoken digest of the inbox and a read-back of what needs
attention (#56 remainder).

Level-0 READ_ONLY, like the other mail tools: nothing is sent, deleted, moved or
marked, and the only connection that can be made is the user's own IMAP account
over TLS. The digest is rule-built from the existing score — counts, the top
senders, the subjects and the items that stand out — with no AI summarisation;
that is a later slice. With ``VOXA_SIMULATE_ACTIONS`` on, or with no mail account
configured, nothing connects at all.
"""

from __future__ import annotations

import logging

from voxa.agent import mailread
from voxa.agent.mailread import Inbox, Message
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger("voxa.agent.tools.mailtriage")

SIMULATED_TRIAGE = "Mail triage is simulated: your inbox is not being opened."


def _settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def _spoken(items: list[str]) -> str:
    words = [item for item in items if item]
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} and {words[-1]}"


def top_senders(inbox: Inbox, contacts: dict[str, str], limit: int = mailread.SPOKEN_SENDERS) -> list[str]:
    """Senders worth naming, most important first: the unread mail ranked by the
    existing importance score, each sender named once. A sender nothing stands
    out on is left out."""
    senders: list[str] = []
    for message in mailread.importance(inbox.messages, contacts):
        if mailread.score(message, contacts) <= 0:
            continue
        if message.sender and message.sender not in senders:
            senders.append(message.sender)
    return senders[:limit]


def attention(inbox: Inbox, contacts: dict[str, str]) -> list[Message]:
    """The unread mail that needs attention, most important first: the existing
    score decides, and it weighs known contacts and company senders."""
    return mailread.important(inbox.messages, contacts)


def spoken_digest(inbox: Inbox, contacts: dict[str, str]) -> str:
    """One spoken sentence about the unread mail: the count, the top senders by
    the existing score and what they are about."""
    if inbox.count <= 0:
        return mailread.spoken_none()
    plural = "" if inbox.count == 1 else "s"
    senders = top_senders(inbox, contacts)
    if not senders:
        return f"You have {inbox.count} unread email{plural}."
    line = f"You have {inbox.count} unread email{plural}, most important from {_spoken(senders)}."
    topics = [message.subject for message in inbox.messages if message.subject]
    if topics:
        line = f"{line} They are about {_spoken(topics[: mailread.SPOKEN_SENDERS])}."
    return line


def spoken_attention(inbox: Inbox, contacts: dict[str, str]) -> str:
    """The read-back of what needs attention, as sender and subject lines only."""
    items = attention(inbox, contacts)
    if not items:
        return "Nothing in your unread mail needs attention."
    parts = [f"{message.sender or 'someone'}: {message.subject or 'no subject'}" for message in items]
    return "Needs attention: " + "; ".join(parts) + "."


def mail_triage(args: dict[str, str]) -> ToolResult:
    settings = _settings()
    if not _configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_TRIAGE)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        inbox = mailread.unread(client)
        if inbox is None:
            return ToolResult.failure(mailread.UNREADABLE)
        speech = f"{spoken_digest(inbox, settings.contacts)} {spoken_attention(inbox, settings.contacts)}"
        return ToolResult.success(speech, detail=f"{inbox.count} unread in the last {inbox.days:g} days")
    finally:
        mailread.close(client)


def mailtriage_tools() -> list[Tool]:
    return [
        Tool(
            name="mail_triage",
            description=(
                "Triage the inbox by voice: count the unread mail, name the most "
                "important senders and read back what needs attention."
            ),
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=mail_triage,
        ),
    ]