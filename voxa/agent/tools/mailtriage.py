"""Email triage: a spoken digest of the inbox, a read-back of what needs
attention, and the per-category triage of the unread mail (#56 remainder).

Level-0 READ_ONLY, like the other mail tools: nothing is sent, deleted, moved or
marked, and the only connection that can be made is the user's own IMAP account
over TLS. The digest is rule-built from the existing score — counts, the top
senders, the subjects and the items that stand out — with no AI summarisation;
that is a later slice. The categories (reply-needed, receipts, tickets,
newsletters and other) are classified from the same headers the digest already
reads: a Re:/Fwd: subject or a known contact needs a reply, mailfind's own hint
words mark the receipts and tickets, and bulk words or a no-reply sender address
mark the newsletters. With ``VOXA_SIMULATE_ACTIONS`` on, or with no mail account
configured, nothing connects at all.
"""

from __future__ import annotations

import logging
import re

from voxa.agent import mailfind, mailread
from voxa.agent.mailread import _REPLY_SUBJECT, Inbox, Message, _known_contact, _subject_core
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger("voxa.agent.tools.mailtriage")

SIMULATED_TRIAGE = "Mail triage is simulated: your inbox is not being opened."

# The triage categories of the unread mail, in the order they are spoken.
CATEGORIES = ("reply-needed", "receipts", "tickets", "newsletters", "other")

# The values of the tool's "detail" argument that switch the category counts on.
_DETAIL_ON = frozenset({"1", "yes", "true", "on"})

# The bulk/newsletter look: subject words, or a sender whose address local part
# is a no-reply/marketing mailbox. Word lists only - no network, no model.
_NEWSLETTER_SUBJECT = re.compile(
    r"\b(?:newsletter|digest|edition|bulletin|round-?up|news(?:letter)?s?|unsubscribe|"
    r"subscribe|issue\s+\d+|weekly|monthly|daily|announcements?)\b",
    re.IGNORECASE,
)
_NEWSLETTER_LOCALPART = re.compile(
    r"^(?:news(?:letter)?s?|no-?reply|marketing|updates?|digest|press|media|bulk|bulletin)\b",
    re.IGNORECASE,
)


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


def classify(message: Message, contacts: dict[str, str]) -> str:
    """The one triage category for one unread message; the first rule that matches wins.

    A known contact or a subject that is already a reply means a person is
    answering or waiting on the user: reply-needed. Receipt and ticket words use
    mailfind's own hints, so the vocabulary matches ``mail_find``. Bulk or
    newsletter words in the subject, or a no-reply/marketing sender address, are
    newsletters. Everything else is other. Header-level only: no body is read.
    """
    if _known_contact(message, contacts) or _REPLY_SUBJECT.match(_subject_core(message.subject)):
        return "reply-needed"
    text = f"{message.sender} {message.address} {message.subject}"
    if mailfind.subject_hint("receipt", text):
        return "receipts"
    if mailfind.subject_hint("ticket", text):
        return "tickets"
    localpart = message.address.split("@", 1)[0] if "@" in message.address else ""
    if _NEWSLETTER_SUBJECT.search(message.subject) or _NEWSLETTER_LOCALPART.match(localpart):
        return "newsletters"
    return "other"


def categories(inbox: Inbox, contacts: dict[str, str]) -> dict[str, int]:
    """The per-category unread counts: how many of the unread messages land in
    each triage category, every category of ``CATEGORIES`` present. The counts
    cover the headers ``mailread.unread`` fetched (at most ``mailread.MAX_MESSAGES``
    of them); ``inbox.count`` is the whole unread total."""
    counts = {category: 0 for category in CATEGORIES}
    for message in inbox.messages:
        counts[classify(message, contacts)] += 1
    return counts


def _spoken_count(category: str, count: int) -> str:
    """One category's spoken count, singular for one."""
    if category == "reply-needed":
        return "1 needs a reply" if count == 1 else f"{count} need a reply"
    if category == "receipts":
        return "1 is a receipt" if count == 1 else f"{count} are receipts"
    if category == "tickets":
        return "1 is a ticket" if count == 1 else f"{count} are tickets"
    if category == "newsletters":
        return "1 is a newsletter" if count == 1 else f"{count} are newsletters"
    return "1 other email" if count == 1 else f"{count} other emails"


def spoken_categories(inbox: Inbox, contacts: dict[str, str]) -> str:
    """One concise sentence: the per-category unread counts in ``CATEGORIES``
    order. An inbox with nothing to classify says nothing (""): the tool then
    never tacks a category line onto "You have no unread emails."."""
    counts = categories(inbox, contacts)
    parts = [_spoken_count(category, counts[category]) for category in CATEGORIES if counts[category]]
    if not parts:
        return ""
    return "By category: " + _spoken(parts) + "."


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
        if (args.get("detail") or "").casefold() in _DETAIL_ON:
            spoken = spoken_categories(inbox, settings.contacts)
            if spoken:
                speech = f"{speech} {spoken}"
        return ToolResult.success(speech, detail=f"{inbox.count} unread in the last {inbox.days:g} days")
    finally:
        mailread.close(client)


def mailtriage_tools() -> list[Tool]:
    return [
        Tool(
            name="mail_triage",
            description=(
                "Triage the inbox by voice: count the unread mail, name the most "
                "important senders and read back what needs attention; with "
                "detail, add the per-category unread counts (reply-needed, "
                "receipts, tickets, newsletters, other)."
            ),
            parameters={
                "detail": "yes to also say the per-category unread counts",
            },
            risk=RiskLevel.READ_ONLY,
            handler=mail_triage,
        ),
    ]