"""Sort the unread inbox into needs-reply, receipts-tickets, newsletters and noise
(#56 remainder: email triage).

Strictly read-only and header-only: triage walks the ``Inbox`` that
``mailread.unread`` already fetched (BODY.PEEK headers), reuses mailread's own
``score``/``importance``/``_known_contact`` logic and mailfind's receipt, ticket
and tracking hints, and never fetches a body, sends, deletes, moves or marks
anything. The digest is rule-built - unread count, per-category counts and the
top items by the existing score - so it is deterministic and needs no model;
AI summarisation is a later slice.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from voxa.agent import mailfind, mailread
from voxa.agent.mailread import (
    _REPLY_SUBJECT,
    Inbox,
    Message,
    _known_contact,
    _subject_core,
)

log = logging.getLogger(__name__)

__all__ = [
    "CATEGORIES",
    "NEEDS_REPLY",
    "NEWSLETTERS",
    "NOISE",
    "RECEIPTS_TICKETS",
    "Digest",
    "classify",
    "spoken_digest",
    "triage",
]

NEEDS_REPLY = "needs-reply"
RECEIPTS_TICKETS = "receipts-tickets"
NEWSLETTERS = "newsletters"
NOISE = "noise"
CATEGORIES = (NEEDS_REPLY, RECEIPTS_TICKETS, NEWSLETTERS, NOISE)

# The bulk/newsletter look: subject words, or a sender whose address is a
# no-reply/marketing mailbox. Word lists only - no network, no model.
_NEWSLETTER_SUBJECT = re.compile(
    r"\b(?:newsletter|digest|edition|bulletin|round-?up|news(?:letter)?s?|unsubscribe|"
    r"subscribe|issue\s+\d+|weekly|monthly|daily|announcements?)\b",
    re.IGNORECASE,
)
_NEWSLETTER_LOCALPART = re.compile(
    r"^(?:news(?:letter)?s?|no-?reply|marketing|updates?|digest|press|media|bulk|bulletin)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Digest:
    """The triage result: how much unread mail there is, which category each
    message lands in, and the top items by the existing score. ``top`` carries
    header-only Messages (sender, subject, date) - never a body."""

    unread: int = 0
    needs_reply: tuple[Message, ...] = ()
    receipts_tickets: tuple[Message, ...] = ()
    newsletters: tuple[Message, ...] = ()
    noise: tuple[Message, ...] = ()
    top: tuple[Message, ...] = ()


def classify(message: Message, contacts: dict[str, str]) -> str:
    """One category for one unread message; the first rule that matches wins.

    A known contact or a subject that is already a reply means a person is
    talking to the user: needs-reply. Receipt, ticket and tracking words use
    mailfind's own hints, so the vocabulary matches ``mail_find``. Bulk words or
    a no-reply/marketing sender address are a newsletter. Everything else is
    noise.
    """
    if _known_contact(message, contacts) or _REPLY_SUBJECT.match(_subject_core(message.subject)):
        return NEEDS_REPLY
    text = f"{message.sender} {message.address} {message.subject}"
    if any(mailfind.subject_hint(kind, text) for kind in mailfind.KINDS):
        return RECEIPTS_TICKETS
    if _NEWSLETTER_SUBJECT.search(message.subject) or _is_bulk_address(message.address):
        return NEWSLETTERS
    return NOISE


def _is_bulk_address(address: str) -> bool:
    localpart = address.split("@", 1)[0].strip() if "@" in address else ""
    return bool(localpart and _NEWSLETTER_LOCALPART.match(localpart))


def triage(inbox: Inbox | None, contacts: dict[str, str]) -> Digest:
    """Bucket every unread message and pick the top items by the existing score.

    Read-only: this walks the headers ``mailread.unread`` already fetched. An
    unread Inbox or None becomes an empty digest.
    """
    if inbox is None:
        return Digest()
    messages = list(inbox.messages)
    buckets: dict[str, list[Message]] = {category: [] for category in CATEGORIES}
    for message in messages:
        buckets[classify(message, contacts)].append(message)
    ranked = [
        message
        for message in mailread.importance(messages, contacts)
        if mailread.score(message, contacts) > 0
    ]
    return Digest(
        unread=inbox.count,
        needs_reply=tuple(buckets[NEEDS_REPLY]),
        receipts_tickets=tuple(buckets[RECEIPTS_TICKETS]),
        newsletters=tuple(buckets[NEWSLETTERS]),
        noise=tuple(buckets[NOISE]),
        top=tuple(ranked[: mailread.SPOKEN_IMPORTANT]),
    )


def spoken_digest(digest: Digest) -> str:
    """The spoken digest: unread count, per-category counts and the top items by
    score, subject-level text only. An empty inbox says there is no unread mail."""
    if digest.unread <= 0:
        return mailread.spoken_none()
    parts: list[str] = []
    count = len(digest.needs_reply)
    if count:
        parts.append(f"{count} need a reply" if count != 1 else "1 needs a reply")
    count = len(digest.receipts_tickets)
    if count:
        parts.append(f"{count} are receipts or tickets" if count != 1 else "1 is a receipt or ticket")
    count = len(digest.newsletters)
    if count:
        parts.append(f"{count} are newsletters" if count != 1 else "1 is a newsletter")
    count = len(digest.noise)
    if count:
        parts.append(f"{count} other emails" if count != 1 else "1 other email")
    head = f"You have {digest.unread} unread email{'' if digest.unread == 1 else 's'}."
    line = f"{head} {', '.join(parts)}."
    if digest.top:
        line = f"{line} {mailread.spoken_important(digest.top)}"
    return line