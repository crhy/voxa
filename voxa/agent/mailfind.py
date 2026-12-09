"""Find receipts, tickets and tracking numbers in the inbox by voice (#56).

Strictly read-only, like mailread: INBOX is selected with ``readonly=True`` and
every read uses ``BODY.PEEK``, so nothing is sent, deleted, moved or marked.
This module never connects anywhere itself - ``find`` walks a client that
``mailread.connect`` already logged in, which is always the user's own IMAP
account over TLS.

The pure functions (``subject_hint``, ``extract``) work over plain strings and
need no mailbox at all. ``find`` is the IMAP-thin layer on top: it scans the
newest ``MAX_MESSAGES`` candidates, keeps the messages whose sender or subject
carries a hint word for the kind, and speaks at most ``SPOKEN_ROWS`` of them.
"""

from __future__ import annotations

import imaplib
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from email import message_from_bytes, policy

from voxa.agent.mailread import (
    _BODY_FETCH,
    MAX_MESSAGES,
    _clean,
    _fetch,
    _header,
    _matches,
    _plain_text,
    _search,
)

log = logging.getLogger(__name__)

__all__ = [
    "KINDS",
    "SPOKEN_ROWS",
    "Match",
    "extract",
    "find",
    "subject_hint",
    "spoken_none",
    "spoken_row",
    "spoken_too_many",
]

KINDS = ("receipt", "ticket", "tracking")

# A spoken answer stays a handful of rows, like mailread's SPOKEN_SENDERS.
SPOKEN_ROWS = 3

# The words that mark a message as being about each kind. They overlap on
# purpose (a "booking confirmation" is both a ticket and a receipt); that is
# fine - every kind a message plausibly belongs to is offered. Stemmed words
# may safely grow a \w* suffix ("parcel" also matches "parcels").
_HINT_WORDS = {
    "receipt": r"receipt|invoice|order|shipping|payment|confirmation|paid|billed|refund",
    "ticket": r"ticket|confirmation|booking|reservation|pass",
    "tracking": r"shipment|delivery|tracking|carrier|parcel|courier",
}
# Carrier names must match exactly: with the \w* suffix "ups" would match
# "upside" and "upshot". Exact words never get the suffix.
_HINT_EXACT = {
    "tracking": r"fedex|dhl|usps|ups|royal mail",
}


def _hint_regex(kind: str) -> re.Pattern[str]:
    """One case-insensitive hint regex per kind: stemmed words may grow a
    suffix, exact carrier names never do."""
    branches = []
    words = _HINT_WORDS.get(kind)
    if words:
        branches.append(rf"\b(?:{words})\w*\b")
    exact = _HINT_EXACT.get(kind)
    if exact:
        branches.append(rf"\b(?:{exact})\b")
    return re.compile("|".join(branches), re.IGNORECASE)


_HINTS = {kind: _hint_regex(kind) for kind in _HINT_WORDS.keys() | _HINT_EXACT.keys()}

# The detail looked for next to a hint word, per kind: a money amount for
# receipts, a confirmation-style code for tickets, a tracking-style token for
# tracking. Codes and tokens must carry at least one digit, so ordinary words
# never pass for them.
_MONEY = re.compile(r"\$\d[\d,]*(?:\.\d{2})?")
_CODE = re.compile(r"\b[A-Za-z0-9]{4,12}\b")
_TRACKING = re.compile(r"\b[A-Za-z0-9]{10,22}\b")
_PATTERNS = {"receipt": _MONEY, "ticket": _CODE, "tracking": _TRACKING}
_NEEDS_DIGIT = {"receipt": False, "ticket": True, "tracking": True}

# (singular, plural) per kind, for the spoken forms.
_LABELS = {
    "receipt": ("receipt", "receipts"),
    "ticket": ("ticket", "tickets"),
    "tracking": ("tracking number", "tracking numbers"),
}


@dataclass(frozen=True, slots=True)
class Match:
    """One found message: when it arrived, who sent it, its subject and the
    detail extracted from its body (an amount, a code or a tracking number,
    or "" when the body carries none)."""

    when: datetime | None = None
    sender: str = ""
    subject: str = ""
    detail: str = ""


def subject_hint(kind: str, subject: str) -> bool:
    """True when ``subject`` carries a hint word for ``kind``."""
    hint = _HINTS.get(kind)
    return bool(hint and hint.search(subject or ""))


def extract(text: str, kind: str) -> list[str]:
    """Up to ``SPOKEN_ROWS`` details for ``kind`` from a body/subject string.

    A detail must sit on the same line as a hint word for the kind: a money
    amount (``$`` + digits) for receipts, a 4-12 character confirmation-style
    code for tickets, a 10-22 character tracking-style token for tracking.
    Codes and tokens must contain at least one digit. Pure over strings.
    """
    hint = _HINTS.get(kind)
    pattern = _PATTERNS.get(kind)
    if not text or hint is None or pattern is None:
        return []
    needs_digit = _NEEDS_DIGIT.get(kind, False)
    found: list[str] = []
    for line in text.splitlines():
        if not hint.search(line):
            continue
        for match in pattern.finditer(line):
            token = match.group(0)
            if needs_digit and not any(character.isdigit() for character in token):
                continue
            if token not in found:
                found.append(token)
            if len(found) >= SPOKEN_ROWS:
                return found
    return found


def find(client: object, kind: str, who: str = "") -> tuple[list[Match], int]:
    """The newest matches for ``kind`` in INBOX, newest first, and the total.

    At most ``SPOKEN_ROWS`` rows come back; ``total`` counts every match so the
    caller can say there are more. When ``who`` is given, only messages from or
    about that person or subject are kept (mailread's ``_matches``). Read-only:
    ``readonly=True`` and ``BODY.PEEK`` leave the server untouched.
    """
    if client is None or kind not in KINDS:
        return [], 0
    wanted = _clean(who)
    hint = _HINTS[kind]
    try:
        if client.select("INBOX", readonly=True)[0] != "OK":  # type: ignore[attr-defined]
            return [], 0
        numbers = _search(client, "ALL")
        if len(numbers) > MAX_MESSAGES:
            numbers = numbers[-MAX_MESSAGES:]  # the newest messages in the mailbox
        matches: list[Match] = []
        for number in reversed(numbers):
            message = _header(client, number)
            if wanted and not _matches(message, wanted):
                continue
            if not (
                hint.search(message.sender)
                or hint.search(message.address)
                or hint.search(message.subject)
            ):
                continue
            detail = ""
            raw = _fetch(client, number, _BODY_FETCH)
            if raw:
                record = message_from_bytes(raw, policy=policy.default)
                found = extract(f"{message.subject}\n{_plain_text(record)}", kind)
                detail = found[0] if found else ""
            matches.append(
                Match(when=message.when, sender=message.sender, subject=message.subject, detail=detail)
            )
        matches.sort(key=lambda match: match.when.timestamp() if match.when is not None else 0.0, reverse=True)
        return matches[:SPOKEN_ROWS], len(matches)
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: finding %s failed: %s", kind, exc)
        return [], 0


def spoken_none(kind: str) -> str:
    label = _LABELS.get(kind, ("item", "items"))[1]
    return f"No {label} in your inbox."


def spoken_row(kind: str, match: Match) -> str:
    """One short sentence about one match: "$42.10 from Best Buy on Tuesday"."""
    label = _LABELS.get(kind, ("item", "items"))[0]
    sender = match.sender or "someone"
    when = f" on {match.when:%A}" if match.when is not None else ""
    if match.detail:
        return f"{match.detail} from {sender}{when}."
    return f"A {label} from {sender}{when}."


def spoken_too_many(kind: str, total: int, shown: int) -> str:
    """Say there are more matches than the rows spoken."""
    label = _LABELS.get(kind, ("item", "items"))[1]
    return f"I found {total} {label}. Here are the {shown} newest."