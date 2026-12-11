"""Tracking numbers from the inbox into the orders ledger (#52 / #62 remainder).

"File the tracking numbers in my inbox": scan the newest messages of the
configured account, keep the messages whose body carries a tracking token, and
hand each one back so the tool layer can file it on the orders ledger with the
message's own date and sender.

Strictly read-only, like receiptsmail and mailfind: INBOX is selected with
``readonly=True`` and every read uses ``BODY.PEEK``, so nothing is sent,
deleted, moved or marked seen. This module never connects anywhere itself -
``scan_tracking`` walks a client that ``mailread.connect`` already logged in.
It never raises out of the scan: a message that cannot be read is counted as
skipped and the run keeps going. Tickets and confirmation codes stay out of
this slice - no filing destination exists for them yet - and no unsubscribe
link is ever fetched, so no HTTP traffic is made.
"""

from __future__ import annotations

import imaplib
import logging
from dataclasses import dataclass
from datetime import date
from email import message_from_bytes, policy

from voxa.agent import orders
from voxa.agent.mailfind import extract
from voxa.agent.mailread import (
    _BODY_FETCH,
    MAX_MESSAGES,
    _fetch,
    _header,
    _plain_text,
    _search,
)

log = logging.getLogger(__name__)

__all__ = [
    "Finding",
    "Found",
    "scan_tracking",
    "spoken_none",
]


@dataclass(frozen=True, slots=True)
class Finding:
    """One tracking email: the message's own day, its tracking token and the
    carrier orders' own shapes name for that token ("" when none fits), plus
    the sender and subject the token came from."""

    day: date
    token: str
    carrier: str
    sender: str
    subject: str


@dataclass(frozen=True, slots=True)
class Found:
    """What one scan did: the findings (newest first) and how many scanned
    messages could not be read or carried no tracking token."""

    findings: tuple[Finding, ...] = ()
    skipped: int = 0

    @property
    def count(self) -> int:
        return len(self.findings)


def _carrier_of(token: str) -> str:
    """The carrier orders' own shapes name for the token, "" when none fits."""
    found = orders.parse_tracking_numbers(token)
    return found[0][0] if found else ""


def scan_tracking(client: object, limit: int = MAX_MESSAGES) -> Found:
    """Scan the newest messages and pick the tracking numbers to file.

    Read-only: ``readonly=True`` and ``BODY.PEEK`` leave the server untouched.
    A message is kept when its body carries a tracking token (mailfind's
    ``extract`` for "tracking": a 10-22 character token with at least one
    digit, on a line with a shipment word or carrier name); only the first
    token of a message is filed. The carrier is the one orders' shapes name
    for that token. Messages whose body cannot be read or carries no token are
    counted as skipped; client errors are counted the same way and never
    raised, and earlier findings stay recorded. At most ``limit`` findings
    come back per call, newest first.
    """
    if client is None:
        return Found()
    try:
        if client.select("INBOX", readonly=True)[0] != "OK":  # type: ignore[attr-defined]
            return Found()
        numbers = _search(client, "ALL")
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: tracking scan failed: %s", exc)
        return Found()
    if len(numbers) > MAX_MESSAGES:
        numbers = numbers[-MAX_MESSAGES:]  # the newest messages in the mailbox
    findings: list[Finding] = []
    skipped = 0
    for number in reversed(numbers):
        if len(findings) >= limit:
            break
        try:
            message = _header(client, number)
            raw = _fetch(client, number, _BODY_FETCH)
            if not raw:
                skipped += 1
                continue
            record = message_from_bytes(raw, policy=policy.default)
            tokens = extract(f"{message.subject}\n{_plain_text(record)}", "tracking")
            if not tokens:
                skipped += 1
                continue
            token = tokens[0]
            findings.append(
                Finding(
                    day=message.when.date() if message.when is not None else date.today(),
                    token=token,
                    carrier=_carrier_of(token),
                    sender=message.sender,
                    subject=message.subject,
                )
            )
        except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
            log.info("mail: scanning tracking %s failed: %s", number, exc)
            skipped += 1
            continue
    return Found(findings=tuple(findings), skipped=skipped)


def spoken_none() -> str:
    return "No tracking numbers to file from your inbox."