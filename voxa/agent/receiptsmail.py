"""Receipts from the inbox into the spending ledger (#56 / #62 remainder).

"File the receipts in my inbox": scan the newest messages of the configured
account, keep the receipt candidates whose body carries a money amount, and
hand each one back so the tool layer can file it with the message's own date,
the sender (or subject) as the description and a fixed tag.

Strictly read-only, like mailread and mailfind: INBOX is selected with
``readonly=True`` and every read uses ``BODY.PEEK``, so nothing is sent,
deleted, moved or marked seen. This module never connects anywhere itself -
``file_receipts`` walks a client that ``mailread.connect`` already logged in.
It never raises out of the scan: a message that cannot be read is counted as
skipped and the run keeps going. Tickets and tracking numbers stay out of this
slice, and no unsubscribe link is ever fetched, so no HTTP traffic is made.
"""

from __future__ import annotations

import imaplib
import logging
from dataclasses import dataclass
from datetime import date
from email import message_from_bytes, policy

from voxa.agent.expenses import parse_amount, spoken_money
from voxa.agent.mailfind import extract, subject_hint
from voxa.agent.mailread import (
    _BODY_FETCH,
    MAX_MESSAGES,
    _fetch,
    _header,
    _known_contact,
    _plain_text,
    _search,
)

log = logging.getLogger(__name__)

__all__ = [
    "RECEIPT_TAG",
    "Filing",
    "Filed",
    "file_receipts",
    "spoken_filed",
    "spoken_none",
]

# The fixed tag every filing carries: the ledger line ends "| trip:receipts",
# so the whole batch can be filtered (expenses.tagged) or undone one line at a
# time ("undo the last expense").
RECEIPT_TAG = "receipts"


@dataclass(frozen=True, slots=True)
class Filing:
    """One receipt to file: the message's own day, the amount, the ledger label
    (the sender, or the subject when the sender is empty) and the message it came
    from."""

    day: date
    amount: float
    what: str
    sender: str
    subject: str


@dataclass(frozen=True, slots=True)
class Filed:
    """What one scan did: the filings (newest first), how many receipt candidates
    carried no readable amount or could not be read, and the counts spoken back."""

    filings: tuple[Filing, ...] = ()
    skipped: int = 0

    @property
    def count(self) -> int:
        return len(self.filings)

    @property
    def total(self) -> float:
        return round(sum(filing.amount for filing in self.filings), 2)


def file_receipts(client: object, contacts: dict[str, str], limit: int = MAX_MESSAGES) -> Filed:
    """Scan the newest messages and pick the receipts to file.

    Read-only: ``readonly=True`` and ``BODY.PEEK`` leave the server untouched. A
    message is a candidate when its sender or subject carries a receipt hint word
    (mailfind's ``subject_hint``) and its body carries a money amount on a hint
    line (mailfind's ``extract``); a sender who is one of the people in
    ``contacts`` is never filed (mailread's ``_known_contact``). Only the first
    amount of a message is filed. Client errors are counted as skipped and never
    raised; earlier filings stay recorded. At most ``limit`` filings come back
    per call, newest first.
    """
    if client is None:
        return Filed()
    try:
        if client.select("INBOX", readonly=True)[0] != "OK":  # type: ignore[attr-defined]
            return Filed()
        numbers = _search(client, "ALL")
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: receipt filing scan failed: %s", exc)
        return Filed()
    if len(numbers) > MAX_MESSAGES:
        numbers = numbers[-MAX_MESSAGES:]  # the newest messages in the mailbox
    filings: list[Filing] = []
    skipped = 0
    for number in reversed(numbers):
        if len(filings) >= limit:
            break
        try:
            message = _header(client, number)
            if not (
                subject_hint("receipt", message.sender)
                or subject_hint("receipt", message.subject)
            ):
                continue
            if _known_contact(message, contacts):
                continue
            raw = _fetch(client, number, _BODY_FETCH)
            if not raw:
                skipped += 1
                continue
            record = message_from_bytes(raw, policy=policy.default)
            amounts = extract(f"{message.subject}\n{_plain_text(record)}", "receipt")
            if not amounts:
                skipped += 1
                continue
            amount = parse_amount(amounts[0].replace(",", ""))
            if amount is None:
                skipped += 1
                continue
            filings.append(
                Filing(
                    day=message.when.date() if message.when is not None else date.today(),
                    amount=amount,
                    what=message.sender or message.subject,
                    sender=message.sender,
                    subject=message.subject,
                )
            )
        except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
            log.info("mail: filing receipt %s failed: %s", number, exc)
            skipped += 1
            continue
    return Filed(filings=tuple(filings), skipped=skipped)


def spoken_none() -> str:
    return "No receipts to file from your inbox."


def spoken_filed(count: int, total: float) -> str:
    """One spoken sentence: "Filed 2 receipts, 57 dollars and 10 cents"."""
    receipts = f"{count} receipt{'' if count == 1 else 's'}"
    return f"Filed {receipts}, {spoken_money(total)}."