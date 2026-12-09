"""Bulk email clean-up: newsletter unsubscribe candidates and bulk archive (#56).

The archive operation is pinned to what the configured client actually exposes.
Measured 2026-12-09 on this machine's imaplib (Python 3.14): ``store`` exists,
``move`` does not, so archiving is one STORE per message adding the custom
``\\Archive`` keyword flag (RFC 3501 keyword flags): nothing is deleted, sent,
moved or marked seen, and the flag is reversible with ``-FLAGS``. The scan reads
with ``BODY.PEEK`` so no message is marked read; the only connection is the
user's own IMAP account over TLS, already logged in by ``mailread.connect``.

Unsubscribe links are extracted verbatim - a mailto address or an https URL
exactly as the header carries it - and reported as a count; no link is ever
followed, so no HTTP traffic is made. The pure functions (``is_candidate``,
``unsubscribe_links``) work over plain strings and need no mailbox at all.
``clean`` is the IMAP-thin layer on top: it scans the newest ``MAX_MESSAGES``
messages, keeps the ones whose sender is not a known contact (mailread's own
``_known_contact``) and whose headers mark them as a newsletter, and archives at
most ``MAX_ARCHIVE_PER_CALL`` of them, newest first.
"""

from __future__ import annotations

import imaplib
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from email import message_from_bytes, policy
from email.utils import parseaddr

from voxa.agent.mailread import (
    MAX_MESSAGES,
    Message,
    _clean,
    _fetch,
    _known_contact,
    _search,
)

log = logging.getLogger(__name__)

__all__ = [
    "ARCHIVE_FLAG",
    "MAX_ARCHIVE_PER_CALL",
    "Cleanup",
    "clean",
    "is_candidate",
    "spoken_clean",
    "spoken_none",
    "unsubscribe_links",
]

# A bulk clean-up acts on at most this many messages per call, newest first.
MAX_ARCHIVE_PER_CALL = 50

# The flag STORE adds when archiving: a server-defined keyword flag (RFC 3501).
# Chosen over \Deleted, which is delete semantics, and over a folder move,
# which imaplib does not expose (no ``move``) and which would need folder
# creation plus expunge.
ARCHIVE_FLAG = "\\Archive"

# Header fields the clean-up scan asks for: the sender (for the contact
# exclusion) and the two unsubscribe headers. BODY.PEEK leaves flags alone.
_CLEAN_HEADER_FETCH = "(BODY.PEEK[HEADER.FIELDS (FROM LIST-UNSUBSCRIBE LIST-UNSUBSCRIBE-POST)])"


@dataclass(frozen=True, slots=True)
class Cleanup:
    """What one clean-up run did: the archived message numbers (newest first),
    the unsubscribe links of those messages exactly as present, and how many
    messages could not be acted on."""

    archived: tuple[int, ...] = ()
    links: tuple[str, ...] = ()
    failed: int = 0


def _usable(value: str) -> bool:
    """True when a List-Unsubscribe value is a mailto: address or an http(s): URL."""
    text = value.strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1].strip()
    lowered = text.casefold()
    return lowered.startswith("mailto:") or lowered.startswith("http://") or lowered.startswith("https://")


def is_candidate(unsubscribes: Iterable[str], has_post: bool = False) -> bool:
    """True when a message's headers mark it as a newsletter: a usable
    List-Unsubscribe (mailto: or http(s):) and/or a List-Unsubscribe-Post."""
    return any(_usable(value) for value in unsubscribes) or has_post


def unsubscribe_links(unsubscribes: Iterable[str]) -> list[str]:
    """The unsubscribe links exactly as present, in header order: brackets and
    case are kept, only surrounding whitespace is dropped."""
    return [value.strip() for value in unsubscribes if value.strip()]


def _record(client: object, number: int):
    """One message's fetched header record, or None when it cannot be read."""
    raw = _fetch(client, number, _CLEAN_HEADER_FETCH)
    if not raw:
        return None
    return message_from_bytes(raw, policy=policy.default)


def _message(record, number: int) -> Message:
    """The sender half of a fetched record, for mailread's contact exclusion."""
    name, address = parseaddr(_clean(record.get("from")))
    return Message(number=number, sender=name or address, address=address)


def clean(client: object, contacts: dict[str, str], limit: int = MAX_ARCHIVE_PER_CALL) -> Cleanup:
    """Scan the newest messages and bulk-archive the newsletter candidates.

    At most ``limit`` messages are archived per call, newest first. Each archive
    is one ``store(number, "+FLAGS", ARCHIVE_FLAG)`` on the account's existing
    connection: nothing is deleted, sent, moved or marked seen. A sender who is
    one of the people in ``contacts`` is never a candidate (mailread's
    ``_known_contact``). Client errors leave earlier acts recorded and are
    counted in ``failed``; the run never raises.
    """
    if client is None:
        return Cleanup()
    try:
        if client.select("INBOX")[0] != "OK":  # type: ignore[attr-defined]
            return Cleanup()
        numbers = _search(client, "ALL")
    except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
        log.info("mail: clean-up scan failed: %s", exc)
        return Cleanup()
    if len(numbers) > MAX_MESSAGES:
        numbers = numbers[-MAX_MESSAGES:]  # the newest messages in the mailbox
    archived: list[int] = []
    links: list[str] = []
    failed = 0
    for number in reversed(numbers):
        if len(archived) >= limit:
            break
        try:
            record = _record(client, number)
        except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
            log.info("mail: reading %s for clean-up failed: %s", number, exc)
            failed += 1
            continue  # one unreadable header does not stop the scan
        if record is None:
            continue
        # policy.default hands back None for a missing header, a list of raw
        # strings when present (measured 2026-12-09).
        values = [str(value) for value in record.get_all("list-unsubscribe") or ()]
        if not is_candidate(values, bool(record.get("list-unsubscribe-post"))):
            continue
        if _known_contact(_message(record, number), contacts):
            continue
        try:
            client.store(number, "+FLAGS", ARCHIVE_FLAG)  # type: ignore[attr-defined]
        except (imaplib.IMAP4.error, OSError, TimeoutError, ValueError) as exc:
            log.info("mail: archiving %s failed: %s", number, exc)
            failed += 1
            break  # the server refuses to archive: stop acting, report what was done
        archived.append(number)
        links.extend(unsubscribe_links(values))
    return Cleanup(archived=tuple(archived), links=tuple(links), failed=failed)


def spoken_none() -> str:
    return "No newsletter mail to clean up."


def spoken_clean(archived: int, links: int) -> str:
    """One spoken sentence: "Archived 3 newsletters, 3 unsubscribe links ready"."""
    mails = f"{archived} newsletter{'' if archived == 1 else 's'}"
    ready = f"{links} unsubscribe link{'' if links == 1 else 's'} ready"
    return f"Archived {mails}, {ready}."