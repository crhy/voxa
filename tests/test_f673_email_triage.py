"""Email triage categories: reply-needed, receipts, tickets, newsletters and
other (#56 remainder, f673).

The f645 digest and attention read-back stay exactly as they were; this file
covers only the new category classification: the pure rules over the headers
already fetched, the per-category unread counts, the spoken category line and
the tool's optional "detail" argument. Every mailbox here is a fake that
answers in imaplib's own reply shape, so the whole file runs with no network
and no mail account, and the read-only guarantees (readonly INBOX, BODY.PEEK
headers, no body download, nothing marked) are checked on the calls the fake
records.
"""

import imaplib

from voxa.agent import mailread
from voxa.agent.tools import default_registry
from voxa.agent.tools.mailtriage import (
    CATEGORIES,
    SIMULATED_TRIAGE,
    categories,
    classify,
    spoken_attention,
    spoken_categories,
    spoken_digest,
)
from voxa.config import ConfigStore, Settings

CONTACTS = {"sam": "sam@example.com"}
CONFIGURED = Settings(
    mail_host="imap.example.org",
    mail_user="me",
    mail_password="hunter2",
    contacts=CONTACTS,
)
BLANK = Settings()


def _raw(sender: str, subject: str, when: str, body: str = "") -> bytes:
    return (
        f"From: {sender}\r\nSubject: {subject}\r\nDate: {when}\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n\r\n"
        f"{body}"
    ).encode()


def _header_bytes(raw: bytes) -> bytes:
    head = raw.split(b"\r\n\r\n", 1)[0]
    kept = [line for line in head.split(b"\r\n") if line.split(b":", 1)[0] in {b"From", b"Subject", b"Date"}]
    return b"\r\n".join(kept) + b"\r\n"


class FakeMailbox:
    """Answers like imaplib: (status, data) with RFC 2252 literals in the fetch pairs."""

    def __init__(self, messages: dict[int, bytes]) -> None:
        self.messages = messages
        self.select_calls: list[tuple[str, bool]] = []
        self.queries: list[str] = []

    def select(self, mailbox: str, readonly: bool = False):
        self.select_calls.append((mailbox, readonly))
        return ("OK", b"3")

    def search(self, criterion: str):
        return ("OK", [" ".join(str(number) for number in self.messages).encode()])

    def fetch(self, number: int, query: str):
        self.queries.append(query)
        raw = self.messages.get(number)
        if raw is None:
            return ("BAD", None)
        body = raw if query == "(BODY.PEEK[])" else _header_bytes(raw)
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])


def _mixed_mailbox() -> FakeMailbox:
    """Six unread: a known contact, a stranger's reply, an invoice, a flight
    booking from a no-reply address, a newsletter and one ordinary message."""
    return FakeMailbox(
        {
            1: _raw(
                "Sam <sam@example.com>",
                "Thursday works",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "See you then. The door code is banana42.",
            ),
            2: _raw(
                "Dana <dana@example.com>",
                "Re: Party plans",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Bring your own punch bowl.",
            ),
            3: _raw(
                "Acme Receipts <billing@acme.co.uk>",
                "Invoice 9912 due",
                "Thu, 10 Dec 2026 09:00:00 +0000",
                "Thanks for your order. Receipt total: $42.10.",
            ),
            4: _raw(
                "SkyTools <no-reply@skytools.example>",
                "Flight booking",
                "Fri, 11 Dec 2026 09:00:00 +0000",
                "Confirmation code AB12CD34.",
            ),
            5: _raw(
                "TechPress <news@techpress.example>",
                "This week's edition",
                "Sat, 12 Dec 2026 09:00:00 +0000",
                "The weekly newsletter roundup.",
            ),
            6: _raw(
                "Alex <alex@gmail.com>",
                "Party plans",
                "Sun, 13 Dec 2026 09:00:00 +0000",
                "Where and when?",
            ),
        }
    )


def use_settings(monkeypatch, settings: Settings = CONFIGURED) -> None:
    monkeypatch.setattr(ConfigStore, "load", lambda self, **_kwargs: settings)


def refusing_connection(monkeypatch) -> list[str]:
    """Replace imaplib's only entry point with a recorder that refuses to connect."""
    seen: list[str] = []

    class Refusing:
        def __init__(self, host: str = "", timeout=None) -> None:
            seen.append(host)
            raise OSError("connection refused")

    monkeypatch.setattr(imaplib, "IMAP4_SSL", Refusing)
    return seen


# --- the pure rules ---


def test_each_unread_message_lands_in_its_category() -> None:
    inbox = mailread.unread(_mixed_mailbox())
    assert inbox is not None
    assert [classify(message, CONTACTS) for message in inbox.messages] == [
        "reply-needed",  # Sam is a known contact
        "reply-needed",  # a Re: subject is a reply, known contact or not
        "receipts",  # invoice/receipt words, mailfind's own vocabulary
        "tickets",  # a booking word beats the bulk sender address
        "newsletters",  # a newsletter subject word
        "other",  # nothing stands out on an ordinary message
    ]


def test_a_reply_subject_needs_a_reply_even_from_a_stranger() -> None:
    message = mailread.Message(number=1, sender="Dana", address="dana@example.com", subject="Re: Party plans")
    assert classify(message, {}) == "reply-needed"


def test_ticket_words_win_over_a_bulk_sender_address() -> None:
    message = mailread.Message(number=1, sender="SkyTools", address="no-reply@skytools.example", subject="Flight booking")
    assert classify(message, {}) == "tickets"


def test_classify_without_contacts_falls_through_to_the_word_rules() -> None:
    message = mailread.Message(number=1, sender="Sam", address="sam@example.com", subject="Thursday works")
    assert classify(message, {}) == "other"


# --- the per-category counts ---


def test_categories_counts_the_unread_mail_per_category() -> None:
    inbox = mailread.unread(_mixed_mailbox())
    assert inbox is not None
    counts = categories(inbox, CONTACTS)
    assert set(counts) == set(CATEGORIES)
    assert counts == {"reply-needed": 2, "receipts": 1, "tickets": 1, "newsletters": 1, "other": 1}


def test_categories_of_an_empty_inbox_are_all_zero() -> None:
    inbox = mailread.unread(FakeMailbox({}))
    assert inbox is not None
    counts = categories(inbox, CONTACTS)
    assert set(counts) == set(CATEGORIES)
    assert not any(counts.values())
    assert spoken_categories(inbox, CONTACTS) == ""


def test_spoken_categories_says_the_counts_in_order() -> None:
    inbox = mailread.unread(_mixed_mailbox())
    assert inbox is not None
    assert spoken_categories(inbox, CONTACTS) == (
        "By category: 2 need a reply, 1 is a receipt, 1 is a ticket, "
        "1 is a newsletter and 1 other email."
    )


# --- the tool ---


def test_mail_triage_stays_the_single_read_only_registry_entry() -> None:
    registry = default_registry()
    names = list(registry.names())
    assert names.count("mail_triage") == 1
    assert {"mail_read", "mail_summary", "mail_find", "mail_clean"} <= set(names)
    assert int(registry.get("mail_triage").risk) == 0


def test_mail_triage_with_detail_appends_the_category_counts(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: _mixed_mailbox())
    result = default_registry().call("mail_triage", {"detail": "yes"})
    inbox = mailread.unread(_mixed_mailbox())
    assert inbox is not None
    assert result.ok
    assert result.speech == (
        f"{spoken_digest(inbox, CONTACTS)} {spoken_attention(inbox, CONTACTS)} "
        f"{spoken_categories(inbox, CONTACTS)}"
    )


def test_mail_triage_without_detail_keeps_the_f645_speech(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: _mixed_mailbox())
    plain = default_registry().call("mail_triage", {})
    off = default_registry().call("mail_triage", {"detail": "no"})
    inbox = mailread.unread(_mixed_mailbox())
    assert inbox is not None
    expected = f"{spoken_digest(inbox, CONTACTS)} {spoken_attention(inbox, CONTACTS)}"
    assert plain.ok and off.ok
    assert plain.speech == expected
    assert off.speech == expected


def test_mail_triage_with_detail_on_an_empty_inbox_says_nothing_extra(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: FakeMailbox({}))
    result = default_registry().call("mail_triage", {"detail": "yes"})
    assert result.ok
    assert result.speech == "You have no unread emails. Nothing in your unread mail needs attention."


def test_mail_triage_with_detail_stays_read_only_and_header_only(monkeypatch) -> None:
    mailbox = _mixed_mailbox()
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    assert default_registry().call("mail_triage", {"detail": "yes"}).ok
    assert mailbox.select_calls and all(readonly for _, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    assert not any(query == "(BODY.PEEK[])" for query in mailbox.queries)
    # The classification adds no IMAP traffic: one header read per unread
    # message and nothing else - no body is downloaded for a category.
    assert len(mailbox.queries) == len(mailbox.messages)
    assert all(query == mailread._HEADER_FETCH for query in mailbox.queries)


def test_mail_triage_with_detail_never_reads_out_a_body(monkeypatch) -> None:
    mailbox = _mixed_mailbox()
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = default_registry().call("mail_triage", {"detail": "yes"})
    assert result.ok
    for token in ("banana42", "$42.10", "AB12CD34", "punch bowl"):
        assert token not in result.speech


def test_mail_triage_without_an_account_says_the_setup_line(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {"detail": "yes"})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {"detail": "yes"})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {"detail": "yes"})
    assert result.ok
    assert result.speech == SIMULATED_TRIAGE
    assert seen == []