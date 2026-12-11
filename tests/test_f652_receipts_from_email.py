"""Receipts from the inbox go into the spending ledger (#56 / #62 remainder).

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account: the scan selects INBOX
with ``readonly=True`` and reads every message with ``BODY.PEEK``, nothing is
deleted, moved, sent or marked seen, and no unsubscribe link is ever fetched.
The existing mail and receipts tests are untouched; this file only adds to them.
"""

import imaplib
from datetime import date

from voxa.agent import expenses, mailread, receiptsmail
from voxa.agent.tools import default_registry
from voxa.agent.tools.receipts import SIMULATED_FILE
from voxa.config import ConfigStore, Settings

CONFIGURED = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
CONFIGURED_WITH_CONTACT = Settings(
    mail_host="imap.example.org",
    mail_user="me",
    mail_password="hunter2",
    contacts={"Sam": "sam@example.com"},
)
BLANK = Settings()

SAM = "sam@example.com"


def _raw(sender: str, subject: str, when: str = "", body: str = "") -> bytes:
    head = f"From: {sender}\r\nSubject: {subject}\r\n"
    if when:
        head += f"Date: {when}\r\n"
    head += "Content-Type: text/plain; charset=utf-8\r\n\r\n"
    return (head + body).encode()


def _header_bytes(raw: bytes) -> bytes:
    head = raw.split(b"\r\n\r\n", 1)[0]
    kept = [line for line in head.split(b"\r\n") if line.split(b":", 1)[0] in {b"From", b"Subject", b"Date"}]
    return b"\r\n".join(kept) + b"\r\n"


class FakeMailbox:
    """Answers like imaplib: (status, data) with RFC 2252 literals in the fetch pairs.

    ``fetch_error`` names the messages whose fetch raises, so a mid-run client
    error can be pinned without a server. The fake has no store, append, expunge
    or copy methods: if the scan reached for one, a test would fail with an
    AttributeError.
    """

    def __init__(self, messages: dict[int, bytes], fetch_error: set[int] | None = None) -> None:
        self.messages = messages
        self.fetch_error = fetch_error or set()
        self.select_calls: list[tuple[str, bool]] = []
        self.queries: list[str] = []

    def select(self, mailbox: str, readonly: bool = False):
        self.select_calls.append((mailbox, readonly))
        return ("OK", b"5")

    def search(self, criterion: str):
        return ("OK", [" ".join(str(number) for number in self.messages).encode()])

    def fetch(self, number: int, query: str):
        self.queries.append(query)
        if number in self.fetch_error:
            raise imaplib.IMAP4.error("fetch refused")
        raw = self.messages.get(number)
        if raw is None:
            return ("BAD", None)
        body = raw if query == "(BODY.PEEK[])" else _header_bytes(raw)
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])


def _receipt_mailbox() -> FakeMailbox:
    """Two receipt candidates (one with one amount, one with none), one ordinary
    message, and one receipt-shaped message from a known contact."""
    return FakeMailbox(
        {
            1: _raw(
                "Best Buy <receipts@bestbuy.com>",
                "Your receipt from Best Buy",
                "Mon, 07 Dec 2026 09:00:00 +0000",
                "Thanks for your order. Receipt total: $42.10.",
            ),
            2: _raw(
                "Sam <sam@example.com>",
                "Receipt for lunch",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "Here is the receipt: $15.00 for lunch.",
            ),
            3: _raw(
                "Uber <trips@uber.com>",
                "Receipt for your trip",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Thanks for riding with us.",
            ),
            4: _raw(
                "Alex <alex@example.com>",
                "Thursday works",
                "Thu, 10 Dec 2026 09:00:00 +0000",
                "See you then.",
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


def _ledger_store(monkeypatch) -> dict[str, str]:
    store = {"content": ""}
    monkeypatch.setattr("voxa.agent.tools.receipts._read", lambda: store["content"])
    monkeypatch.setattr(
        "voxa.agent.tools.receipts._write",
        lambda content: store.__setitem__("content", content),
    )
    return store


# --- the IMAP-thin scan ---


def test_file_receipts_files_the_candidate_with_its_amount_date_and_sender() -> None:
    filed = receiptsmail.file_receipts(_receipt_mailbox(), {"Sam": SAM})
    assert filed.count == 1
    assert filed.total == 42.10
    filing = filed.filings[0]
    assert filing.day == date(2026, 12, 7)
    assert filing.amount == 42.10
    assert filing.what == "Best Buy"
    assert filing.sender == "Best Buy"
    assert filing.subject == "Your receipt from Best Buy"


def test_a_candidate_without_an_amount_is_skipped_and_counted() -> None:
    filed = receiptsmail.file_receipts(_receipt_mailbox(), {"Sam": SAM})
    assert filed.skipped == 1
    assert [filing.what for filing in filed.filings] == ["Best Buy"]


def test_a_known_contact_is_never_filed() -> None:
    filed = receiptsmail.file_receipts(_receipt_mailbox(), {"Sam": SAM})
    assert [filing.what for filing in filed.filings] == ["Best Buy"]


def test_the_contact_exclusion_is_what_blocks_the_contact_message() -> None:
    # with no contact, Sam's receipt-shaped message with an amount is a candidate
    # like any other: the exclusion above is what keeps it out.
    filed = receiptsmail.file_receipts(_receipt_mailbox(), {})
    assert [filing.what for filing in filed.filings] == ["Sam", "Best Buy"]


def test_an_ordinary_message_is_neither_filed_nor_skipped() -> None:
    filed = receiptsmail.file_receipts(_receipt_mailbox(), {"Sam": SAM})
    # four messages: one filed, one skipped (no amount), one contact-excluded,
    # one not a receipt candidate at all - only the first two are counted.
    assert filed.count == 1
    assert filed.skipped == 1


def test_the_scan_selects_readonly_and_reads_with_body_peek() -> None:
    mailbox = _receipt_mailbox()
    receiptsmail.file_receipts(mailbox, {"Sam": SAM})
    assert mailbox.select_calls and all(name == "INBOX" and readonly for name, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)


def test_a_client_error_mid_run_leaves_earlier_filings_recorded() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw(
                "Uber <trips@uber.com>",
                "Receipt for your trip",
                "Mon, 07 Dec 2026 09:00:00 +0000",
                "Thanks for riding with us.",
            ),
            2: _raw(
                "Best Buy <receipts@bestbuy.com>",
                "Your receipt",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "Receipt total: $42.10.",
            ),
        },
        fetch_error={1},
    )
    # scanning newest first: 2 is filed, then 1 refuses - the error is counted,
    # the earlier filing stays recorded, and the scan never raises.
    filed = receiptsmail.file_receipts(mailbox, {})
    assert filed.count == 1
    assert filed.filings[0].what == "Best Buy"
    assert filed.skipped == 1


def test_a_message_without_a_date_is_filed_under_today() -> None:
    mailbox = FakeMailbox(
        {1: _raw("Best Buy <receipts@bestbuy.com>", "Your receipt", "", "Receipt total: $42.10.")}
    )
    filed = receiptsmail.file_receipts(mailbox, {})
    assert filed.filings[0].day == date.today()


def test_only_the_first_amount_of_a_message_is_filed() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw(
                "Best Buy <receipts@bestbuy.com>",
                "Your receipt",
                "Mon, 07 Dec 2026 09:00:00 +0000",
                "Receipt total: $42.10. Shipping was $5.99.",
            )
        }
    )
    filed = receiptsmail.file_receipts(mailbox, {})
    assert filed.count == 1
    assert filed.total == 42.10


def test_a_thousands_separator_amount_is_filed() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw(
                "Best Buy <receipts@bestbuy.com>",
                "Your receipt",
                "Mon, 07 Dec 2026 09:00:00 +0000",
                "Receipt total: $1,234.56.",
            )
        }
    )
    filed = receiptsmail.file_receipts(mailbox, {})
    assert filed.total == 1234.56


def test_without_a_client_nothing_is_filed() -> None:
    assert receiptsmail.file_receipts(None, {}) == receiptsmail.Filed()


def test_spoken_forms_give_the_count_and_the_total() -> None:
    assert receiptsmail.spoken_none() == "No receipts to file from your inbox."
    assert receiptsmail.spoken_filed(1, 42.10) == "Filed 1 receipt, 42 dollars and 10 cents."
    assert receiptsmail.spoken_filed(3, 57.10) == "Filed 3 receipts, 57 dollars and 10 cents."


# --- the tool ---


def test_receipts_from_email_is_registered_reversible() -> None:
    registry = default_registry()
    assert "receipts_from_email" in registry.names()
    assert int(registry.get("receipts_from_email").risk) == 1


def test_the_handler_files_each_amount_under_the_fixed_tag(monkeypatch) -> None:
    use_settings(monkeypatch, CONFIGURED_WITH_CONTACT)
    monkeypatch.setattr(mailread, "client_factory", _receipt_mailbox)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("receipts_from_email", {})
    assert result.ok
    assert result.speech == receiptsmail.spoken_filed(1, 42.10)
    assert expenses.entries(store["content"]) == [(date(2026, 12, 7), 42.10, "other", "Best Buy")]
    # the fixed tag lets the whole batch be filtered: tagged() finds exactly it
    assert expenses.tagged(store["content"], receiptsmail.RECEIPT_TAG) == [
        (date(2026, 12, 7), 42.10, "other", "Best Buy")
    ]


def test_nothing_to_file_speaks_the_none_line_and_writes_nothing(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {1: _raw("Alex <alex@example.com>", "Thursday works", "Thu, 10 Dec 2026 09:00:00 +0000", "See you then.")}
        ),
    )
    store = _ledger_store(monkeypatch)
    result = default_registry().call("receipts_from_email", {})
    assert result.ok
    assert result.speech == receiptsmail.spoken_none()
    assert store["content"] == ""


def test_without_an_account_it_says_the_setup_line_and_writes_nothing(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("receipts_from_email", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []
    assert store["content"] == ""


def test_simulation_never_opens_the_mailbox_or_writes(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("receipts_from_email", {})
    assert result.ok
    assert result.speech == SIMULATED_FILE
    assert seen == []
    assert store["content"] == ""


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("receipts_from_email", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]
    assert store["content"] == ""