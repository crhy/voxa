"""Finding receipts, tickets and tracking numbers in the inbox (#56).

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account. The existing mail tests are
untouched; this file only adds to them.
"""

import imaplib
from datetime import UTC, datetime

from voxa.agent import mailfind, mailread
from voxa.agent.mailfind import Match
from voxa.agent.tools import default_registry
from voxa.agent.tools.mailfind import SIMULATED_FIND
from voxa.config import ConfigStore, Settings

CONFIGURED = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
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
        return ("OK", b"5")

    def search(self, criterion: str):
        return ("OK", [" ".join(str(number) for number in self.messages).encode()])

    def fetch(self, number: int, query: str):
        self.queries.append(query)
        raw = self.messages.get(number)
        if raw is None:
            return ("BAD", None)
        body = raw if query == "(BODY.PEEK[])" else _header_bytes(raw)
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])


def _receipt_mailbox() -> FakeMailbox:
    """Five messages: four about receipts, one from Sam about nothing mail-shaped."""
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
                "Thursday works",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "See you then.",
            ),
            3: _raw(
                "Amazon <shipment@amazon.com>",
                "Your order has shipped",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Tracking number 1Z999AA10123456784 is on its way.",
            ),
            4: _raw(
                "Uber <trips@uber.com>",
                "Receipt for your trip",
                "Thu, 10 Dec 2026 09:00:00 +0000",
                "Payment of $12.50 received.",
            ),
            5: _raw(
                "Deliveroo <no-reply@deliveroo.co.uk>",
                "Your delivery receipt",
                "Fri, 11 Dec 2026 09:00:00 +0000",
                "Order 9912, $23.40 paid by card.",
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


# --- the pure functions ---


def test_subject_hint_knows_the_kind_words() -> None:
    assert mailfind.subject_hint("receipt", "Invoice 9912 due")
    assert mailfind.subject_hint("receipt", "Your order has shipped")
    assert mailfind.subject_hint("ticket", "Your booking confirmation")
    assert mailfind.subject_hint("ticket", "Pass for the concert")
    assert mailfind.subject_hint("tracking", "Shipment on the way")
    assert mailfind.subject_hint("tracking", "Delivery tomorrow")
    assert not mailfind.subject_hint("receipt", "Thursday works")
    assert not mailfind.subject_hint("ticket", "Party plans")
    assert not mailfind.subject_hint("tracking", "Invoice due")
    assert not mailfind.subject_hint("nonsense", "Receipt $5.00")


def test_extract_finds_the_amount_on_a_receipt_line() -> None:
    text = "Thanks for your order.\nYour receipt total is $42.10, paid by card."
    assert mailfind.extract(text, "receipt") == ["$42.10"]


def test_extract_finds_a_confirmation_code_for_tickets() -> None:
    text = "Your booking is confirmed. Confirmation code: AB12CD34."
    assert mailfind.extract(text, "ticket") == ["AB12CD34"]


def test_extract_finds_a_tracking_number() -> None:
    text = "Your shipment is on the way. Tracking number: 1Z999AA10123456784."
    assert mailfind.extract(text, "tracking") == ["1Z999AA10123456784"]


def test_extract_needs_a_hint_word_and_a_digit() -> None:
    # money without a hint word on its line is not a receipt detail
    assert mailfind.extract("The total is $42.10.", "receipt") == []
    # hint words alone are not a confirmation code
    assert mailfind.extract("Your confirmation is all set.", "ticket") == []
    # words without digits never pass for a tracking token
    assert mailfind.extract("Delivery is scheduled for tomorrow.", "tracking") == []
    # an unknown kind finds nothing
    assert mailfind.extract("Receipt $5.00.", "nonsense") == []


def test_extract_caps_at_three_and_dedupes() -> None:
    text = "\n".join(f"Receipt {n}: ${n}.00 paid." for n in (1, 1, 2, 3, 4))
    assert mailfind.extract(text, "receipt") == ["$1.00", "$2.00", "$3.00"]


# --- the IMAP-thin layer ---


def test_find_returns_newest_matching_rows_and_caps_at_three() -> None:
    rows, total = mailfind.find(_receipt_mailbox(), "receipt")
    assert total == 4
    assert [row.sender for row in rows] == ["Deliveroo", "Uber", "Amazon"]
    assert [row.detail for row in rows] == ["$23.40", "$12.50", ""]
    assert rows[0].subject == "Your delivery receipt"
    assert rows[0].when is not None


def test_find_skips_senders_and_subjects_that_do_not_match() -> None:
    rows, total = mailfind.find(_receipt_mailbox(), "receipt", who="Sam")
    assert (rows, total) == ([], 0)
    rows, total = mailfind.find(_receipt_mailbox(), "receipt", who="Uber")
    assert total == 1
    assert rows[0].detail == "$12.50"


def test_find_tickets_and_tracking_numbers() -> None:
    rows, total = mailfind.find(_receipt_mailbox(), "ticket")
    assert total == 0
    # "delivery receipt" carries a tracking hint word too: kinds may overlap
    rows, total = mailfind.find(_receipt_mailbox(), "tracking")
    assert total == 2
    assert [row.sender for row in rows] == ["Deliveroo", "Amazon"]
    assert rows[0].detail == ""
    assert rows[1].detail == "1Z999AA10123456784"


def test_find_leaves_the_server_read_only() -> None:
    mailbox = _receipt_mailbox()
    mailfind.find(mailbox, "receipt")
    assert mailbox.select_calls and all(readonly for _, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    assert not any("STORE" in query or query == "BODY[]" for query in mailbox.queries)


def test_find_without_a_client_or_with_an_unknown_kind() -> None:
    assert mailfind.find(None, "receipt") == ([], 0)
    assert mailfind.find(_receipt_mailbox(), "nonsense") == ([], 0)


def test_find_returns_nothing_when_the_mailbox_refuses() -> None:
    class Refusing:
        def select(self, mailbox: str, readonly: bool = False):
            return ("NO", b"no such folder")

    assert mailfind.find(Refusing(), "receipt") == ([], 0)


def test_spoken_forms_for_rows_and_counts() -> None:
    assert mailfind.spoken_none("receipt") == "No receipts in your inbox."
    assert mailfind.spoken_none("tracking") == "No tracking numbers in your inbox."
    match = Match(when=datetime(2026, 12, 11, 9, 0, tzinfo=UTC), sender="Deliveroo", subject="x", detail="$23.40")
    assert mailfind.spoken_row("receipt", match) == "$23.40 from Deliveroo on Friday."
    assert mailfind.spoken_row("ticket", Match()) == "A ticket from someone."
    assert mailfind.spoken_too_many("receipt", 4, 3) == "I found 4 receipts. Here are the 3 newest."


# --- the tool ---


def test_mail_find_is_registered_read_only() -> None:
    registry = default_registry()
    assert "mail_find" in registry.names()
    assert int(registry.get("mail_find").risk) == 0


def test_mail_find_speaks_the_rows_newest_first(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _receipt_mailbox)
    result = default_registry().call("mail_find", {})
    assert result.ok
    assert result.speech == (
        "$23.40 from Deliveroo on Friday. $12.50 from Uber on Thursday. "
        "A receipt from Amazon on Wednesday. I found 4 receipts. Here are the 3 newest."
    )


def test_kind_defaults_to_receipt(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {
                1: _raw(
                    "Best Buy <receipts@bestbuy.com>",
                    "Your receipt",
                    "Mon, 07 Dec 2026 09:00:00 +0000",
                    "Receipt total: $42.10.",
                )
            }
        ),
    )
    registry = default_registry()
    assert registry.call("mail_find", {}).speech == "$42.10 from Best Buy on Monday."
    assert registry.call("mail_find", {"kind": "receipt"}).speech == "$42.10 from Best Buy on Monday."


def test_mail_find_speaks_tracking_numbers_for_the_tracking_kind(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _receipt_mailbox)
    result = default_registry().call("mail_find", {"kind": "tracking"})
    assert result.ok
    assert result.speech == (
        "A tracking number from Deliveroo on Friday. 1Z999AA10123456784 from Amazon on Wednesday."
    )


def test_mail_find_without_an_account_says_the_setup_line(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_find", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_mail_find_says_when_nothing_matches(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {1: _raw("Sam <sam@example.com>", "Thursday works", "Tue, 08 Dec 2026 09:00:00 +0000", "See you then.")}
        ),
    )
    result = default_registry().call("mail_find", {})
    assert result.ok
    assert result.speech == "No receipts in your inbox."


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_find", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_find", {})
    assert result.ok
    assert result.speech == SIMULATED_FIND
    assert seen == []


def test_the_find_path_never_writes(monkeypatch) -> None:
    mailbox = _receipt_mailbox()
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    assert default_registry().call("mail_find", {}).ok
    assert set(name for name, _ in mailbox.select_calls) == {"INBOX"}
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)


# --- f634: parcel words, carrier senders and billed receipts ---


def test_subject_hint_knows_parcel_and_courier_words() -> None:
    assert mailfind.subject_hint("tracking", "Your parcel is on its way")
    assert mailfind.subject_hint("tracking", "Courier update")


def test_subject_hint_knows_carrier_names() -> None:
    assert mailfind.subject_hint("tracking", "FedEx delivery update")
    assert mailfind.subject_hint("tracking", "DHL shipment update")
    assert mailfind.subject_hint("tracking", "Royal Mail dispatch")


def test_carrier_acronyms_match_exactly_not_loosely() -> None:
    # the \w* suffix would let "ups" match "upside"/"upshot": carriers are exact words.
    assert not mailfind.subject_hint("tracking", "upside down")
    assert not mailfind.subject_hint("tracking", "upshot")


def test_subject_hint_knows_billed_and_refund_receipt_words() -> None:
    assert mailfind.subject_hint("receipt", "You have been billed")
    assert mailfind.subject_hint("receipt", "Refund of $12.50 issued")


def test_extract_still_needs_a_hint_word_line_and_digits() -> None:
    # a bare token on a line without a hint word is not a tracking detail
    assert mailfind.extract("1Z999AA10123456784", "tracking") == []
    # a hint word alone is not a token, even on a new hint line
    assert mailfind.extract("Your parcel is on its way.", "tracking") == []
    # a courier line lets its token through; the digit rules are unchanged
    text = "Courier update.\nTracking 1Z999AA10123456784 is on its way."
    assert mailfind.extract(text, "tracking") == ["1Z999AA10123456784"]


def test_find_recognises_carrier_senders_and_addresses() -> None:
    # neither subject carries a hint word: the carrier name in the sender or
    # the address is what recognises these as tracking mail.
    mailbox = FakeMailbox(
        {
            1: _raw(
                "FedEx <no-reply@fedex.com>",
                "Update",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Tracking number 1Z999AA10123456784 is on its way.",
            ),
            2: _raw(
                "Shipping team <alerts@ups.com>",
                "Update",
                "Thu, 10 Dec 2026 09:00:00 +0000",
                "Your parcel is on its way.",
            ),
        }
    )
    rows, total = mailfind.find(mailbox, "tracking")
    assert total == 2
    assert [row.sender for row in rows] == ["Shipping team", "FedEx"]
    assert rows[0].detail == ""
    assert rows[1].detail == "1Z999AA10123456784"


def test_spoken_rows_and_forms_are_unchanged() -> None:
    assert mailfind.SPOKEN_ROWS == 3
    assert mailfind.spoken_none("tracking") == "No tracking numbers in your inbox."
    match = Match(when=datetime(2026, 12, 11, 9, 0, tzinfo=UTC), sender="FedEx", subject="x", detail="")
    assert mailfind.spoken_row("tracking", match) == "A tracking number from FedEx on Friday."