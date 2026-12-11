"""Tracking numbers from the inbox go into the orders ledger (#52 / #62 remainder).

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account: the scan selects INBOX
with ``readonly=True`` and reads every message with ``BODY.PEEK``, nothing is
deleted, moved, sent or marked seen, and no unsubscribe link is ever fetched.
The existing mail and orders tests are untouched; this file only adds to them.
"""

import imaplib
from datetime import date

from voxa.agent import mailread, trackingmail
from voxa.agent import orders as ledger_module
from voxa.agent.tools import default_registry
from voxa.agent.tools import orders as orders_tools
from voxa.config import ConfigStore, Settings

CONFIGURED = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
BLANK = Settings()

UPN = "1Z999AA10123456784"
TRACKING_BODY = f"Your order has shipped.\nTracking number: {UPN}\n"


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


def _tracking_mailbox() -> FakeMailbox:
    """One tracking email, one ordinary message and one ticket-only email."""
    return FakeMailbox(
        {
            1: _raw(
                "Best Shop <shipping@bestshop.example>",
                "Your shipment has shipped",
                "Mon, 07 Dec 2026 09:00:00 +0000",
                TRACKING_BODY,
            ),
            2: _raw("Alex <alex@example.com>", "Thursday works", "Tue, 08 Dec 2026 09:00:00 +0000", "See you then."),
            3: _raw(
                "Rail <tickets@rail.example>",
                "Your booking confirmation",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Your booking is confirmed.\nConfirmation code: AB12CD34\n",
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
    monkeypatch.setattr(orders_tools, "_read", lambda: store["content"])
    monkeypatch.setattr(orders_tools, "_write", lambda content: store.__setitem__("content", content))
    return store


def _page(number: str, status: str) -> str:
    return f"<html><body><script>var legend='delivered';</script>Tracking {number}: {status}</body></html>"


# --- the IMAP-thin scan ---


def test_the_tracking_message_is_kept_with_its_date_sender_and_token() -> None:
    found = trackingmail.scan_tracking(_tracking_mailbox())
    assert found.count == 1
    finding = found.findings[0]
    assert finding.day == date(2026, 12, 7)
    assert finding.token == UPN
    assert finding.carrier == "UPS"
    assert finding.sender == "Best Shop"
    assert finding.subject == "Your shipment has shipped"


def test_messages_without_a_tracking_token_are_skipped_and_counted() -> None:
    found = trackingmail.scan_tracking(_tracking_mailbox())
    # three messages: one filed, one ordinary and one ticket-only carry no token
    assert found.count == 1
    assert found.skipped == 2


def test_the_scan_selects_readonly_and_reads_with_body_peek() -> None:
    mailbox = _tracking_mailbox()
    trackingmail.scan_tracking(mailbox)
    assert mailbox.select_calls and all(name == "INBOX" and readonly for name, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)


def test_a_client_error_mid_run_leaves_earlier_findings_recorded() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw("Alex <alex@example.com>", "Thursday works", "Mon, 07 Dec 2026 09:00:00 +0000", "See you then."),
            2: _raw(
                "Best Shop <shipping@bestshop.example>",
                "Your shipment has shipped",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                TRACKING_BODY,
            ),
        },
        fetch_error={1},
    )
    # scanning newest first: 2 is filed, then 1 refuses - the error is counted,
    # the earlier finding stays recorded, and the scan never raises.
    found = trackingmail.scan_tracking(mailbox)
    assert found.count == 1
    assert found.findings[0].token == UPN
    assert found.skipped == 1


def test_a_message_without_a_date_is_filed_under_today() -> None:
    mailbox = FakeMailbox({1: _raw("Best Shop <shipping@bestshop.example>", "Your shipment", "", TRACKING_BODY)})
    found = trackingmail.scan_tracking(mailbox)
    assert found.findings[0].day == date.today()


def test_a_ticket_code_is_never_a_tracking_token() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw(
                "Rail <tickets@rail.example>",
                "Your booking confirmation",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Your booking is confirmed.\nConfirmation code: AB12CD34\n",
            )
        }
    )
    found = trackingmail.scan_tracking(mailbox)
    assert found.count == 0
    assert found.skipped == 1


def test_without_a_client_nothing_is_scanned() -> None:
    assert trackingmail.scan_tracking(None) == trackingmail.Found()


def test_spoken_none_names_the_inbox() -> None:
    assert trackingmail.spoken_none() == "No tracking numbers to file from your inbox."


# --- the tool ---


def test_orders_from_email_is_registered_reversible() -> None:
    registry = default_registry()
    assert "orders_from_email" in registry.names()
    assert int(registry.get("orders_from_email").risk) == 1


def test_the_handler_files_each_tracking_number_and_speaks_the_confirmation(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _tracking_mailbox)
    store = _ledger_store(monkeypatch)
    monkeypatch.setattr(orders_tools, "fetch", lambda url: _page(url.rsplit("/", 1)[-1], "in transit"))
    result = default_registry().call("orders_from_email", {})
    assert result.ok
    assert result.speech == (
        f"Filed the order from Best Shop: tracking {UPN} for UPS, in transit. "
        "Saved 1 order on your order list."
    )
    rows = ledger_module.parse(store["content"])
    assert len(rows) == 1
    assert rows[0]["number"] == UPN
    assert rows[0]["carrier"] == "UPS"
    assert rows[0]["note"] == "Best Shop"
    assert rows[0]["status"] == "in transit"
    assert rows[0]["last seen"] == "2026-12-07"


def test_an_unreadable_carrier_page_still_files_the_order(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _tracking_mailbox)
    store = _ledger_store(monkeypatch)
    monkeypatch.setattr(orders_tools, "fetch", lambda url: "<html><body>Please wait</body></html>")
    result = default_registry().call("orders_from_email", {})
    assert result.ok
    assert f"tracking {UPN} for UPS, but no status to read yet." in result.speech
    assert UPN in store["content"]


def test_nothing_to_file_speaks_the_none_line_and_writes_nothing(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {1: _raw("Alex <alex@example.com>", "Thursday works", "Tue, 08 Dec 2026 09:00:00 +0000", "See you then.")}
        ),
    )
    store = _ledger_store(monkeypatch)
    result = default_registry().call("orders_from_email", {})
    assert result.ok
    assert result.speech == trackingmail.spoken_none()
    assert store["content"] == ""


def test_a_ticket_only_inbox_files_nothing(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {
                1: _raw(
                    "Rail <tickets@rail.example>",
                    "Your booking confirmation",
                    "Wed, 09 Dec 2026 09:00:00 +0000",
                    "Your booking is confirmed.\nConfirmation code: AB12CD34\n",
                )
            }
        ),
    )
    store = _ledger_store(monkeypatch)
    result = default_registry().call("orders_from_email", {})
    assert result.ok
    assert result.speech == trackingmail.spoken_none()
    assert store["content"] == ""


def test_without_an_account_it_says_the_setup_line_and_writes_nothing(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("orders_from_email", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []
    assert store["content"] == ""


def test_simulation_never_opens_the_mailbox_or_writes(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("orders_from_email", {})
    assert result.ok
    assert result.speech == orders_tools.SIMULATED_FILE
    assert seen == []
    assert store["content"] == ""


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    store = _ledger_store(monkeypatch)
    result = default_registry().call("orders_from_email", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]
    assert store["content"] == ""