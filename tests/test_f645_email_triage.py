"""Email triage digest and spoken read-back (#56 remainder).

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account. The digest is rule-built
from the existing score: counts, top senders, subjects and the items that need
attention. No AI summarisation, no new config keys, and nothing beyond the
sender/subject lines the existing mail tools already speak is read out.
"""

import imaplib

from voxa.agent import mailread
from voxa.agent.tools import default_registry
from voxa.agent.tools.mailtriage import SIMULATED_TRIAGE, attention, spoken_attention, spoken_digest, top_senders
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


def _triage_mailbox() -> FakeMailbox:
    """Three unread: a known contact, a company with business words, a stranger."""
    return FakeMailbox(
        {
            1: _raw(
                "Sam <sam@example.com>",
                "Thursday works",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "See you then. The door code is banana42.",
            ),
            2: _raw(
                "Acme Receipts <billing@acme.co.uk>",
                "Invoice 9912 due",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Thanks for your order. Receipt total: $42.10.",
            ),
            3: _raw(
                "Alex <alex@gmail.com>",
                "Party plans",
                "Thu, 10 Dec 2026 09:00:00 +0000",
                "Bring your own punch bowl.",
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


def test_top_senders_are_ranked_by_the_existing_score() -> None:
    inbox = mailread.unread(_triage_mailbox())
    assert inbox is not None
    # Sam is a known contact (+4) on a non-personal domain (+1) = 5; Acme has
    # business words (+3) and is a company (+1) = 4; Alex stands out on nothing:
    # the senders that matter come first, Alex never.
    assert top_senders(inbox, CONTACTS) == ["Sam", "Acme Receipts"]


def test_attention_lists_known_contacts_and_company_mail_only() -> None:
    inbox = mailread.unread(_triage_mailbox())
    assert inbox is not None
    # Sam (5) before Acme (4). Alex on a personal domain with nothing standing
    # out is left out.
    assert [message.sender for message in attention(inbox, CONTACTS)] == ["Sam", "Acme Receipts"]


def test_digest_counts_and_names_the_top_senders_and_subjects() -> None:
    inbox = mailread.unread(_triage_mailbox())
    assert inbox is not None
    assert spoken_digest(inbox, CONTACTS) == (
        "You have 3 unread emails, most important from Sam and Acme Receipts. "
        "They are about Thursday works, Invoice 9912 due and Party plans."
    )


def test_digest_of_an_empty_inbox_says_so_plainly() -> None:
    inbox = mailread.unread(FakeMailbox({}))
    assert inbox is not None
    assert spoken_digest(inbox, CONTACTS) == "You have no unread emails."
    assert spoken_attention(inbox, CONTACTS) == "Nothing in your unread mail needs attention."


def test_attention_says_the_sender_and_subject_lines_only() -> None:
    inbox = mailread.unread(_triage_mailbox())
    assert inbox is not None
    assert spoken_attention(inbox, CONTACTS) == (
        "Needs attention: Sam: Thursday works; Acme Receipts: Invoice 9912 due."
    )


# --- the tool ---


def test_mail_triage_is_registered_read_only() -> None:
    registry = default_registry()
    assert "mail_triage" in registry.names()
    assert int(registry.get("mail_triage").risk) == 0


def test_mail_triage_speaks_the_digest_and_the_read_back(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _triage_mailbox)
    result = default_registry().call("mail_triage", {})
    assert result.ok
    assert result.speech == (
        "You have 3 unread emails, most important from Sam and Acme Receipts. "
        "They are about Thursday works, Invoice 9912 due and Party plans. "
        "Needs attention: Sam: Thursday works; Acme Receipts: Invoice 9912 due."
    )


def test_mail_triage_says_an_empty_inbox_plainly(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: FakeMailbox({}))
    result = default_registry().call("mail_triage", {})
    assert result.ok
    assert result.speech == (
        "You have no unread emails. Nothing in your unread mail needs attention."
    )


def test_mail_triage_never_reads_out_a_body(monkeypatch) -> None:
    """Only the sender/subject lines: no body token is ever spoken, no body fetched."""
    mailbox = _triage_mailbox()
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = default_registry().call("mail_triage", {})
    assert result.ok
    for token in ("banana42", "$42.10", "punch bowl", "door code"):
        assert token not in result.speech
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    assert not any(query == "(BODY.PEEK[])" for query in mailbox.queries)


def test_mail_triage_leaves_the_server_read_only(monkeypatch) -> None:
    mailbox = _triage_mailbox()
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    assert default_registry().call("mail_triage", {}).ok
    assert mailbox.select_calls and all(readonly for _, readonly in mailbox.select_calls)


def test_mail_triage_without_an_account_says_the_setup_line(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_triage", {})
    assert result.ok
    assert result.speech == SIMULATED_TRIAGE
    assert seen == []