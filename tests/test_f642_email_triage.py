"""Email triage and the spoken digest (#56 remainder): categories, digest shape,
read-only behaviour.

Every mailbox here is a fake that answers in imaplib's reply shape, so the whole
file runs with no network, no mail account and no model calls. The digest is
rule-built - unread count, per-category counts, top items by the existing score -
and carries subject-level text only, never a message body. The fake mailbox has
no store/append/expunge/copy methods, so any write attempt would raise
AttributeError and fail the test. The existing mail tests are untouched; this
file only adds to them.
"""

import imaplib

from voxa.agent import mailread, mailtriage
from voxa.agent.mailread import Inbox, Message
from voxa.agent.tools import default_registry
from voxa.agent.tools.mailtriage import SIMULATED_TRIAGE
from voxa.config import ConfigStore, Settings

CONTACTS = {"Sam": "sam@example.com"}
CONFIGURED = Settings(
    mail_host="imap.example.org", mail_user="me", mail_password="hunter2", contacts=CONTACTS
)
BLANK = Settings()

_BODY = "The private body text that must never appear in the digest."


def _raw(sender: str, subject: str, when: str = "Tue, 08 Dec 2026 09:00:00 +0000") -> bytes:
    return (
        f"From: {sender}\r\nSubject: {subject}\r\nDate: {when}\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n\r\n"
        f"{_BODY}"
    ).encode()


class FakeMailbox:
    """Answers like imaplib for UNSEEN search and header fetches. It has no
    store/append/expunge/copy methods at all: if the triage path reached for one,
    the test would fail with an AttributeError instead of passing quietly."""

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
        head = raw.split(b"\r\n\r\n", 1)[0]
        kept = [
            line
            for line in head.split(b"\r\n")
            if line.split(b":", 1)[0] in {b"From", b"Subject", b"Date"}
        ]
        body = b"\r\n".join(kept) + b"\r\n"
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])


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


# --- the fixture inbox ---


def _fixture_messages() -> dict[int, bytes]:
    """One of each kind: known contact, receipts, newsletter, plain personal and
    plain company mail."""
    return {
        1: _raw("Alex <alex@gmail.com>", "Party plans", "Mon, 07 Dec 2026 09:00:00 +0000"),
        2: _raw("Acme Receipts <billing@acme.co.uk>", "Invoice 9912 due"),
        3: _raw("Weekly Digest <news@digest.example>", "Your weekly digest", "Tue, 08 Dec 2026 10:00:00 +0000"),
        4: _raw("Sam <sam@example.com>", "Thursday works", "Wed, 09 Dec 2026 09:00:00 +0000"),
        5: _raw("Acme <hello@acme.co.uk>", "Quick question about your account", "Mon, 07 Dec 2026 12:00:00 +0000"),
    }


def _fixture_inbox() -> Inbox:
    mailbox = FakeMailbox(_fixture_messages())
    inbox = mailread.unread(mailbox)
    assert inbox is not None
    return inbox


# --- classify ---


def test_known_contacts_and_replies_need_a_reply() -> None:
    assert (
        mailtriage.classify(Message(number=1, sender="Sam", address="sam@example.com", subject="Thursday works"), CONTACTS)
        == mailtriage.NEEDS_REPLY
    )
    # a subject that is already a reply counts even from a stranger
    assert (
        mailtriage.classify(Message(number=2, sender="Dave", address="dave@example.net", subject="Re: Thursday works"), CONTACTS)
        == mailtriage.NEEDS_REPLY
    )


def test_receipts_and_tracking_are_their_own_category() -> None:
    assert (
        mailtriage.classify(Message(sender="Acme Receipts", address="billing@acme.co.uk", subject="Invoice 9912 due"), CONTACTS)
        == mailtriage.RECEIPTS_TICKETS
    )
    # the tracking hint wins over the newsletter-looking no-reply sender:
    # a shipment is a receipt, not a newsletter
    assert (
        mailtriage.classify(Message(sender="Royal Mail", address="no-reply@royalmail.example", subject="Your shipment is on its way"), CONTACTS)
        == mailtriage.RECEIPTS_TICKETS
    )


def test_bulk_and_newsletter_senders_are_newsletters() -> None:
    assert (
        mailtriage.classify(Message(sender="Weekly Digest", address="news@digest.example", subject="Your weekly digest"), CONTACTS)
        == mailtriage.NEWSLETTERS
    )
    assert (
        mailtriage.classify(Message(sender="Monthly News", address="letters@monthly.example", subject="December edition"), CONTACTS)
        == mailtriage.NEWSLETTERS
    )


def test_plain_personal_and_company_mail_is_noise() -> None:
    assert (
        mailtriage.classify(Message(sender="Alex", address="alex@gmail.com", subject="Party plans"), CONTACTS)
        == mailtriage.NOISE
    )
    assert (
        mailtriage.classify(Message(sender="Acme", address="hello@acme.co.uk", subject="Quick question about your account"), CONTACTS)
        == mailtriage.NOISE
    )


# --- the digest data structure ---


def test_triage_buckets_the_fixture_inbox() -> None:
    digest = mailtriage.triage(_fixture_inbox(), CONTACTS)
    assert digest.unread == 5
    assert [message.sender for message in digest.needs_reply] == ["Sam"]
    assert [message.sender for message in digest.receipts_tickets] == ["Acme Receipts"]
    assert [message.sender for message in digest.newsletters] == ["Weekly Digest"]
    assert [message.sender for message in digest.noise] == ["Alex", "Acme"]


def test_top_items_come_from_the_existing_score_and_stay_at_subject_level() -> None:
    digest = mailtriage.triage(_fixture_inbox(), CONTACTS)
    # Sam (known contact, 4) and Acme Receipts (invoice+due+company, 4) outrank the
    # score-1 senders; Sam is newer, so first. At most mailread.SPOKEN_IMPORTANT.
    assert [message.sender for message in digest.top] == ["Sam", "Acme Receipts", "Weekly Digest"]
    assert len(digest.top) <= mailread.SPOKEN_IMPORTANT
    # Message carries headers only - there is no body to leak
    assert all(not getattr(message, "body", None) for message in digest.top)


def test_empty_inbox_digest_says_there_is_no_unread_mail() -> None:
    digest = mailtriage.triage(Inbox(), CONTACTS)
    assert digest.unread == 0
    assert digest.needs_reply == () and digest.receipts_tickets == ()
    assert digest.newsletters == () and digest.noise == () and digest.top == ()
    assert mailtriage.spoken_digest(digest) == mailread.spoken_none()


# --- the spoken digest ---


def test_spoken_digest_pins_the_whole_shape() -> None:
    speech = mailtriage.spoken_digest(mailtriage.triage(_fixture_inbox(), CONTACTS))
    assert speech == (
        "You have 5 unread emails. 1 needs a reply, 1 is a receipt or ticket, "
        "1 is a newsletter, 2 other emails. The important ones are "
        "Sam: Thursday works; Acme Receipts: Invoice 9912 due; Weekly Digest: Your weekly digest."
    )
    # subject-level text only: the body never reaches the digest
    assert _BODY not in speech


def test_spoken_digest_handles_the_singular_forms() -> None:
    digest = mailtriage.triage(
        Inbox(count=1, messages=(Message(number=1, sender="Sam", address="sam@example.com", subject="Thursday works"),)),
        CONTACTS,
    )
    assert mailtriage.spoken_digest(digest) == (
        "You have 1 unread email. 1 needs a reply. "
        "The important ones are Sam: Thursday works."
    )


# --- the tool ---


def test_mail_triage_is_registered_read_only() -> None:
    registry = default_registry()
    assert "mail_triage" in registry.names()
    assert int(registry.get("mail_triage").risk) == 0
    # the planner reaches tools by description: the digest is voice-reachable
    assert "mail_triage" in registry.describe()


def test_mail_triage_speaks_the_digest(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: FakeMailbox(_fixture_messages()))
    result = default_registry().call("mail_triage", {})
    assert result.ok, result.speech
    assert result.speech.startswith("You have 5 unread emails.")
    assert "1 needs a reply" in result.speech
    assert "The important ones are Sam: Thursday works" in result.speech
    assert _BODY not in result.speech
    assert "5 unread" in result.detail


def test_mail_triage_on_an_empty_inbox_says_no_unread_emails(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", lambda: FakeMailbox({}))
    result = default_registry().call("mail_triage", {})
    assert result.ok
    assert result.speech == mailread.spoken_none()
    assert result.detail == "0 unread"


def test_triage_never_writes_moves_or_deletes_and_reads_headers_only(monkeypatch) -> None:
    use_settings(monkeypatch)
    mailbox = FakeMailbox(_fixture_messages())
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    assert default_registry().call("mail_triage", {}).ok
    # INBOX selected readonly, and every fetch is a header peek: no body, no flag
    # change. The fake has no store/append/expunge/copy, so a write would have
    # raised AttributeError already.
    assert mailbox.select_calls == [("INBOX", True)]
    assert mailbox.queries and all("(BODY.PEEK[HEADER" in query for query in mailbox.queries)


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