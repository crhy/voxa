"""Bulk email clean-up: newsletter unsubscribe candidates and bulk archive (#56).

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account. The existing mail tests are
untouched; this file only adds to them. The archive operation is pinned to what
the configured client actually exposes: imaplib on this machine has ``store``
and no ``move`` (measured 2026-12-09), so archiving is a STORE of the custom
``\\Archive`` keyword flag - nothing is deleted, sent, moved or marked seen.
"""

import imaplib

from voxa.agent import mailclean, mailread
from voxa.agent.tools import default_registry
from voxa.agent.tools.mailclean import SIMULATED_CLEAN
from voxa.config import ConfigStore, Settings

CONFIGURED = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
BLANK = Settings()

# The header fields the clean-up scan asks for, exactly as mailclean fetches them.
_KEEP = {b"From", b"List-Unsubscribe", b"List-Unsubscribe-Post"}


def _raw(sender: str, subject: str, unsubscribe: str = "", post: str = "") -> bytes:
    head = f"From: {sender}\r\nSubject: {subject}\r\nDate: Tue, 08 Dec 2026 09:00:00 +0000\r\n"
    if unsubscribe:
        head += f"List-Unsubscribe: {unsubscribe}\r\n"
    if post:
        head += f"List-Unsubscribe-Post: {post}\r\n"
    head += "Content-Type: text/plain; charset=utf-8\r\n\r\n"
    return (head + "Body.").encode()


class FakeMailbox:
    """Answers like imaplib: (status, data) with RFC 2252 literals in the fetch pairs.

    ``store`` records every flag change and can raise for chosen numbers, so a
    mid-run client error can be pinned without a server.
    """

    def __init__(self, messages: dict[int, bytes], store_error: set[int] | None = None) -> None:
        self.messages = messages
        self.store_error = store_error or set()
        self.select_calls: list[tuple[str, bool]] = []
        self.queries: list[str] = []
        self.stores: list[tuple[int, str, str]] = []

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
        kept = [line for line in head.split(b"\r\n") if line.split(b":", 1)[0] in _KEEP]
        body = b"\r\n".join(kept) + b"\r\n"
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])

    def store(self, number: int, command: str, flags: str):
        self.stores.append((number, command, flags))
        if number in self.store_error:
            raise imaplib.IMAP4.error("store refused")
        return ("OK", [None])


def _newsletter_mailbox() -> FakeMailbox:
    """Three newsletter candidates (mailto, https, one-click) and one ordinary sender."""
    return FakeMailbox(
        {
            1: _raw(
                "Weekly Digest <news@digest.example>",
                "Your weekly digest",
                unsubscribe="<mailto:unsub@digest.example>",
            ),
            2: _raw(
                "Monthly News <news@monthly.example>",
                "December edition",
                unsubscribe="<https://monthly.example/unsubscribe>",
            ),
            3: _raw(
                "Dev Weekly <letters@devweekly.example>",
                "Issue 42",
                unsubscribe="<mailto:lists@devweekly.example>",
                post="List-Unsubscribe=One-Click",
            ),
            4: _raw("Sam <sam@example.com>", "Thursday works"),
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


def test_candidates_know_mailto_and_https_and_one_click_forms() -> None:
    assert mailclean.is_candidate(["<mailto:unsub@sender.example>"])
    assert mailclean.is_candidate(["<https://sender.example/unsub>"])
    assert mailclean.is_candidate(["mailto:unsub@sender.example"])
    # a one-click header on its own still marks the message (List-Unsubscribe-Post)
    assert mailclean.is_candidate([], has_post=True)
    assert not mailclean.is_candidate([])
    assert not mailclean.is_candidate(["<ftp://sender.example/unsub>"])
    assert not mailclean.is_candidate(["unsubscribe by replying STOP"])


def test_links_come_back_exactly_as_present() -> None:
    values = ["<mailto:unsub@sender.example>", "<https://sender.example/unsub?a=1>"]
    assert mailclean.unsubscribe_links(values) == values
    # bare forms stay bare, brackets stay brackets: nothing is normalised
    assert mailclean.unsubscribe_links(["mailto:unsub@sender.example"]) == ["mailto:unsub@sender.example"]
    assert mailclean.unsubscribe_links(["  <https://sender.example/unsub>  "]) == ["<https://sender.example/unsub>"]


# --- the IMAP-thin layer ---


def test_clean_archives_only_the_newsletter_candidates() -> None:
    mailbox = _newsletter_mailbox()
    cleanup = mailclean.clean(mailbox, {})
    assert cleanup.archived == (3, 2, 1)  # newest first
    assert cleanup.links == (
        "<mailto:lists@devweekly.example>",
        "<https://monthly.example/unsubscribe>",
        "<mailto:unsub@digest.example>",
    )
    assert cleanup.failed == 0
    # Sam's ordinary message is never acted on
    assert not any(number == 4 for number, _, _ in mailbox.stores)


def test_known_contacts_are_never_candidates() -> None:
    # the exclusion uses mailread's own sender logic: a person in Settings.contacts
    # is not a newsletter even when the message carries List-Unsubscribe.
    mailbox = FakeMailbox(
        {
            1: _raw(
                "Sam <sam@example.com>",
                "Thursday works",
                unsubscribe="<mailto:unsub@sam.example>",
            )
        }
    )
    cleanup = mailclean.clean(mailbox, {"Sam": "sam@example.com"})
    assert cleanup.archived == ()
    assert cleanup.links == ()
    assert mailbox.stores == []


def test_bulk_archive_caps_at_the_pinned_number_per_call() -> None:
    messages = {
        number: _raw(
            f"Newsletter {number} <news{number}@bulk.example>",
            f"Issue {number}",
            unsubscribe=f"<mailto:unsub{number}@bulk.example>",
        )
        for number in range(1, mailclean.MAX_ARCHIVE_PER_CALL + 11)
    }
    mailbox = FakeMailbox(messages)
    cleanup = mailclean.clean(mailbox, {})
    # newest first, at most MAX_ARCHIVE_PER_CALL acted on per call
    assert len(cleanup.archived) == mailclean.MAX_ARCHIVE_PER_CALL
    assert cleanup.archived[0] == len(messages)
    assert len(mailbox.stores) == mailclean.MAX_ARCHIVE_PER_CALL
    assert mailclean.spoken_clean(len(cleanup.archived), len(cleanup.links)) == (
        f"Archived {mailclean.MAX_ARCHIVE_PER_CALL} newsletters, "
        f"{mailclean.MAX_ARCHIVE_PER_CALL} unsubscribe links ready."
    )


def test_no_candidates_means_nothing_is_acted_on() -> None:
    mailbox = FakeMailbox(
        {
            1: _raw("Sam <sam@example.com>", "Thursday works"),
            2: _raw("Alex <alex@example.com>", "Party plans"),
        }
    )
    cleanup = mailclean.clean(mailbox, {})
    assert cleanup == mailclean.Cleanup()
    assert mailbox.stores == []


def test_a_client_error_mid_run_leaves_earlier_acts_recorded() -> None:
    mailbox = FakeMailbox(
        {
            number: _raw(
                f"Newsletter {number} <news{number}@bulk.example>",
                f"Issue {number}",
                unsubscribe=f"<mailto:unsub{number}@bulk.example>",
            )
            for number in range(1, 5)
        },
        store_error={2},
    )
    # scanning newest first: 4 and 3 are archived, 2 refuses, the run stops acting
    # and reports what it did - it does not crash.
    cleanup = mailclean.clean(mailbox, {})
    assert cleanup.archived == (4, 3)
    assert cleanup.failed == 1
    assert [number for number, _, _ in mailbox.stores] == [4, 3, 2]


def test_the_scan_reads_with_body_peek_and_writes_only_the_archive_flag() -> None:
    mailbox = _newsletter_mailbox()
    mailclean.clean(mailbox, {})
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    assert mailbox.select_calls and all(name == "INBOX" for name, _ in mailbox.select_calls)
    assert mailbox.stores
    assert all(command == "+FLAGS" and flags == mailclean.ARCHIVE_FLAG for _, command, flags in mailbox.stores)
    # the fake has no append/expunge/copy methods: if the module reached for one,
    # the test would already have failed with an AttributeError.


# --- the tool ---


def test_mail_clean_is_registered_reversible() -> None:
    registry = default_registry()
    assert "mail_clean" in registry.names()
    assert int(registry.get("mail_clean").risk) == 1


def test_mail_clean_speaks_the_acted_on_count(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newsletter_mailbox)
    result = default_registry().call("mail_clean", {})
    assert result.ok
    assert result.speech == "Archived 3 newsletters, 3 unsubscribe links ready."


def test_mail_clean_says_when_nothing_matches(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox({1: _raw("Sam <sam@example.com>", "Thursday works")}),
    )
    result = default_registry().call("mail_clean", {})
    assert result.ok
    assert result.speech == "No newsletter mail to clean up."


def test_mail_clean_without_an_account_says_the_setup_line(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_clean", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_clean", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("mail_clean", {})
    assert result.ok
    assert result.speech == SIMULATED_CLEAN
    assert seen == []