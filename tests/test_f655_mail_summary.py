"""The newest inbox message summarised by the brain - the "summarise" verb of #56.

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account: the scan selects INBOX with
``readonly=True`` and reads with ``BODY.PEEK``, nothing is deleted, moved, sent or
marked seen. The existing mail tests are untouched; this file only adds to them.
"""

import imaplib

from voxa.agent import mailread
from voxa.agent.tools import convosummary, default_registry, mailsummary
from voxa.config import ConfigStore, Settings

CONFIGURED = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
BLANK = Settings()


def _raw(sender: str, subject: str, when: str, body: str = "") -> bytes:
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

    The fake has no store, append, expunge or copy methods: if the scan reached
    for one, a test would fail with an AttributeError.
    """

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


def _newest_mailbox() -> FakeMailbox:
    """Two messages; the newest (2, Alex) is the one the tool must summarise."""
    return FakeMailbox(
        {
            1: _raw("Sam <sam@example.com>", "Old thing", "Mon, 07 Dec 2026 09:00:00 +0000", "Older body."),
            2: _raw(
                "Alex <alex@example.com>",
                "Thursday works",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "Dinner at eight? See you then. Bring the wine.",
            ),
        }
    )


# --- the scan ---


def test_the_scan_takes_the_newest_message_and_reads_it_read_only() -> None:
    mailbox = _newest_mailbox()
    newest = mailsummary._newest(mailbox)
    assert newest.readable
    assert newest.message is not None
    assert newest.message.sender == "Alex"
    assert newest.message.subject == "Thursday works"
    assert "Dinner at eight?" in newest.body
    assert mailbox.select_calls and all(name == "INBOX" and readonly for name, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    # only the newest message is read: its header and its body, two fetches - the
    # older message (1) is never touched
    assert len(mailbox.queries) == 2


def test_an_empty_inbox_is_readable_with_no_message() -> None:
    mailbox = FakeMailbox({})
    newest = mailsummary._newest(mailbox)
    assert newest.readable
    assert newest.message is None
    assert mailbox.queries == []


def test_a_refusing_mailbox_is_not_readable() -> None:
    class Refusing:
        def select(self, mailbox: str, readonly: bool = False):
            return ("NO", b"no such folder")

    assert not mailsummary._newest(Refusing()).readable


# --- the tool ---


def test_summarize_email_is_registered_read_only() -> None:
    registry = default_registry()
    assert "summarize_email" in registry.names()
    assert int(registry.get("summarize_email").risk) == 0


def test_the_brain_receives_the_messages_list_and_the_summary_is_spoken(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newest_mailbox)
    seen: list[list[dict]] = []

    def fake(messages: list[dict]) -> str:
        seen.append(messages)
        return "Alex asks about dinner at eight and says to bring the wine."

    monkeypatch.setattr(mailsummary, "ask_model", fake)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech == "Alex asks about dinner at eight and says to bring the wine."
    assert len(seen) == 1
    messages = seen[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == mailsummary.SUMMARY_PROMPT
    content = messages[1]["content"]
    assert "From: Alex" in content
    assert "Subject: Thursday works" in content
    assert "Dinner at eight?" in content


def test_the_tool_reads_the_inbox_read_only_and_only_the_newest_message(monkeypatch) -> None:
    use_settings(monkeypatch)
    mailbox = _newest_mailbox()
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", lambda messages: "A summary.")
    monkeypatch.setattr(convosummary, "ask_model", None)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert mailbox.select_calls and all(name == "INBOX" and readonly for name, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    assert len(mailbox.queries) == 2


def test_without_a_brain_the_rule_based_summary_answers(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newest_mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", None)
    monkeypatch.setattr(convosummary, "ask_model", None)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech == (
        "From Alex on 08 December 2026, about Thursday works: Dinner at eight? See you then."
    )


def test_the_convosummary_seam_answers_when_the_own_one_is_not_set(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newest_mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", None)
    seen: list[list[dict]] = []

    def fake(messages: list[dict]) -> str:
        seen.append(messages)
        return "Dinner at eight, bring wine."

    monkeypatch.setattr(convosummary, "ask_model", fake)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech == "Dinner at eight, bring wine."
    assert len(seen) == 1
    assert [m["role"] for m in seen[0]] == ["system", "user"]


def test_a_failing_brain_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newest_mailbox)

    def broken(messages: list[dict]) -> str:
        raise OSError("brain down")

    monkeypatch.setattr(mailsummary, "ask_model", broken)
    result = default_registry().call("summarize_email", {})
    assert not result.ok
    assert result.speech == mailsummary.REACH_ERROR


def test_an_empty_brain_answer_falls_back_to_the_rules(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _newest_mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", lambda messages: "   ")
    monkeypatch.setattr(convosummary, "ask_model", None)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech.startswith("From Alex")


def test_an_empty_inbox_says_so_without_reading(monkeypatch) -> None:
    use_settings(monkeypatch)
    mailbox = FakeMailbox({})
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech == mailsummary.NO_MESSAGES
    assert mailbox.queries == []


def test_without_an_account_it_says_the_setup_line_and_never_connects(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_email", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_email", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_email", {})
    assert result.ok
    assert result.speech == mailsummary.SIMULATED_SUMMARY
    assert seen == []