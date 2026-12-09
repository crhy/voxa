"""Replying to inbox mail by voice (#56, part 2): the Re: subject is prefilled.

Every mailbox here is a fake that answers in imaplib's own reply shape, so the
whole file runs with no network and no mail account.
"""

from datetime import UTC, datetime, timedelta

from voxa import mail
from voxa.agent import mailread
from voxa.agent.mailflow import ASK_BODY, ASK_SUBJECT, MailFlow
from voxa.agent.mailread import Message
from voxa.agent.tools import mailread as mailread_tools
from voxa.config import Settings


def test_parse_reply_command_extracts_who_and_topic() -> None:
    cases = [
        ("reply to Bob", ("Bob", "")),
        ("reply to Bob.", ("Bob", "")),
        ("please reply to Sam", ("Sam", "")),
        ("answer Mom's email", ("Mom", "")),
        ("answer my mom's email", ("mom", "")),
        ("respond to Alex regarding the meeting", ("Alex", "the meeting")),
        ("get back to Dave about the invoice", ("Dave", "the invoice")),
        ("write back to Sam about Thursday!", ("Sam", "Thursday")),
    ]
    for prompt, expected in cases:
        request = mail.parse_reply_command(prompt)
        assert request is not None, prompt
        assert (request.who, request.topic) == expected, prompt


def test_parse_reply_command_leaves_drafting_and_chaining_alone() -> None:
    for prompt in (
        "draft an email to Bob",
        "write an email to Bob about the invoice",
        "how do I reply to an email?",
        "reply to Bob then open firefox",
        "tell me about the email",
        "",
    ):
        assert mail.parse_reply_command(prompt) is None, prompt


def test_reply_subject_never_doubles_the_re() -> None:
    assert mail.reply_subject("Thursday works") == "Re: Thursday works"
    assert mail.reply_subject("Re: Thursday works") == "Re: Thursday works"
    assert mail.reply_subject("re: Thursday works") == "Re: Thursday works"
    assert mail.reply_subject("Re: Re: Thursday works") == "Re: Thursday works"
    assert mail.reply_subject("  Invoice 9912 due  ") == "Re: Invoice 9912 due"
    # a word that merely starts with "Re" keeps its colon-bearing name
    assert mail.reply_subject("Restore: Thursday") == "Re: Restore: Thursday"
    assert mail.reply_subject("") == ""
    assert mail.reply_subject("Re:") == ""
    once = mail.reply_subject("Thursday works")
    assert mail.reply_subject(once) == once


def _message(number: int, sender: str, address: str, subject: str, when: datetime | None) -> Message:
    return Message(number=number, sender=sender, address=address, subject=subject, when=when)


def test_find_latest_picks_the_newest_match_and_none_otherwise() -> None:
    now = datetime.now(UTC)
    older = _message(1, "Sam", "sam@example.com", "Thursday works", now - timedelta(hours=5))
    newer = _message(2, "Sam Clarke", "sam@c.example.com", "Re: Thursday works", now - timedelta(hours=1))
    undated = _message(3, "Samira", "samira@example.com", "Invoice due", None)
    other = _message(4, "Alex", "alex@example.com", "Party plans", now)
    pool = [older, other, newer, undated]
    # "sam" matches Sam, Sam Clarke and Samira: the newest dated one wins, not the first or the last
    assert mailread.find_latest(pool, "sam") is newer
    assert mailread.find_latest(pool, "thursday") is newer
    assert mailread.find_latest(pool, "samira") is undated
    assert mailread.find_latest(pool, "nobody") is None
    assert mailread.find_latest(pool, "") is None
    # a missing date sorts oldest, so the dated message still wins
    assert mailread.find_latest([undated, older], "sam") is older


def test_mail_flow_with_known_address_and_subject_starts_at_the_body() -> None:
    flow = MailFlow("Sam", {}, known_address="sam@example.com", known_subject="Re: Thursday works")
    assert flow.step == "body"
    assert flow.to == "sam@example.com"
    assert flow.subject == "Re: Thursday works"
    assert flow.first_question() == ASK_BODY
    assert flow.caption == "Email body"
    assert flow.learned is None

    said, ready = flow.feed("thursday works for me")
    assert said == "" and not ready
    said, ready = flow.feed("see you then")
    assert said == "" and not ready
    said, ready = flow.feed("stop dictation", control="stop")
    assert ready is True
    assert said == "Your email to Sam is ready. Check it and press Send."
    assert flow.body == "Thursday works for me. See you then."
    assert not flow.active


def test_mail_flow_with_only_a_known_address_still_asks_the_subject() -> None:
    flow = MailFlow("Sam", {}, known_address="sam@example.com")
    assert flow.step == "subject"
    assert flow.to == "sam@example.com"
    assert flow.first_question() == ASK_SUBJECT


def _raw(sender: str, subject: str, when: str) -> bytes:
    return f"From: {sender}\r\nSubject: {subject}\r\nDate: {when}\r\n\r\n".encode()


def _header_bytes(raw: bytes) -> bytes:
    head = raw.split(b"\r\n\r\n", 1)[0]
    kept = [line for line in head.split(b"\r\n") if line.split(b":", 1)[0] in {b"From", b"Subject", b"Date"}]
    return b"\r\n".join(kept) + b"\r\n"


class FakeMailbox:
    """Answers like imaplib: (status, data) with RFC 2252 literals in the fetch pairs."""

    def __init__(self, messages: dict[int, bytes]) -> None:
        self.messages = messages

    def select(self, mailbox: str, readonly: bool = False):
        return ("OK", b"1")

    def search(self, criterion: str):
        return ("OK", [" ".join(str(number) for number in self.messages).encode()])

    def fetch(self, number: int, query: str):
        raw = self.messages.get(number)
        if raw is None:
            return ("BAD", None)
        body = raw if query == "(BODY.PEEK[])" else _header_bytes(raw)
        return ("OK", [(f"{number} (BODY.PEEK[...] {{{len(body)}}}".encode(), body)])


def _configured_settings() -> Settings:
    return Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")


def test_reply_to_a_fake_inbox_message_reaches_compose(monkeypatch) -> None:
    composed: list[tuple[str, str, str]] = []
    monkeypatch.setattr(mail, "compose", lambda to, subject, body: composed.append((to, subject, body)))
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox(
            {
                1: _raw("Alex <alex@example.com>", "Party plans", "Mon, 05 Oct 2026 09:00:00 +0000"),
                2: _raw("Sam <sam@example.com>", "Thursday works", "Tue, 06 Oct 2026 09:30:00 +0000"),
            }
        ),
    )
    request = mail.parse_reply_command("get back to Sam about Thursday")
    assert request is not None
    target = mailread_tools.reply_target(_configured_settings(), request.who)
    assert target.spoken == ""
    assert target.address == "sam@example.com"
    assert target.subject == "Re: Thursday works"

    flow = MailFlow(request.who, {}, known_address=target.address, known_subject=target.subject)
    assert flow.step == "body"
    flow.feed("thursday works for me")
    _speech, ready = flow.feed("stop dictation", control="stop")
    assert ready is True
    mail.compose(flow.to, flow.subject, flow.body)
    assert composed == [("sam@example.com", "Re: Thursday works", "Thursday works for me.")]


def test_reply_target_says_when_there_is_nothing_to_reply_to(monkeypatch) -> None:
    monkeypatch.setattr(
        mailread,
        "client_factory",
        lambda: FakeMailbox({1: _raw("Alex <alex@example.com>", "Party plans", "Mon, 05 Oct 2026 09:00:00 +0000")}),
    )
    target = mailread_tools.reply_target(_configured_settings(), "Sam")
    assert target.address == ""
    assert target.subject == ""
    assert target.spoken == mailread.spoken_no_mail("Sam")
    assert target.spoken == "I found no mail from Sam."


def test_reply_target_never_fetches_under_simulation_without_a_fake(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    monkeypatch.setattr(mailread, "client_factory", None)

    def refusing(settings):
        raise AssertionError("must not connect under simulation")

    monkeypatch.setattr(mailread, "connect", refusing)
    target = mailread_tools.reply_target(_configured_settings(), "Sam")
    assert target.spoken == mailread_tools.SIMULATED_REPLY