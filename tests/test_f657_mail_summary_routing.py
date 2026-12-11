"""The spoken "summarise" verb reaches the AI mail summary, and the inbox scan (f657, #56).

The routing assertions cover every example in the task; the mailbox assertions use
the same imaplib-shaped fake as tests/test_f655_mail_summary.py, so the whole file
runs with no network and no mail account. The scan selects INBOX with
``readonly=True`` and reads with ``BODY.PEEK``: nothing is deleted, moved, sent or
marked seen. The existing mail tests are untouched; this file only adds to them.
"""

from test_f655_mail_summary import BLANK, FakeMailbox, _raw, refusing_connection, use_settings

from voxa.agent import mailread
from voxa.agent.intents import ToolCall, route
from voxa.agent.tools import convosummary, default_registry, mailsummary


def _inbox_mailbox() -> FakeMailbox:
    """Three messages, oldest first; the newest is 3 (Dana)."""
    return FakeMailbox(
        {
            1: _raw("Sam <sam@example.com>", "Old thing", "Mon, 07 Dec 2026 09:00:00 +0000", "Older body."),
            2: _raw(
                "Alex <alex@example.com>",
                "Thursday works",
                "Tue, 08 Dec 2026 09:00:00 +0000",
                "Dinner at eight? See you then. Bring the wine.",
            ),
            3: _raw(
                "Dana <dana@example.com>",
                "Weekend plan",
                "Wed, 09 Dec 2026 09:00:00 +0000",
                "Hike Saturday morning? Rain expected.",
            ),
        }
    )


# --- routing ---


def test_the_summarise_verb_routes_to_the_right_tool() -> None:
    expected = {
        "summarise my latest email": "summarize_email",
        "summarise my inbox": "summarize_inbox",
        "summarise my recent emails": "summarize_inbox",
        "summarize my email": "summarize_inbox",
    }
    for phrase, tool in expected.items():
        call = route(phrase)
        assert call is not None, phrase
        assert call.tool == tool, phrase
        assert call.args == {}, phrase


def test_the_scope_word_only_picks_the_newest_message_for_a_singular_noun() -> None:
    assert route("summarise my latest emails").tool == "summarize_inbox"
    assert route("summarise my newest message").tool == "summarize_email"
    assert route("summarise my inbox to me").tool == "summarize_inbox"


def test_the_existing_mail_routing_is_unchanged() -> None:
    assert route("how many unread emails") == ToolCall("mail_summary", {})
    assert route("read me the email from Sam") == ToolCall("mail_read", {"who": "Sam"})
    assert route("open gmail") == ToolCall("open_site", {"name": "gmail"})


# --- the inbox scan tool ---


def test_summarize_inbox_is_registered_read_only() -> None:
    registry = default_registry()
    assert "summarize_inbox" in registry.names()
    assert int(registry.get("summarize_inbox").risk) == 0


def test_without_a_brain_the_three_rule_based_lines_answer(monkeypatch) -> None:
    use_settings(monkeypatch)
    mailbox = _inbox_mailbox()
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", None)
    monkeypatch.setattr(convosummary, "ask_model", None)
    result = default_registry().call("summarize_inbox", {})
    assert result.ok
    assert result.speech == (
        "From Dana on 09 December 2026, about Weekend plan: Hike Saturday morning? Rain expected."
        " From Alex on 08 December 2026, about Thursday works: Dinner at eight? See you then."
        " From Sam on 07 December 2026, about Old thing: Older body."
    )
    assert "3 messages" in result.detail
    assert mailbox.select_calls and all(name == "INBOX" and readonly for name, readonly in mailbox.select_calls)
    assert mailbox.queries and all("(BODY.PEEK" in query for query in mailbox.queries)
    # every scanned message is read: its header and its body, two fetches each
    assert len(mailbox.queries) == 6


def test_the_brain_receives_the_messages_list_and_the_summary_is_spoken(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _inbox_mailbox)
    seen: list[list[dict]] = []

    def fake(messages: list[dict]) -> str:
        seen.append(messages)
        return "Dana wants a hike, Alex asks about dinner, Sam has an old thing."

    monkeypatch.setattr(mailsummary, "ask_model", fake)
    result = default_registry().call("summarize_inbox", {})
    assert result.ok
    assert result.speech == "Dana wants a hike, Alex asks about dinner, Sam has an old thing."
    assert "3 messages" in result.detail
    assert len(seen) == 1
    messages = seen[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == mailsummary.INBOX_SUMMARY_PROMPT
    content = messages[1]["content"]
    assert "From: Dana" in content
    assert "From: Alex" in content
    assert "From: Sam" in content
    assert "Subject: Weekend plan" in content
    assert "Hike Saturday morning?" in content
    # newest first: Dana (3) before Alex (2) before Sam (1)
    assert content.index("From: Dana") < content.index("From: Alex") < content.index("From: Sam")


def test_an_empty_brain_answer_falls_back_to_the_rules(monkeypatch) -> None:
    use_settings(monkeypatch)
    monkeypatch.setattr(mailread, "client_factory", _inbox_mailbox)
    monkeypatch.setattr(mailsummary, "ask_model", lambda messages: "   ")
    monkeypatch.setattr(convosummary, "ask_model", None)
    result = default_registry().call("summarize_inbox", {})
    assert result.ok
    assert result.speech.startswith("From Dana")
    assert "3 messages" in result.detail


def test_an_unreadable_inbox_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)

    class RefusingFolder:
        def select(self, mailbox: str, readonly: bool = False):
            return ("NO", b"no such folder")

    monkeypatch.setattr(mailread, "client_factory", lambda: RefusingFolder())
    result = default_registry().call("summarize_inbox", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE


def test_an_unreachable_server_is_reported_not_raised(monkeypatch) -> None:
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_inbox", {})
    assert not result.ok
    assert result.speech == mailread.UNREADABLE
    assert seen == ["imap.example.org"]


def test_an_empty_inbox_says_so_without_reading(monkeypatch) -> None:
    use_settings(monkeypatch)
    mailbox = FakeMailbox({})
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = default_registry().call("summarize_inbox", {})
    assert result.ok
    assert result.speech == mailsummary.NO_MESSAGES
    assert result.detail == "0 messages"
    assert mailbox.queries == []


def test_without_an_account_it_says_the_setup_line_and_never_connects(monkeypatch) -> None:
    use_settings(monkeypatch, BLANK)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_inbox", {})
    assert not result.ok
    assert result.speech == mailread.NOT_CONFIGURED
    assert seen == []


def test_simulation_never_opens_the_mailbox(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    use_settings(monkeypatch)
    seen = refusing_connection(monkeypatch)
    result = default_registry().call("summarize_inbox", {})
    assert result.ok
    assert result.speech == mailsummary.SIMULATED_SUMMARY
    assert seen == []