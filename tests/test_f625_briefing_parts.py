"""The briefing's two new parts (crhy/voxa #57): what is arriving and the important mail.

Written first and confirmed failing before the code exists: both pure functions in
voxa/agent/briefing.py with fixture rows and messages, compose with and without the
new parts, and the tool with a fake fetch and a fake mailbox - an empty ledger, an
empty inbox, and the OFFLINE/no-account case that opens no connection.
"""

from datetime import date, datetime
from types import SimpleNamespace

from test_mail_read import FakeMailbox, _raw, connect_attempts  # noqa: E402

from voxa.agent import briefing, mailread, orders
from voxa.agent.mailread import Message
from voxa.agent.result import ToolResult
from voxa.agent.tools import briefing as tool
from voxa.config import Settings

NOW = datetime(2026, 10, 7, 9, 0)
TODAY = date(2026, 10, 7)
HEAD = "Good morning. It's Wednesday, the 7th of October 2026."


def _row(number: str, expected: str, note: str = "package", carrier: str = "") -> dict[str, str]:
    return {"number": number, "carrier": carrier, "note": note, "status": "", "expected date": expected, "last seen": ""}


def test_arriving_line_today_and_tomorrow_only():
    rows = [
        _row("111", "2026-10-07", note="book", carrier="ups"),
        _row("222", "2026-10-08", note="shirt"),
        _row("333", "2026-10-20", note="lamp"),
        _row("444", "", note="gift"),
        _row("555", "not-a-date", note="cable"),
    ]
    line = briefing.arriving_line(rows, TODAY)
    assert "due today" in line and "111" in line and "book" in line
    assert "due tomorrow" in line and "222" in line and "shirt" in line
    assert "lamp" not in line and "gift" not in line and "cable" not in line


def test_arriving_line_is_silent_when_nothing_is_due():
    assert briefing.arriving_line([], TODAY) == ""
    assert briefing.arriving_line([_row("111", "2026-10-20")], TODAY) == ""
    assert briefing.arriving_line([_row("111", "")], TODAY) == ""


def test_mail_line():
    messages = [Message(number=1, sender="Sam", address="sam@example.com", subject="Thursday works")]
    assert briefing.mail_line(messages) == "The important ones are Sam: Thursday works."
    assert briefing.mail_line([]) == ""


def test_compose_keeps_old_callers_and_joins_the_new_parts():
    assert briefing.compose("Good morning.", "It's Wednesday.", "Sunny.", "One reminder.") == (
        "Good morning. It's Wednesday. Sunny. One reminder."
    )
    assert briefing.compose(
        "Good morning.", "It's Wednesday.", "Sunny.", "", arriving="Arriving today.", mail="The important ones are Sam."
    ) == (
        "Good morning. It's Wednesday. Sunny. Nothing is on your reminder list today. "
        "Arriving today. The important ones are Sam."
    )


def _quiet_briefing(monkeypatch):
    """Everything silent but the date: no reminders, calendar, dates, weather, bills, orders, mail."""
    monkeypatch.setattr(tool.system, "tell_date", lambda args: ToolResult.success("It's Wednesday, the 7th of October 2026."))
    monkeypatch.setattr(tool, "ReminderStore", lambda: SimpleNamespace(upcoming=lambda: []))
    monkeypatch.setattr(tool, "get_location", lambda: "")
    monkeypatch.setattr(tool, "_read", lambda: "")
    monkeypatch.setattr(tool, "_dates_read", lambda: "")
    monkeypatch.setattr(tool, "_expenses_read", lambda: "")
    monkeypatch.setattr(tool, "_orders_read", lambda: "", raising=False)
    monkeypatch.setattr(tool, "_settings", lambda: Settings(), raising=False)


def test_briefing_speaks_arriving_orders(monkeypatch):
    _quiet_briefing(monkeypatch)
    ledger = orders.render([
        _row("111", "2026-10-07", note="book", carrier="ups"),
        _row("222", "2026-10-08", note="shirt"),
    ])
    monkeypatch.setattr(tool, "_orders_read", lambda: ledger)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert result.ok
    assert "due today" in result.speech and "111" in result.speech and "book" in result.speech
    assert "due tomorrow" in result.speech and "222" in result.speech and "shirt" in result.speech


def test_empty_ledger_leaves_the_briefing_unchanged(monkeypatch):
    _quiet_briefing(monkeypatch)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert result.speech == f"{HEAD} Nothing is on your reminder list today."


def test_briefing_speaks_important_mail(monkeypatch):
    _quiet_briefing(monkeypatch)
    settings = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2", contacts={"Sam": "sam@example.com"})
    monkeypatch.setattr(tool, "_settings", lambda: settings)
    mailbox = FakeMailbox({1: _raw("Sam <sam@example.com>", "Thursday works", "Tue, 06 Oct 2026 09:30:00 +0000")}, unseen="1")
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert "The important ones are Sam: Thursday works." in result.speech


def test_empty_inbox_adds_no_mail_line(monkeypatch):
    _quiet_briefing(monkeypatch)
    settings = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
    monkeypatch.setattr(tool, "_settings", lambda: settings)
    mailbox = FakeMailbox({}, unseen="")
    monkeypatch.setattr(mailread, "client_factory", lambda: mailbox)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert result.speech == f"{HEAD} Nothing is on your reminder list today."


def test_offline_opens_no_connection(monkeypatch):
    _quiet_briefing(monkeypatch)
    settings = Settings(mail_host="imap.example.org", mail_user="me", mail_password="hunter2")
    monkeypatch.setattr(tool, "_settings", lambda: settings)
    monkeypatch.setattr(tool, "offline", True)
    seen = connect_attempts(monkeypatch)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert seen == []
    assert "important" not in result.speech


def test_no_mail_account_opens_no_connection(monkeypatch):
    _quiet_briefing(monkeypatch)
    seen = connect_attempts(monkeypatch)
    result = tool.daily_briefing({}, now=NOW, fetch=lambda url: "")
    assert seen == []
    assert "important" not in result.speech