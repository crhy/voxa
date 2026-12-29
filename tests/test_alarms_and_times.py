"""Alarms, and reminders at the times people really say (#239, #252)."""

from __future__ import annotations

from datetime import datetime

import pytest

from voxa.agent.intents import route, route_spoken
from voxa.agent.reminders import ReminderFlow, ReminderStore, parse_when
from voxa.agent.tools import reminders as tool

NOW = datetime(2026, 12, 23, 14, 0)  # a Wednesday


@pytest.mark.parametrize(("said", "due"), [
    ("at seven", "12-23 19:00"), ("seven thirty", "12-23 19:30"), ("half past six", "12-23 18:30"), ("quarter to seven", "12-23 18:45"),
    ("twenty five past six", "12-23 18:25"), ("at seven oh five", "12-23 19:05"), ("at 5 p.m.", "12-23 17:00"), ("at 9 o'clock", "12-23 21:00"),
    ("at noon", "12-24 12:00"), ("at midnight", "12-24 00:00"), ("tonight at midnight", "12-24 00:00"), ("at twelve", "12-24 12:00"),
    ("tomorrow", "12-24 09:00"), ("tomorrow evening", "12-24 19:00"), ("at seven tomorrow", "12-24 07:00"), ("tomorrow at 3", "12-24 15:00"),
    ("tonight", "12-23 20:00"), ("tonight at ten", "12-23 22:00"), ("at seven in the morning", "12-24 07:00"),
    ("friday at ten", "12-25 10:00"), ("on Friday evening", "12-25 19:00"), ("the day after tomorrow", "12-25 09:00"),
    ("24th of december", "12-24 09:00"), ("in two days", "12-25 14:00"), ("in half an hour", "12-23 14:30"),
    # Nobody who says "at one" in the afternoon means one in the night.
    ("at one", "12-24 13:00"),
])
def test_a_time_as_people_say_it(said, due) -> None:
    assert parse_when(said, NOW) == datetime.strptime(f"2026-{due}", "%Y-%m-%d %H:%M")


@pytest.mark.parametrize("said", ["the shop", "at the shop", "the milk", "chapter 7", "something", "the first time", "one thing", "at 25", "at 99pm", ""])
def test_what_is_not_a_time(said) -> None:
    assert parse_when(said, NOW) is None


@pytest.mark.parametrize(("said", "when", "text"), [
    ("Set an alarm for seven thirty", "seven thirty", "wake up"),
    ("Wake me up at 7", "at 7 in the morning", "wake up"),
    ("Could you wake me at half past six tomorrow, please?", "at half past six tomorrow in the morning", "wake up"),
    ("Set an alarm for 5 pm", "5 pm", "wake up"),
    ("Wake me up in twenty minutes", "in twenty minutes", "wake up"),
    ("Remind me tonight to call mum", "tonight", "call mum"),
    ("Remind me to call mum tomorrow evening", "tomorrow evening", "call mum"),
    ("Remind me tomorrow at ten to pay the rent", "tomorrow at ten", "pay the rent"),
    ("Remind me to meet Ana at the shop at five", "at five", "meet Ana at the shop"),
    ("Remind me about the meeting on Friday at ten", "on Friday at ten", "the meeting"),
    ("Remind me to go to the dentist next Friday at 3 pm", "next Friday at 3 pm", "go to the dentist"),
    ("Don't let me forget to call mum tonight", "tonight", "call mum"),
    ("Remind me to take my pills every day at 8", "every day at 8", "take my pills"),
    # As before.
    ("Remind me to take the bread out in 20 minutes", "20 minutes", "take the bread out"),
])
def test_asking_for_it(said, when, text) -> None:
    call = route(said)
    assert call is not None and (call.tool, call.args) == ("set_reminder", {"when": when, "text": text})


def test_an_alarm_can_be_cancelled_and_asked_about() -> None:
    assert route("Cancel my alarm").args == {"name": "wake up"}
    assert route("What alarms do I have?").tool == "list_reminders"


@pytest.mark.parametrize("said", ["You remind me of summer", "She reminds me of her mother", "That reminds me of a story"])
def test_not_a_reminder_request(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.mark.parametrize(("said", "text"), [
    ("Remind me to call mum", "call mum"),
    ("Wake me up", "wake up"),
    ("Set an alarm", "wake up"),
    ("Remind me", ""),
    ("Set a reminder", ""),
    ("Remind me to take the pills", "take the pills"),
    ("Don't let me forget the milk", "the milk"),
    ("Remind me to call the dentist", "call the dentist"),
    ("Set a reminder to buy bread", "buy bread"),
    ("Wake me", "wake up"),
    ("Remind me to read chapter 7", "read chapter 7"),
    ("Wake me up before you go", "wake up"),
    ("Remind me why I do this", "why I do this"),
])
def test_no_time_asks_when(said, text) -> None:
    call = route(said)
    assert call is not None and call.tool == "ask_when" and call.args == {"text": text}


@pytest.mark.parametrize(("said", "tool_name"), [
    ("Remind me to call mum at five", "set_reminder"),
    ("Wake me up at seven", "set_reminder"),
    ("Set an alarm for seven thirty", "set_reminder"),
    ("Remind me tomorrow to call mum", "set_reminder"),
    ("Wake me up in twenty minutes", "set_reminder"),
    ("Remind me tonight to call mum", "set_reminder"),
    ("What alarms do I have?", "list_reminders"),
    ("Cancel my alarm", "cancel_reminder"),
    ("Remind me to call mum at 5 pm tomorrow", "set_reminder"),
    ("Set an alarm for 6 in the morning", "set_reminder"),
])
def test_with_a_time_no_question(said, tool_name) -> None:
    call = route(said)
    assert call is not None and call.tool == tool_name


def test_flow_gives_a_time_and_sets_the_reminder() -> None:
    flow = ReminderFlow("call mum")
    assert flow.active
    speech, action = flow.feed("at five")
    assert action == "set" and not flow.active


def test_flow_cancels() -> None:
    flow = ReminderFlow("call mum")
    speech, action = flow.feed("never mind")
    assert action == "cancel" and not flow.active


def test_flow_non_time_ends_it() -> None:
    flow = ReminderFlow("call mum")
    speech, action = flow.feed("open firefox")
    assert action is None and not flow.active


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "reminders.json"
    monkeypatch.setattr(tool, "ReminderStore", lambda: ReminderStore(path))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(tool, "datetime", Clock)
    return path


@pytest.mark.parametrize(("when", "text", "speech"), [
    ("at five", "call my mum", "I'll remind you at 5:00 PM to call your mum."),
    ("friday at ten", "the meeting", "I'll remind you on Friday at 10:00 AM about the meeting."),
    ("at 7 in the morning", "wake up", "I'll wake you tomorrow at 7:00 AM."),
    ("the first", "pay the rent", "I'll remind you on January 1 at 9:00 AM to pay the rent."),
    ("every day at 8 am", "take my pills", "I'll remind you tomorrow at 8:00 AM to take your pills. Only this once: I can't repeat a reminder yet."),
])
def test_she_says_which_day(store, when, text, speech) -> None:
    result = tool._set_reminder_handler({"when": when, "text": text})
    assert result.ok and result.speech == speech
    assert [item.text for item in ReminderStore(store).upcoming()] == [text]
