"""Timers by name: set, ask, extend, cancel one and snooze, without touching the rest (#193)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from voxa.agent import durations
from voxa.agent import reminders as store_module
from voxa.agent.intents import ToolCall, route
from voxa.agent.reminders import ReminderStore, timer_phrase
from voxa.agent.tools import reminders as tools

START = datetime(2030, 1, 1, 12, 0)


class Clock(datetime):
    current = START

    @classmethod
    def now(cls, tz=None):
        return cls.current


@pytest.fixture(autouse=True)
def _kitchen(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "default_path", lambda: tmp_path / "reminders.json")
    monkeypatch.setattr(tools, "datetime", Clock)
    monkeypatch.setattr(tools, "last_fired", None)
    monkeypatch.setattr(Clock, "current", START)


def say(words: str):
    call = route(words)
    assert call is not None, words
    handler = {tool.name: tool.handler for tool in tools.reminders_tools()}[call.tool]
    return handler(dict(call.args))


def names() -> list[str]:
    return sorted(item.label or item.text for item in ReminderStore().upcoming())


@pytest.mark.parametrize(
    "words,length",
    [
        ("forty five minutes", 2700),
        ("forty-five minutes", 2700),
        ("45 minutes", 2700),
        ("twelve minutes", 720),
        ("half an hour", 1800),
        ("an hour and a half", 5400),
        ("one and a half hours", 5400),
        ("1.5 hours", 5400),
        ("a quarter of an hour", 900),
        ("90 seconds", 90),
        ("2 hours and 15 minutes", 8100),
        ("20 minutes and two hours", 8400),
        ("two days", 172800),
        ("junk", None),
        ("the two hours of sleep", None),
        ("0 minutes", None),
    ],
)
def test_the_whole_duration_counts(words, length) -> None:
    assert durations.seconds(words) == length


def test_a_timer_lasts_as_long_as_was_said() -> None:
    assert say("set a timer for forty five minutes").ok
    assert say("remind me in half an hour to call Sam").ok
    assert [item.due - START for item in ReminderStore().upcoming()] == [timedelta(minutes=30), timedelta(minutes=45)]


def test_cooking_with_two_timers() -> None:
    assert say("set a pasta timer for eight minutes").speech == "Pasta timer set for eight minutes."
    say("set a bread timer for twenty minutes")
    say("remind me in 2 hours to call Sam")
    say("start a focus session for 25 minutes")
    Clock.current = START + timedelta(minutes=3)
    assert say("how long is left on the pasta timer").speech == "5 minutes left on the pasta timer."
    assert say("give the bread another five minutes").speech == "The bread timer now has 22 minutes left."
    assert say("cancel the pasta timer").speech == "Cancelled the pasta timer."
    assert names() == ["", "bread", "call Sam"]


def test_cancelling_the_timer_leaves_the_reminders() -> None:
    say("set a timer for 10 minutes")
    say("remind me in 2 hours to call Sam")
    assert say("cancel the timer").speech == "Cancelled the 10 minute timer."
    assert names() == ["call Sam"]


def test_two_unnamed_timers_are_never_guessed_between() -> None:
    say("set a timer for 10 minutes")
    say("set a timer for 20 minutes")
    result = say("cancel the timer")
    assert not result.ok
    assert result.speech == (
        "Which timer? You have the 10 minute timer with 10 minutes left and the 20 minute timer with 20 minutes left."
    )
    assert say("cancel the 20 minute timer").ok
    assert names() == ["10 minutes"]


def test_a_second_timer_of_the_same_name_gets_a_number() -> None:
    say("set a tea timer for 3 minutes")
    assert say("set a tea timer for 5 minutes").speech == "Tea 2 timer set for 5 minutes."
    assert say("cancel the tea timer").ok
    assert names() == ["tea 2"]


def test_an_unknown_name_changes_nothing() -> None:
    say("set a tea timer for 3 minutes")
    assert say("cancel the rice timer").speech == "You have no rice timer."
    assert names() == ["tea"]


def test_all_timers_and_all_reminders_are_different_things() -> None:
    def fill() -> None:
        say("set a tea timer for 3 minutes")
        say("set a timer for 5 minutes")
        say("remind me in 2 hours to call Sam")

    fill()
    assert say("cancel all timers").speech == "Cancelled 2 timers."
    assert names() == ["call Sam"]
    say("cancel my reminders")
    fill()
    say("cancel my reminders")
    assert names() == ["5 minutes", "tea"]
    say("cancel all my timers and reminders")
    assert names() == []


def test_one_reminder_by_its_words() -> None:
    say("remind me in 2 hours to call Sam")
    say("remind me in 3 hours to water the plants")
    assert say("cancel the reminder to call Sam").ok
    assert names() == ["water the plants"]


def test_snooze_brings_back_one_alert_once() -> None:
    assert not say("snooze").ok
    say("remind me in 10 minutes to call Sam")
    Clock.current = START + timedelta(minutes=10)
    (item,) = ReminderStore().due(Clock.current)
    tools.note_fired(item, Clock.current)
    assert say("snooze for seven minutes").speech == "Okay, again in 7 minutes."
    assert not say("snooze").ok
    (again,) = ReminderStore().upcoming()
    assert (again.text, again.due) == ("call Sam", Clock.current + timedelta(minutes=7))


def test_an_old_alert_is_not_snoozed() -> None:
    say("remind me in 10 minutes to call Sam")
    (item,) = ReminderStore().due(START + timedelta(minutes=10))
    tools.note_fired(item, START + timedelta(minutes=10))
    Clock.current = START + timedelta(hours=1)
    assert not say("snooze").ok


def test_the_alarm_says_the_name() -> None:
    assert timer_phrase("8 minutes", "pasta") == "Your pasta timer is done."
    assert timer_phrase("30 seconds") == "Your 30 second timer is done."


@pytest.mark.parametrize(
    "words,call",
    [
        ("set a 10 minute timer for the pasta", ToolCall("set_timer", {"duration": "10 minute", "name": "pasta"})),
        ("add five minutes to the timer", ToolCall("timer_add", {"duration": "five minutes"})),
        ("give the bread timer five more minutes", ToolCall("timer_add", {"duration": "five minutes", "name": "bread"})),
        ("stop the timer", ToolCall("cancel_timer", {})),
        ("remind me again in ten minutes", ToolCall("snooze", {"duration": "ten minutes"})),
    ],
)
def test_phrases(words, call) -> None:
    assert route(words) == call
