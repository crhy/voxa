"""Reminders and alarms that repeat: every day, weekdays, named weekdays, every N hours,
a day of the month, every year (#251)."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from voxa.agent.intents import route, route_spoken
from voxa.agent.reminders import ReminderStore
from voxa.agent.tools import reminders as tool

NOW = datetime(2026, 12, 23, 14, 0)  # a Wednesday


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


@pytest.mark.parametrize(("said", "when", "text"), [
    ("Wake me up every day at seven", "every day at seven in the morning", "wake up"),
    ("Wake me up every weekday at 7", "every weekday at 7 in the morning", "wake up"),
    ("Set an alarm every day at 6", "every day at 6", "wake up"),
    ("Remind me every Monday to take out the trash", "every Monday", "take out the trash"),
    ("Remind me every Friday and Saturday morning to walk the dog", "every Friday and Saturday morning", "walk the dog"),
    ("Remind me every Tuesday and Thursday at 6 pm to water the plants", "every Tuesday and Thursday at 6 pm", "water the plants"),
    ("Remind me on the first of every month to pay the rent", "every month on the first", "pay the rent"),
    ("Remind me every month on the 15th to pay the card", "every month on the 15th", "pay the card"),
    ("Remind me every year on December 25 to buy a gift", "every year on December 25", "buy a gift"),
    ("Remind me every two hours to stretch", "every two hours", "stretch"),
    ("Remind me every 3 hours to drink water", "every 3 hours", "drink water"),
    ("Remind me every weekday at 9 to check email", "every weekday at 9", "check email"),
    ("Remind me daily at 7 to take my pills", "daily at 7", "take my pills"),
    ("Remind me every day to call mum", "every day", "call mum"),
])
def test_a_repeat_is_asked_for(said, when, text) -> None:
    call = route(said)
    assert call is not None and (call.tool, call.args) == ("set_reminder", {"when": when, "text": text})


@pytest.mark.parametrize("said", [
    "Remind me why the sky is blue", "Remind me to read chapter 7", "Wake me up before you go",
    "Every time I open the door something happens", "I remind myself every day that I am strong",
    "Remind me about the meeting", "Once a month I go hiking", "Remind me the first time I login",
    "Remind me every time it rains to take the umbrella", "What day is it every week",
    "Remind me that the door is locked", "Remind me every so often to call mum", "Every day I take the bus",
])
def test_no_repeat_is_set(said) -> None:
    # Nothing is set: either no request at all, or (#252) a question for the time.
    call = route_spoken(said)[0]
    assert call is None or call.tool == "ask_when"


@pytest.mark.parametrize(("when", "text", "speech"), [
    ("every day at 8 am", "take my pills", "I'll remind you every day at 8:00 AM to take your pills."),
    ("every Monday", "take out the trash", "I'll remind you every Monday at 9:00 AM to take out the trash."),
    ("every Tuesday and Thursday at 6 pm", "water the plants", "I'll remind you every Tuesday and Thursday at 6:00 PM to water the plants."),
    ("every two hours", "stretch", "I'll remind you every two hours to stretch."),
    ("on the first of every month", "pay the rent", "I'll remind you on the first of every month at 9:00 AM to pay the rent."),
    ("every year on December 25", "buy a gift", "I'll remind you every year on December 25 at 9:00 AM to buy a gift."),
    ("every weekday at 7 in the morning", "wake up", "I'll wake you every weekday at 7:00 AM."),
])
def test_she_says_that_it_repeats(store, when, text, speech) -> None:
    result = tool._set_reminder_handler({"when": when, "text": text})
    assert result.ok and result.speech == speech


def test_the_next_one_takes_its_place(store) -> None:
    tool._set_reminder_handler({"when": "every day at 8 am", "text": "take my pills"})
    ringed = ReminderStore(store).due(datetime(2026, 12, 24, 9, 0))
    assert [r.text for r in ringed] == ["take my pills"]
    assert [r.due for r in ReminderStore(store).upcoming()] == [datetime(2026, 12, 25, 8, 0)]


def test_after_days_off_it_rings_once(store) -> None:
    tool._set_reminder_handler({"when": "every day at 8 am", "text": "take my pills"})
    ringed = ReminderStore(store).due(datetime(2026, 12, 29, 9, 0))  # Tuesday, after days off
    assert len(ringed) == 1
    assert [r.due for r in ReminderStore(store).upcoming()] == [datetime(2026, 12, 30, 8, 0)]


def test_an_hourly_one_rings_once_after_a_gap(store) -> None:
    tool._set_reminder_handler({"when": "every two hours", "text": "stretch"})
    ringed = ReminderStore(store).due(datetime(2026, 12, 23, 20, 0))  # missed 16:00 and 18:00
    assert len(ringed) == 1
    assert [r.due for r in ReminderStore(store).upcoming()] == [datetime(2026, 12, 23, 22, 0)]


def test_cancelling_ends_the_series(store) -> None:
    tool._set_reminder_handler({"when": "every day at 8 am", "text": "take my pills"})
    assert tool._cancel_reminder_handler({"name": "pills"}).ok
    assert ReminderStore(store).due(datetime(2026, 12, 24, 9, 0)) == []
    assert ReminderStore(store).upcoming() == []


def test_an_older_file_keeps_the_entry(tmp_path) -> None:
    path = tmp_path / "reminders.json"
    path.write_text(json.dumps([
        {"id": "r1", "due": "2026-12-24T08:00:00", "text": "take my pills", "kind": "reminder", "repeat": "day"},
    ]))
    items = ReminderStore(path).upcoming()
    assert [r.text for r in items] == ["take my pills"]
    assert items[0].repeat == "day"


def test_a_file_without_a_repeat_stays_one(store) -> None:
    store.write_text(json.dumps([
        {"id": "r1", "due": "2026-12-24T08:00:00", "text": "take my pills", "kind": "reminder"},
    ]))
    ringed = ReminderStore(store).due(datetime(2026, 12, 24, 9, 0))
    assert [r.text for r in ringed] == ["take my pills"]
    assert ReminderStore(store).upcoming() == []


def test_the_list_says_how_it_repeats(store) -> None:
    tool._set_reminder_handler({"when": "every day at 8 am", "text": "take my pills"})
    listed = tool._list_reminders_handler({})
    assert listed.ok and "take your pills every day at 8:00 AM" in listed.speech