"""An alarm rings until somebody answers it (#240)."""

from __future__ import annotations

import io
import wave
from datetime import datetime, timedelta

import numpy as np
import pytest

from voxa.agent.reminders import ALARM, Reminder, ReminderStore, answers_alarm
from voxa.agent.tools import reminders as tool
from voxa.ringing import EVERY_SECONDS, RINGS, Ringer, alarm_phrase, chime


class Clock:
    """GLib's two timeout functions without GLib."""

    def __init__(self) -> None:
        self.waiting: dict[int, object] = {}
        self.number = 0

    def after(self, seconds, callback) -> int:
        assert seconds == EVERY_SECONDS
        self.number += 1
        self.waiting[self.number] = callback
        return self.number

    def forget(self, number) -> None:
        del self.waiting[number]

    def tick(self) -> None:
        for number, callback in list(self.waiting.items()):
            if not callback():
                self.waiting.pop(number, None)


def loudness(wav: bytes) -> int:
    with wave.open(io.BytesIO(wav)) as file:
        return int(np.abs(np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(int)).max())


def ringer(allowed=lambda: True):
    clock, played = Clock(), []
    return Ringer(played.append, clock.after, clock.forget, allowed), clock, played


def test_it_rings_at_once_and_louder_each_time_and_leaves_room_to_hear_stop() -> None:
    ring, clock, played = ringer()
    ring.start()
    assert len(played) == 1
    clock.tick()
    clock.tick()
    levels = [loudness(wav) for wav in played]
    assert levels == sorted(levels) and levels[0] < levels[2] / 1.5
    with wave.open(io.BytesIO(played[0])) as file:
        assert file.getnframes() / file.getframerate() < EVERY_SECONDS / 2
    assert loudness(chime(1.0)) <= 32767


def test_it_ends_when_it_is_answered_and_only_the_first_words_count_as_the_answer() -> None:
    ring, clock, played = ringer()
    ended = []
    ring.start(ended=lambda: (ended.append(1), ring.stop()))  # dismissing the note stops it again
    assert ring.answered() and not ring.ringing and clock.waiting == {} and ended == [1]
    assert not ring.answered()
    clock.tick()
    assert len(played) == 1


def test_after_the_wake_word_ended_it_the_answer_still_belongs_to_it() -> None:
    ring, _clock, _played = ringer()
    ring.start()
    ring.stop()
    assert ring.answered()


def test_the_ring_ends_after_RINGS_and_when_allowed_turns_false() -> None:
    """Ringer mechanics: it stops on its own after RINGS, and the product's ``allowed``
    callback (``MainWindow._alarm_may_ring``) can still end a ring early - offline, for
    instance. While paused it stays True, so an alarm rings while paused (#136)."""
    ring, clock, played = ringer()
    ring.start()
    for _ in range(2 * RINGS):
        clock.tick()
    assert len(played) == RINGS and not ring.ringing
    allowed = []
    ring, clock, played = ringer(lambda: not allowed)
    ring.start()
    allowed.append(1)
    clock.tick()
    assert len(played) == 1 and not ring.ringing and clock.waiting == {}


@pytest.mark.parametrize("said", ["Stop.", "Okay.", "I'm awake!", "OK, I'm up.", "Turn off the alarm.", "Good morning.", "Okay, okay, stop it."])
def test_words_that_only_end_it(said) -> None:
    assert answers_alarm(said)


@pytest.mark.parametrize("said", ["Snooze.", "Good morning, what's the weather?", "Stop the music.", "What time is it?"])
def test_a_request_is_still_carried_out(said) -> None:
    assert not answers_alarm(said)


def test_good_morning() -> None:
    assert alarm_phrase(datetime(2026, 12, 24, 7, 2)) == "Good morning. It's 7:02 AM."
    assert alarm_phrase(datetime(2026, 12, 24, 17, 0)) == "Good afternoon. It's 5:00 PM."


def test_an_alarm_is_kept_as_one_and_snoozed_as_one(tmp_path, monkeypatch) -> None:
    path = tmp_path / "reminders.json"
    monkeypatch.setattr(tool, "ReminderStore", lambda: ReminderStore(path))
    assert tool._set_reminder_handler({"when": "in ten minutes", "text": ALARM}).ok
    assert tool._set_reminder_handler({"when": "in an hour", "text": "stretch"}).ok
    alarm, other = ReminderStore(path).upcoming()
    assert (alarm.kind, other.kind) == ("alarm", "reminder")
    assert "an alarm at " in tool._list_reminders_handler({}).speech
    now = datetime.now()
    monkeypatch.setattr(tool, "last_fired", (Reminder(id="a", due=now, text=ALARM, kind="alarm"), now))
    assert tool._snooze_handler({}).ok
    assert [item.kind for item in ReminderStore(path).upcoming()].count("alarm") == 2
    ReminderStore(path).remove(alarm.id)
    said = tool._cancel_reminder_handler({"name": ALARM}).speech
    assert said.startswith("Your alarm at ") or said.startswith("Your alarm tomorrow at ")
    assert [item.text for item in ReminderStore(path).upcoming()] == ["stretch"]
    assert timedelta(0) < other.due - now
