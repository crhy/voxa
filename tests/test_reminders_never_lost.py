"""A reminder she accepted is never lost (#190)."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from voxa.agent import reminders as module
from voxa.agent.reminders import Reminder, ReminderStore
from voxa.agent.tools import reminders as tools

SOON = datetime(2030, 1, 1, 15, 0)


@pytest.fixture
def path(tmp_path, monkeypatch):
    target = tmp_path / "reminders.json"
    monkeypatch.setattr(module, "default_path", lambda: target)
    return target


def test_two_reminders_for_the_same_moment_both_stay(path) -> None:
    for text in ("call Sam", "pick up the cake"):
        assert tools._set_reminder_handler({"when": "tomorrow at 3pm", "text": text}).ok
    first, second = ReminderStore().upcoming()
    assert {first.text, second.text} == {"call Sam", "pick up the cake"}
    assert first.due == second.due
    assert ReminderStore().remove(first.id)
    assert ReminderStore().upcoming() == [second]


def test_two_timers_ending_together_both_ring(path, monkeypatch) -> None:
    now = datetime(2030, 1, 1, 12, 0)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(tools, "datetime", Clock)
    for _ in range(2):
        assert tools._set_timer_handler({"duration": "10 minutes"}).ok
    assert len(ReminderStore().due(now + timedelta(minutes=10))) == 2


def test_a_second_focus_session_still_replaces_the_first(path) -> None:
    for what in ("reading", "writing"):
        assert tools._focus_start_handler({"duration": "25 minutes", "what": what}).ok
    assert [item.text for item in ReminderStore().upcoming()] == ["writing"]


def test_programs_adding_at_the_same_time_keep_everything(path) -> None:
    code = (
        "import sys; from datetime import datetime; from pathlib import Path\n"
        "from voxa.agent.reminders import Reminder, ReminderStore\n"
        "for i in range(25):\n"
        "    ReminderStore(Path(sys.argv[1])).add(Reminder(sys.argv[2] + str(i), datetime(2030, 1, 1), 'x'))\n"
    )
    running = [subprocess.Popen([sys.executable, "-c", code, str(path), name]) for name in "abcd"]
    assert [process.wait(60) for process in running] == [0, 0, 0, 0]
    assert len(ReminderStore(path).upcoming()) == 100


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_failed_save_is_said_and_costs_nothing(path, monkeypatch, step) -> None:
    ReminderStore().add(Reminder("old", SOON, "call Sam"))
    before = path.read_bytes()

    def full(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(module.os, step, full)
    result = tools._set_reminder_handler({"when": "tomorrow at 3pm", "text": "pick up the cake"})
    assert not result.ok
    assert result.speech == "I couldn't save that reminder. Please try again."
    assert path.read_bytes() == before
    assert [item.text for item in ReminderStore().upcoming()] == ["call Sam"]
    assert not list(path.parent.glob("*.tmp"))


def test_a_due_reminder_is_said_once_on_a_full_disk(path, monkeypatch) -> None:
    window = ReminderStore()
    window.add(Reminder("old", SOON, "call Sam"))
    real = os.replace

    def full(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(module.os, "replace", full)
    assert [item.text for item in window.due(SOON)] == ["call Sam"]
    assert window.due(SOON) == []
    monkeypatch.setattr(module.os, "replace", real)
    ReminderStore().add(Reminder("new", SOON, "pick up the cake"))
    assert [item.text for item in window.due(SOON)] == ["pick up the cake"]


def test_a_damaged_file_is_kept_and_reported(path) -> None:
    path.write_text('[{"id": "a", "due": "2030-01-', encoding="utf-8")
    assert "damaged" in tools._list_reminders_handler({}).speech
    assert tools._set_reminder_handler({"when": "tomorrow at 3pm", "text": "call Sam"}).ok
    kept = list(path.parent.glob("reminders.damaged-*.json"))
    assert [item.read_text(encoding="utf-8") for item in kept] == ['[{"id": "a", "due": "2030-01-']
    assert [item.text for item in ReminderStore().upcoming()] == ["call Sam"]


def test_an_unreadable_file_is_never_replaced(path) -> None:
    path.mkdir()  # reading it fails with an error that is not "missing"
    assert not tools._set_reminder_handler({"when": "tomorrow at 3pm", "text": "call Sam"}).ok
    assert path.is_dir()


def test_entries_from_a_newer_version_survive(path) -> None:
    newer = {"id": "n", "every": "monday", "text": "bins"}
    path.write_text(json.dumps([newer]), encoding="utf-8")
    ReminderStore().add(Reminder("a", SOON, "call Sam"))
    assert newer in json.loads(path.read_text(encoding="utf-8"))


def test_cancelling_one_appointment_keeps_the_other_ones_reminder(path) -> None:
    from voxa.agent.tools.calendar_local import _forget_reminder, _remind_before

    _remind_before("dentist", SOON)
    _remind_before("school play", SOON)
    ReminderStore().add(Reminder(f"cal{int(SOON.timestamp())}", SOON, "Dentist is in 15 minutes"))  # older version
    _forget_reminder("Dentist", SOON)
    assert [item.text for item in ReminderStore().upcoming()] == ["school play is in 15 minutes"]
