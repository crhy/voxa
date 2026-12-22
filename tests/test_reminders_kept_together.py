"""Issue #190: no reminder replaces, loses or outlives another, and nothing unsaved is called saved."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from voxa.agent import reminders as reminders_module
from voxa.agent.reminders import Reminder, ReminderSaveError, ReminderStore, new_reminder_id
from voxa.agent.tools import calendar_local
from voxa.agent.tools.reminders import (
    _cancel_reminders_handler,
    _focus_start_handler,
    _list_reminders_handler,
    _set_reminder_handler,
    _set_timer_handler,
)

THREE = datetime(2030, 1, 1, 15, 0)


@pytest.fixture
def path(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    return tmp_path / "reminders.json"


def _reminder(text: str, due: datetime = THREE) -> Reminder:
    return Reminder(id=new_reminder_id("r", due), due=due, text=text)


def _texts(path: Path) -> list[str]:
    return sorted(r.text for r in ReminderStore(path).upcoming())


def test_two_reminders_for_the_same_time_both_survive_and_leave_one_by_one(path: Path) -> None:
    assert _set_reminder_handler({"when": "at 3pm", "text": "call Sam"}).ok
    assert _set_reminder_handler({"when": "at 3pm", "text": "pick up the cake"}).ok
    items = ReminderStore(path).upcoming()
    assert sorted(r.text for r in items) == ["call Sam", "pick up the cake"]
    assert items[0].due == items[1].due
    assert ReminderStore(path).remove(items[0].id)
    assert _texts(path) == [items[1].text]


def test_two_timers_that_end_together_both_fire(path: Path) -> None:
    for _ in range(2):
        assert _set_timer_handler({"duration": "10 minutes"}).ok
    assert len(ReminderStore(path).due(datetime.now() + timedelta(minutes=11))) == 2


def test_a_new_focus_session_still_replaces_the_old_one(path: Path) -> None:
    _set_reminder_handler({"when": "at 3pm", "text": "call Sam"})
    _focus_start_handler({"duration": "25 minutes", "what": "the report"})
    _focus_start_handler({"duration": "25 minutes", "what": "the taxes"})
    assert _texts(path) == ["call Sam", "the taxes"]


def test_two_events_at_the_same_time_keep_their_own_reminders(path: Path) -> None:
    assert "remind you" in calendar_local._remind_before("dentist", THREE)
    assert "remind you" in calendar_local._remind_before("school play", THREE)
    calendar_local._remind_before("dentist", THREE)  # saying it twice is still one reminder
    assert _texts(path) == ["dentist is in 15 minutes", "school play is in 15 minutes"]
    calendar_local._forget_reminder("Dentist", THREE)
    assert _texts(path) == ["school play is in 15 minutes"]


def test_an_event_reminder_saved_by_an_older_version_is_found(path: Path) -> None:
    ReminderStore(path).add(Reminder(id=f"cal{int(THREE.timestamp())}", due=THREE, text="dentist is in 15 minutes"))
    calendar_local._forget_reminder("dentist", THREE)
    assert _texts(path) == []


def test_stores_and_processes_adding_at_once_lose_nothing(path: Path) -> None:
    script = (
        "import sys; from datetime import datetime; from pathlib import Path\n"
        "from voxa.agent.reminders import Reminder, ReminderStore\n"
        "s = ReminderStore(Path(sys.argv[1]))\n"
        "for i in range(25): s.add(Reminder(id=f'{sys.argv[2]}-{i}', due=datetime(2030, 1, 1), text='x'))\n"
    )
    root = Path(__file__).resolve().parent.parent
    processes = [subprocess.Popen([sys.executable, "-c", script, str(path), name], cwd=root) for name in "ab"]
    ticking = ReminderStore(path)

    def add() -> None:
        store = ReminderStore(path)
        for i in range(25):
            store.add(_reminder(f"thread {i}"))

    threads = [threading.Thread(target=add) for _ in range(2)]
    for thread in threads:
        thread.start()
    while any(t.is_alive() for t in threads) or any(p.poll() is None for p in processes):
        assert ticking.due(datetime(2029, 1, 1)) == []  # the window looks in between
    assert [p.returncode for p in processes] == [0, 0]
    assert len(ReminderStore(path).upcoming()) == 100


@pytest.mark.parametrize("step", ["mkstemp", "fsync", "replace"])
def test_a_save_that_fails_changes_nothing_and_says_so(path: Path, monkeypatch, step: str) -> None:
    _set_reminder_handler({"when": "at 3pm", "text": "call Sam"})
    before = path.read_bytes()

    def full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    store = ReminderStore(path)
    owner = reminders_module.tempfile if step == "mkstemp" else reminders_module.os
    with monkeypatch.context() as patch:
        patch.setattr(owner, step, full)
        for result in (
            _set_reminder_handler({"when": "at 3pm", "text": "pick up the cake"}),
            _set_timer_handler({"duration": "10 minutes"}),
            _focus_start_handler({}),
            _cancel_reminders_handler({}),
        ):
            assert not result.ok
            assert result.speech.startswith("I couldn't") and "retry" in result.speech
        assert "couldn't save" in calendar_local._remind_before("dentist", THREE)
        with pytest.raises(ReminderSaveError):
            store.add(_reminder("pick up the cake"))
        assert [r.text for r in store.upcoming()] == ["call Sam"]
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".reminders.json.*")), "no half-written file is left"
    store.add(_reminder("pick up the cake"))
    assert _texts(path) == ["call Sam", "pick up the cake"]


def test_a_due_reminder_is_said_once_even_when_the_file_cannot_change(path: Path, monkeypatch) -> None:
    store = ReminderStore(path)
    store.add(_reminder("call Sam"))

    def refuse(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(reminders_module.os, "replace", refuse)
    late = THREE + timedelta(minutes=1)
    assert [r.text for r in store.due(late)] == ["call Sam"]
    assert store.due(late) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_a_file_that_cannot_be_read_is_not_replaced(path: Path) -> None:
    _set_reminder_handler({"when": "at 3pm", "text": "call Sam"})
    path.chmod(0)
    try:
        assert not _set_reminder_handler({"when": "at 3pm", "text": "pick up the cake"}).ok
    finally:
        path.chmod(0o600)
    assert _texts(path) == ["call Sam"]


@pytest.mark.parametrize("content", ['[{"id": "r1", "due": "2030-01-01T15:', '{"reminders": []}', "\x00"])
def test_a_damaged_file_is_kept_for_recovery(path: Path, caplog, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    assert _set_reminder_handler({"when": "at 3pm", "text": "call Sam"}).ok
    assert _texts(path) == ["call Sam"]
    (kept,) = path.parent.glob("reminders.json.damaged-*")
    assert kept.read_text(encoding="utf-8") == content
    assert str(kept) in caplog.text


def test_an_entry_that_makes_no_sense_is_written_back(path: Path) -> None:
    old = {"id": "r1", "due": "2030-01-01T15:00:00", "text": "call Sam"}
    strange = [{"id": "r2", "due": "soon", "text": "from a newer version", "repeat": "weekly"}, 7]
    path.write_text(json.dumps([old, *strange]), encoding="utf-8")
    assert _set_reminder_handler({"when": "at 3pm", "text": "pick up the cake"}).ok
    assert "call Sam" in _list_reminders_handler({}).speech
    assert [entry for entry in json.loads(path.read_text()) if entry in strange] == strange
