"""Never-tested reminder duration / store helpers in voxa/agent/reminders.py.

tests/test_agent_reminders.py, tests/test_agent_tools_reminders.py and
tests/test_reminders_bare_duration.py drive the *spoken* helpers of this module
(``parse_when``, ``reminder_phrase``, ``timer_phrase`` and the add/remove/due/
upcoming methods) and never name these six internals. At this tip
(``strata/f599-voxa-suggest-coaching-helpers-guard``, the guard-chain tip this
task resets onto) every ``git grep -cw <name> -- tests`` is EMPTY for
``_duration_seconds``, ``focus_phrase``, ``ReminderStore._mtime``, ``_refresh``,
``_load`` and ``_save``. reminders.py is pure stdlib + voxa.agent.actionlog: no
GTK, no audio, no network, no host - so it imports offline and the store is fed
an explicit tmp_path (``default_path()`` is never touched).

Observed behaviour is the contract: every assert below was re-probed at this tip
and is pinned as-is, including the measured quirks - ``_UNIT.finditer`` matching
the "an hour" inside "half an hour" and "an hour and a half" so "a half" is never
a unit (both -> 3600), ``_load`` silently skipping bad entries (KeyError on a
missing "id", TypeError on a bare int, ValueError on a bad "due"), a missing
"kind" defaulting to "reminder", ``_save`` writing due with
``isoformat(timespec="seconds")`` and ``ensure_ascii=False`` (non-ASCII text kept
literal), ``_refresh`` reloading only when the file's mtime CHANGED (a rewrite
with the same mtime keeps stale items), and ``_save`` swallowing the OSError of a
read-only parent dir (logs "could not write reminders", creates nothing, and
still updates ``_seen_mtime``). These are not new expectations.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime

import pytest

from voxa.agent.reminders import Reminder, ReminderStore, _duration_seconds, focus_phrase


# --- _duration_seconds ------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("10 minutes", 600),
        ("an hour", 3600),
        ("2 hours and 15 minutes", 8100),
        ("20 minutes and two hours", 8400),
        ("two days", 172800),
        ("30 minutes", 1800),
        ("one minute", 60),
        ("fifteen minutes", 900),
        ("junk", None),
    ],
)
def test_duration_seconds_normal_rows(text, expected):
    assert _duration_seconds(text) == expected


@pytest.mark.parametrize(
    "text", ["half an hour", "an hour and a half"]
)
def test_duration_seconds_half_an_hour_quirks(text):
    # _UNIT matches the "an hour" inside; "a half" is not a unit, so both land
    # on exactly one hour. Pinned as measured, not corrected.
    assert _duration_seconds(text) == 3600


# --- focus_phrase -----------------------------------------------------------


def test_focus_phrase_with_text():
    assert focus_phrase("the report") == "Your focus time for the report is over. Well done."


def test_focus_phrase_with_blank_text():
    assert focus_phrase("  ") == "Your focus time is over. Well done."


# --- ReminderStore._mtime ---------------------------------------------------


def test_mtime_missing_file_is_zero(tmp_path):
    store = ReminderStore(tmp_path / "absent.json")
    assert store._mtime() == 0.0


# --- ReminderStore._load ----------------------------------------------------


def test_load_missing_file_is_empty(tmp_path):
    store = ReminderStore(tmp_path / "absent.json")  # no raise
    assert store.upcoming() == []


def test_load_corrupt_json_is_empty(tmp_path):
    path = tmp_path / "corrupt.json"
    path.write_text("{ not json", encoding="utf-8")
    store = ReminderStore(path)  # ValueError swallowed, no raise
    assert store.upcoming() == []


def test_load_non_list_json_is_empty(tmp_path):
    path = tmp_path / "nonlist.json"
    path.write_text(json.dumps({"id": "x"}), encoding="utf-8")
    store = ReminderStore(path)
    assert store.upcoming() == []


def test_load_mixed_entries_keeps_only_the_good_one(tmp_path):
    path = tmp_path / "mixed.json"
    path.write_text(
        json.dumps(
            [
                {"id": "x", "due": "2026-01-01T00:00:00", "text": "t"},
                {"nope": 1},  # KeyError on "id" -> skipped
                5,  # TypeError (int not subscriptable) -> skipped
                {"id": "y", "due": "bad-due", "text": "z"},  # ValueError on due -> skipped
            ]
        ),
        encoding="utf-8",
    )
    store = ReminderStore(path)
    kept = store.upcoming()
    assert [r.id for r in kept] == ["x"]
    assert kept[0].due == datetime(2026, 1, 1, 0, 0)
    assert kept[0].text == "t"


def test_load_missing_kind_defaults_to_reminder(tmp_path):
    path = tmp_path / "nokind.json"
    path.write_text(
        json.dumps([{"id": "k", "due": "2026-01-01T00:00:00", "text": "t"}]),
        encoding="utf-8",
    )
    store = ReminderStore(path)
    assert [r.kind for r in store.upcoming()] == ["reminder"]


# --- ReminderStore._save ----------------------------------------------------


def test_save_writes_exact_json_shape(tmp_path):
    path = tmp_path / "save.json"
    store = ReminderStore(path)
    store.add(Reminder(id="a", due=datetime(2026, 1, 1, 10), text="milk"))
    assert path.read_text(encoding="utf-8") == (
        '[{"id": "a", "due": "2026-01-01T10:00:00", "text": "milk", "kind": "reminder"}]'
    )


def test_save_uses_isoformat_seconds_precision(tmp_path):
    path = tmp_path / "seconds.json"
    store = ReminderStore(path)
    store.add(
        Reminder(id="a", due=datetime(2026, 1, 1, 10, 30, 45, 999999), text="milk")
    )
    # timespec="seconds" drops the microseconds and keeps whole seconds.
    assert json.loads(path.read_text(encoding="utf-8"))[0]["due"] == "2026-01-01T10:30:45"


def test_save_keeps_non_ascii_text_literal(tmp_path):
    path = tmp_path / "utf.json"
    store = ReminderStore(path)
    store.add(Reminder(id="u", due=datetime(2026, 1, 1, 10), text="café café"))
    raw = path.read_text(encoding="utf-8")
    assert "café" in raw
    assert "\\u" not in raw  # ensure_ascii=False: no \uXXXX escapes


def test_save_swallows_oserror_on_read_only_parent(tmp_path, caplog):
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)  # r-x: creating a new file in it raises PermissionError
    try:
        path = parent / "reminders.json"
        store = ReminderStore(path)
        store._items["x"] = Reminder(id="x", due=datetime(2026, 1, 1, 10), text="t")
        store._seen_mtime = 99999.0  # stale sentinel to prove the tail line runs
        with caplog.at_level(logging.WARNING, logger="voxa.agent.reminders"):
            store._save()  # must not raise
        assert any("could not write reminders" in rec.getMessage() for rec in caplog.records)
        assert not path.exists()  # nothing was created
        # _save's tail still ran: _seen_mtime was reset to the current _mtime() (0.0,
        # the file is missing) rather than being left at the sentinel.
        assert store._seen_mtime == 0.0 == store._mtime()
    finally:
        parent.chmod(0o700)  # restore so tmp_path cleanup can remove it


# --- ReminderStore._refresh -------------------------------------------------


def test_refresh_picks_up_a_write_from_another_store(tmp_path):
    path = tmp_path / "cross.json"
    window = ReminderStore(path)  # seen mtime 0.0: file absent
    assert window.upcoming() == []
    ReminderStore(path).add(
        Reminder(id="r1", due=datetime(2026, 1, 1, 10), text="stretch", kind="reminder")
    )
    # The other store wrote the file: its mtime now differs from the window's 0.0.
    assert [r.text for r in window.upcoming()] == ["stretch"]


def test_refresh_keeps_stale_items_when_mtime_unchanged(tmp_path):
    path = tmp_path / "stale.json"
    window = ReminderStore(path)
    window.add(Reminder(id="a", due=datetime(2026, 1, 1, 10), text="a"))
    # Freeze the mtime the window has already seen.
    os.utime(path, (1000, 1000))
    window._seen_mtime = 1000.0
    # Another store rewrites the file with different content ...
    ReminderStore(path).add(Reminder(id="b", due=datetime(2026, 1, 2, 10), text="b"))
    # ... but the mtime is put back to the value the window already saw.
    os.utime(path, (1000, 1000))
    window._refresh()
    # _refresh reloads only on a changed mtime, so the stale 'a' is kept and 'b' ignored.
    assert [r.id for r in window.upcoming()] == ["a"]


if __name__ == "__main__":  # pragma: no cover
    pytest.main()
