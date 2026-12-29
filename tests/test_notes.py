"""Voice commands for the notes file route and work end to end (#226: no host program per read or write)."""

from __future__ import annotations

import subprocess
from datetime import datetime

import pytest

import voxa.agent.tools.filemanage as filemanage
import voxa.agent.tools.notes as notes_mod
from voxa.agent.intents import route
from voxa.agent.notes import FILE_NAME, note_line, parse_notes, spoken_notes, without_last


def test_note_line():
    assert note_line("call the vet on Friday", "2026-10-07 10:45") == "- 2026-10-07 10:45 — Call the vet on Friday."
    assert note_line("call the vet!", "2026-10-07 10:45") == "- 2026-10-07 10:45 — Call the vet!"
    assert note_line("are we done?", "2026-10-07 10:45") == "- 2026-10-07 10:45 — Are we done?"
    assert note_line("buy milk.", "2026-10-07 10:45") == "- 2026-10-07 10:45 — Buy milk."


def test_parse_notes():
    content = "# My Notes\n\n- 2026-10-07 10:45 — Call the vet on Friday.\n- 2026-10-08 09:00 — Buy milk.\n"
    assert parse_notes(content) == ["Call the vet on Friday.", "Buy milk."]
    assert parse_notes("") == []
    assert parse_notes("just prose\n") == []


def test_without_last():
    content = "# My Notes\n\n- 2026-10-07 10:45 — Call the vet on Friday.\n- 2026-10-08 09:00 — Buy milk.\n"
    new_content, text = without_last(content)
    assert text == "Buy milk."
    assert new_content == "# My Notes\n\n- 2026-10-07 10:45 — Call the vet on Friday.\n"
    assert without_last("# nothing\n") == ("# nothing\n", None)
    assert without_last("") == ("", None)


def test_spoken_notes():
    assert spoken_notes([]) == "You have no notes."
    assert spoken_notes(["Call the vet on Friday."]) == "You have one note: Call the vet on Friday."
    seven = [f"N{i}." for i in range(1, 8)]
    assert spoken_notes(seven) == "You have 7 notes. The latest are: N7. N6. N5. N4. N3."
    assert spoken_notes(["A.", "B.", "C."]) == "You have 3 notes. The latest are: C. B. A."


class _FixedClock(datetime):
    @classmethod
    def now(cls) -> datetime:
        return datetime(2026, 10, 7, 10, 45)


@pytest.fixture
def docs(monkeypatch, tmp_path):
    monkeypatch.setattr(notes_mod, "datetime", _FixedClock)
    monkeypatch.setattr(filemanage, "_folder", lambda spoken: str(tmp_path))
    return tmp_path


def test_take_read_delete(docs):
    for text in ("call the vet on Friday", "buy milk", "water the plants"):
        result = notes_mod._take_note_handler({"text": text})
        assert result.ok and result.speech.startswith("I made a note: ")
    read = notes_mod._read_notes_handler({})
    assert read.speech == "You have 3 notes. The latest are: Water the plants. Buy milk. Call the vet on Friday."
    deleted = notes_mod._delete_last_note_handler({})
    assert deleted.speech == "Deleted the note: Water the plants."
    again = notes_mod._read_notes_handler({})
    assert again.speech == "You have 2 notes. The latest are: Buy milk. Call the vet on Friday."
    assert (docs / FILE_NAME).read_text() == (
        "- 2026-10-07 10:45 — Call the vet on Friday.\n"
        "- 2026-10-07 10:45 — Buy milk.\n"
    )


def test_empty_text(docs):
    result = notes_mod._take_note_handler({"text": "   "})
    assert not result.ok and result.speech == "What should the note say?"


def test_dangerous_text_is_written_whole(docs):
    tricky = 'say "hi" $HOME `whoami`'
    result = notes_mod._take_note_handler({"text": tricky})
    assert result.ok and result.speech.startswith("I made a note: ")
    # The text is data in the file, never part of a shell command.
    assert (docs / FILE_NAME).read_text() == note_line(tricky, "2026-10-07 10:45") + "\n"


def test_open_notes(docs, monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, stdin=None, check=True):
        calls.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(notes_mod, "_run", fake_run)
    empty = notes_mod._open_notes_handler({})
    assert not empty.ok and empty.speech == "You have no notes yet."
    notes_mod._take_note_handler({"text": "call the vet"})
    opened = notes_mod._open_notes_handler({})
    assert opened.ok and opened.speech == "Opening your notes."
    assert any(argv[:2] == ["gio", "open"] for argv in calls)


def test_router():
    call = route("take a note: call the vet on Friday")
    assert call is not None and call.tool == "take_note" and call.args["text"] == "call the vet on Friday"
    for phrase in ("note that the rent is due", "write this down: buy milk", "jot that down buy eggs"):
        call = route(phrase)
        assert call is not None and call.tool == "take_note" and call.args["text"]
    for phrase in ("read my notes", "what's in my notes?", "do i have any notes", "show me my notes"):
        assert route(phrase).tool == "read_notes"
    for phrase in ("delete my last note", "remove the last note"):
        assert route(phrase).tool == "delete_last_note"
    assert route("open my notes").tool == "open_notes"
    assert route("open notes").tool == "open_notes"
    assert route("remind me to call the vet at 3pm").tool == "set_reminder"
    screenshot = route("take a screenshot")
    assert screenshot is None or screenshot.tool != "take_note"
    assert route("note") is None
