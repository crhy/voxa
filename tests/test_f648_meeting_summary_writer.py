"""The summary writer is wired into the window (f648; crhy/voxa#65 remainder).

The handler path (record a meeting note from a recording) now asks the installed
brain for the summary paragraph through ``meeting_notes.ask_model``; the window
is what installs it. Offline only: a fake ask_model, a fake transcriber, a dict
store - no model server, no network, no mic.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import voxa
from voxa.agent import meeting_notes as archive
from voxa.agent.meeting_notes import parse
from voxa.agent.tools import meeting_notes as notes

SAMPLE = (
    "Dana: We agreed to book the dentist on Friday.\n"
    "Me: OK, and we'll use the cheaper crown.\n"
    "Dana: I'll call the office back about the insurance.\n"
)

AI_SUMMARY = "The pair settled the dental plan and the insurance call."

SAVED_SPEECH = (
    "I saved Dentist call in your meeting notes: 2 decisions and 1 action item. "
    "The transcript stays on this machine. Dana and Me spoke."
)


def _stub_store(monkeypatch) -> dict:
    store = {"content": ""}
    monkeypatch.setattr(notes, "_read", lambda: store["content"])
    monkeypatch.setattr(notes, "_write", lambda content: store.__setitem__("content", content))
    monkeypatch.setattr(notes, "_locate", lambda name, folder: "/home/rhy/Documents/Dentist call.mp3")
    monkeypatch.setattr(notes, "transcriber", lambda pcm: SAMPLE)
    return store


def test_the_handler_saves_the_brains_paragraph(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)
    asked: list[dict] = []

    def brain(messages: list[dict]) -> str:
        asked.extend(messages)
        return AI_SUMMARY

    monkeypatch.setattr(notes, "ask_model", brain)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert result.speech == SAVED_SPEECH
    saved = parse(store["content"])[0]
    assert saved.summary == AI_SUMMARY
    assert notes.SUMMARY_PROMPT in asked[0]["content"]
    assert SAMPLE.strip() in asked[1]["content"]
    # The decisions and the action items still come from the sentence rules.
    assert saved.decisions == ("We agreed to book the dentist on Friday.", "OK, and we'll use the cheaper crown.")
    assert saved.actions == ("I'll call the office back about the insurance.",)


def test_without_a_brain_the_record_is_byte_for_byte_the_sentence_rules(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)
    monkeypatch.setattr(notes, "ask_model", None)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert result.speech == SAVED_SPEECH
    assert store["content"] == archive.record("Dentist call", date.today(), SAMPLE)
    assert parse(store["content"])[0].summary == ""


def test_a_raising_brain_falls_back_and_never_corrupts_the_record(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)

    def down(messages: list[dict]) -> str:
        raise RuntimeError("the brain is down")

    monkeypatch.setattr(notes, "ask_model", down)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert result.speech == SAVED_SPEECH
    assert store["content"] == archive.record("Dentist call", date.today(), SAMPLE)
    saved = parse(store["content"])[0]
    assert saved.summary == ""
    assert saved.decisions == ("We agreed to book the dentist on Friday.", "OK, and we'll use the cheaper crown.")
    assert saved.actions == ("I'll call the office back about the insurance.",)


def test_window_py_wires_the_meeting_notes_brain() -> None:
    source = (Path(voxa.__file__).parent / "window.py").read_text(encoding="utf-8")
    assert "meeting_notes.ask_model = lambda messages: textedit.ask_model(messages)" in source
    import_block = source.split("from .agent.tools import (")[1].split(")")[0]
    assert "meeting_notes," in import_block