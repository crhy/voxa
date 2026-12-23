"""Task vx21: a matching note from the user's fact base is spoken AS HIS, first.

factsdb puts matching notes in front of the model (vd03b); the 0.8B brain mostly
ignored them. Now Voxa herself says them, attributed ("Your notes say: ..."),
before the model's answer continues as today - and the setting in Preferences
("Read my notes aloud when they match", on by default) turns that off again.
"""

from __future__ import annotations

import threading

import pytest
from test_query_controller import FakeClient, FakeHooks, _wait_for

from voxa import factsdb
from voxa.conversation import ConversationHistory
from voxa.factbase.db import FactDB
from voxa.query_controller import QueryController


@pytest.fixture()
def factbase(tmp_path, monkeypatch):
    """A private ~/factbase and a private model folder: no test ever reads or
    writes the real ones."""
    root = tmp_path / "factbase"
    monkeypatch.setenv("FACTBASE_DIR", str(root))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    root.mkdir(parents=True)
    return root


def write_notes(*lines: str) -> None:
    """The notes store directly: lines no rule could turn into a row."""
    db = FactDB(factsdb.user_db_path())
    for number, line in enumerate(lines, start=1):
        db.insert_note(line, source="notes-2026-12-05.txt", line=number)
    db.close()


class NoteHooks(FakeHooks):
    """The query controller's fake hooks with the vx21 setting on and the
    conversation open (the notes are read aloud when she answers aloud)."""

    def __init__(self, read_aloud: bool = True) -> None:
        super().__init__()
        self.conversation = True
        self._read_aloud = read_aloud

    def read_notes_aloud(self) -> bool:
        return self._read_aloud


class RecordingClient(FakeClient):
    """A fake backend that keeps the messages it was asked with."""

    def __init__(self, answer: str) -> None:
        super().__init__(answer=answer)
        self.seen_messages: list[dict[str, str]] = []

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.seen_messages = [dict(message) for message in (messages or [])]
        for chunk in self.chunks:
            on_chunk(chunk)
        return self.answer


def ask_with_notes(hooks: NoteHooks, answer: str) -> None:
    controller = QueryController(
        backend=lambda: FakeClient(answer=answer),
        ui=hooks,
        clock=lambda: 0.0,
        history=ConversationHistory("system", 8),
    )
    controller.ask(
        model="m",
        prompt="where does merlin keep his tools",
        messages=[{"role": "user", "content": "where does merlin keep his tools"}],
        heard="where does merlin keep his tools",
        generation=hooks.generation,
        cancel_event=threading.Event(),
    )
    assert _wait_for(lambda: any(call[0] == "task_end" for call in hooks.calls))


NOTE = "Merlin keeps his tools in the shed behind the house."
PREFIX = "Your notes say: Merlin keeps his tools in the shed behind the house."


def test_a_matching_note_is_quoted_as_his_own_note(factbase) -> None:
    write_notes(NOTE)
    prefix = factsdb.notes_prefix("where does merlin keep his tools")
    assert prefix == PREFIX
    # attributed to him, never a bare fact she claims; and no source tag spoken
    assert prefix.startswith("Your notes say:")
    assert "( from" not in prefix and ".txt" not in prefix


def test_a_question_no_note_answers_for_is_left_exactly_as_it_was(factbase) -> None:
    write_notes(NOTE)
    assert factsdb.notes_prefix("what is the capital of France") == ""
    assert factsdb.matching_notes("what is the capital of France") == []


def test_three_matching_notes_read_the_best_two(factbase) -> None:
    # scores against "where does merlin keep his tools": 3 / 2 / 1 meaningful words
    write_notes(
        "Merlin keeps his tools warm.",
        "Merlin did not keep the tools oiled.",
        "Merlin sleeps by the pond.",
    )
    prefix = factsdb.notes_prefix("where does merlin keep his tools")
    assert prefix == (
        "Your notes say: Merlin did not keep the tools oiled."
        " Your notes also say: Merlin keeps his tools warm."
    )
    assert "pond" not in prefix


def test_the_matching_note_is_spoken_first_and_the_answer_follows(factbase) -> None:
    write_notes(NOTE)
    hooks = NoteHooks()
    ask_with_notes(hooks, "In the shed behind the house.")
    spoken = [call for call in hooks.calls if call[0] == "speak"]
    assert spoken[0] == ("speak", PREFIX)
    assert ("answer", f"{PREFIX} In the shed behind the house.") in hooks.calls
    # her own answer follows the quote, not replaced by it
    assert ("speak", "In the shed behind the house.") in hooks.calls
    assert spoken[0][1] == PREFIX


def test_no_matching_note_spells_no_prefix_at_all(factbase) -> None:
    write_notes(NOTE)
    hooks = NoteHooks()
    controller = QueryController(
        backend=lambda: FakeClient(answer="Paris."),
        ui=hooks,
        clock=lambda: 0.0,
        history=ConversationHistory("system", 8),
    )
    controller.ask(
        model="m",
        prompt="what is the capital of France",
        messages=[{"role": "user", "content": "what is the capital of France"}],
        heard="what is the capital of France",
        generation=hooks.generation,
        cancel_event=threading.Event(),
    )
    assert _wait_for(lambda: any(call[0] == "task_end" for call in hooks.calls))
    assert not any(call[0] == "speak" and "notes say" in call[1] for call in hooks.calls)
    assert ("answer", "Paris.") in hooks.calls


def test_the_setting_off_leaves_the_query_unchanged(factbase) -> None:
    write_notes(NOTE)
    hooks = NoteHooks(read_aloud=False)
    ask_with_notes(hooks, "In the shed behind the house.")
    assert not any(call[0] == "speak" and "notes say" in call[1] for call in hooks.calls)
    assert ("answer", "In the shed behind the house.") in hooks.calls


def test_one_heard_turn_scans_the_fact_base_once_and_the_context_reaches_the_model(factbase, monkeypatch) -> None:
    """vrel22 (issue #148): the injection and the read-aloud in one turn share a single
    fact-base scan, and the stored context is what the model is actually asked with."""
    write_notes(NOTE)
    scanned: list[str] = []
    real_lookup = factsdb.fact_context

    def counting_lookup(question, db_path=None):
        scanned.append(question)
        return real_lookup(question, db_path)

    monkeypatch.setattr(factsdb, "fact_context", counting_lookup)
    hooks = NoteHooks()
    client = RecordingClient(answer="In the shed behind the house.")
    controller = QueryController(
        backend=lambda: client,
        ui=hooks,
        clock=lambda: 0.0,
        history=ConversationHistory("system", 8),
    )
    controller.ask(
        model="m",
        prompt="where does merlin keep his tools",
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "where does merlin keep his tools"},
        ],
        heard="where does merlin keep his tools",
        generation=hooks.generation,
        cancel_event=threading.Event(),
    )
    assert _wait_for(lambda: any(call[0] == "task_end" for call in hooks.calls))
    assert len(scanned) == 1, "the injection and the read-aloud must share one scan, not two"
    assert client.seen_messages[0]["role"] == "system"
    assert "Merlin keeps his tools" in client.seen_messages[-1]["content"]
