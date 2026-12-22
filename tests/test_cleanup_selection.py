from __future__ import annotations

import subprocess

from voxa.agent.intents import ToolCall, route
from voxa.agent.tools import textedit

DOCUMENT = {"scope": "document"}


def install(monkeypatch, saved, ctrl_c_values, model_out):
    state = [saved]
    writes: list[str] = []
    runs: list[list[str]] = []
    asked: list[list[dict[str, str]]] = []
    idx = [0]

    def read() -> str:
        return state[0]

    def write(text: str) -> None:
        writes.append(text)
        state[0] = text

    def fake_run(command, **kwargs):
        runs.append(list(command))
        if "ctrl+c" in command:
            state[0] = ctrl_c_values[min(idx[0], len(ctrl_c_values) - 1)]
            idx[0] += 1
        return subprocess.CompletedProcess(command, 0, "", "")

    def ask(messages):
        asked.append(messages)
        return model_out

    monkeypatch.setattr(textedit, "_run", fake_run)
    monkeypatch.setattr(textedit, "_active_window_id", lambda: "7")
    monkeypatch.setattr(textedit.time, "sleep", lambda s: None)
    monkeypatch.setattr(textedit, "read_clipboard", read)
    monkeypatch.setattr(textedit, "write_clipboard", write)
    monkeypatch.setattr(textedit, "ask_model", ask)
    return state, writes, runs, asked


def keys(runs):
    return [argv[-1] for argv in runs]


def test_selection_present(monkeypatch):
    state, writes, runs, _asked = install(monkeypatch, "clip", ["helo wrld"], "hello world")
    result = textedit.cleanup_text({})
    assert result.ok
    assert result.speech == "Selection edited for clarity."
    assert not any("ctrl+a" in argv for argv in runs)
    assert keys(runs) == ["ctrl+c", "ctrl+c", "ctrl+v"]  # the second copy checks that nothing changed
    assert writes == ["", "clip", "", "clip", "hello world", "clip"]
    assert state[0] == "clip"


def test_nothing_selected_never_widens_to_the_document(monkeypatch):
    state, _writes, runs, asked = install(monkeypatch, "clip", [""], "the whole document")
    result = textedit.cleanup_text({})
    assert not result.ok
    assert "select the text first" in result.speech.lower() and "whole document" in result.speech
    assert keys(runs) == ["ctrl+c"]
    assert asked == []
    assert state[0] == "clip"


def test_the_whole_document_when_asked_for(monkeypatch):
    state, _writes, runs, _asked = install(monkeypatch, "clip", ["the whole doc"], "the whole document")
    result = textedit.cleanup_text(DOCUMENT)
    assert result.ok
    assert result.speech == "Text edited for clarity."
    assert keys(runs) == ["ctrl+a", "ctrl+c", "ctrl+c", "ctrl+v"]
    assert state[0] == "clip"


def test_nonsense_from_the_model_changes_nothing(monkeypatch):
    for args in ({}, DOCUMENT):
        state, _writes, runs, _asked = install(
            monkeypatch, "clip", ["helo wrld"], "Sure! Here is the corrected text: hello world"
        )
        result = textedit.cleanup_text(args)
        assert result.ok
        assert result.speech == "I was not sure about my edit, so I left your text as it was."
        assert "ctrl+v" not in keys(runs)
        assert keys(runs)[-1] == ("Right" if args else "ctrl+c"), "a document is not left selected"
        assert state[0] == "clip"


def test_new_phrasings_route_to_cleanup():
    for phrase in ("clean up this selection", "fix the paragraph", "clean this up", "clean it up"):
        assert route(phrase) == ToolCall("cleanup_text", {})


def test_only_naming_the_document_asks_for_all_of_it():
    for phrase in ("clean up the whole document", "fix my entire document", "proofread the document", "clean up my email"):
        assert route(phrase) == ToolCall("cleanup_text", DOCUMENT), phrase
    for phrase in ("clean up the text", "fix the grammar", "proofread this", "clean up that paragraph"):
        assert route(phrase) == ToolCall("cleanup_text", {}), phrase
