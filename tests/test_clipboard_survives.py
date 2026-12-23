"""A failed step never costs the user what was on the clipboard (#218)."""

import subprocess

import pytest

from voxa.agent.tools import textedit


@pytest.fixture
def clipboard(monkeypatch):
    held = ["my important text"]
    monkeypatch.setattr(textedit, "read_clipboard", lambda: held[0])
    monkeypatch.setattr(textedit, "write_clipboard", lambda text: held.__setitem__(0, text))
    monkeypatch.setattr(textedit, "ask_model", lambda _messages: "edited")
    monkeypatch.setattr(textedit.time, "sleep", lambda _seconds: None)
    return held


@pytest.mark.parametrize("tool", [textedit.read_selection, textedit.summarize_selection, textedit.cleanup_text])
def test_a_missing_tool_leaves_the_clipboard_alone(clipboard, monkeypatch, tool) -> None:
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("xdotool")

    monkeypatch.setattr(textedit, "_run", missing)
    with pytest.raises(FileNotFoundError):
        tool({})
    assert clipboard == ["my important text"]


def test_a_paste_that_times_out_leaves_the_clipboard_alone(clipboard, monkeypatch) -> None:
    def run(command, **_kwargs):
        if command[-1] == "getactivewindow":
            return subprocess.CompletedProcess(command, 0, "77", "")
        if command[-1] == "ctrl+c":
            clipboard[0] = "selected paragraph"
        if command[-1] == "ctrl+v":
            raise TimeoutError("xdotool")

    monkeypatch.setattr(textedit, "_run", run)
    monkeypatch.setattr(textedit, "clean_in_pieces", lambda text, _ask: ("better text", 1, 1))
    with pytest.raises(TimeoutError):
        textedit.cleanup_text({})
    assert clipboard == ["my important text"]
