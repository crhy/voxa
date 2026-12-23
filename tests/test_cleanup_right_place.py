"""An edit only ever replaces the text it was made from (#189)."""

from __future__ import annotations

import subprocess

import pytest

from voxa.agent.intents import ToolCall, route
from voxa.agent.tools import textedit


class Desktop:
    """Two windows, a clipboard and a keyboard."""

    def __init__(self) -> None:
        self.window = "editor"
        self.selected = {"editor": "helo wrld", "chat": ""}
        self.clipboard = "mine"
        self.keys: list[tuple[str, str]] = []
        self.while_thinking = lambda: None
        self.asked = 0
        self.copy_delay = 0
        self.pending: str | None = None

    def read(self) -> str:
        if self.pending is not None:
            self.copy_delay -= 1
            if self.copy_delay <= 0:
                self.clipboard, self.pending = self.pending, None
        return self.clipboard

    def write(self, text: str) -> None:
        self.clipboard = text

    def run(self, command, **_kwargs):
        if "getactivewindow" in command:
            return subprocess.CompletedProcess(command, 0, self.window, "")
        key = command[-1]
        self.keys.append((self.window, key))
        if key == "ctrl+c" and self.selected[self.window]:
            if self.copy_delay:
                self.pending = self.selected[self.window]
            else:
                self.clipboard = self.selected[self.window]
        return subprocess.CompletedProcess(command, 0, "", "")

    def ask(self, _messages) -> str:
        self.asked += 1
        self.while_thinking()
        return "hello world"

    def pastes(self) -> int:
        return sum(key == "ctrl+v" for _window, key in self.keys)


@pytest.fixture
def desktop(monkeypatch) -> Desktop:
    desk = Desktop()
    monkeypatch.setattr(textedit, "_run", desk.run)
    monkeypatch.setattr(textedit, "read_clipboard", desk.read)
    monkeypatch.setattr(textedit, "write_clipboard", desk.write)
    monkeypatch.setattr(textedit, "ask_model", desk.ask)
    monkeypatch.setattr(textedit, "COPY_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(textedit.time, "sleep", lambda _seconds: None)
    return desk


def test_a_steady_selection_is_replaced_once(desktop) -> None:
    assert textedit.cleanup_text({}).ok
    assert desktop.pastes() == 1
    assert desktop.clipboard == "mine"


def test_nothing_selected_never_grows_to_the_whole_document(desktop) -> None:
    desktop.selected["editor"] = ""
    result = textedit.cleanup_text({})
    assert not result.ok
    assert result.speech == textedit.NOTHING_SELECTED
    assert desktop.asked == 0
    assert desktop.keys == [("editor", "ctrl+c")]
    assert desktop.clipboard == "mine"


def test_a_slow_copy_is_waited_for(desktop) -> None:
    desktop.copy_delay = 8
    assert textedit.cleanup_text({}).ok
    assert ("editor", "ctrl+a") not in desktop.keys
    assert desktop.pastes() == 1


@pytest.mark.parametrize("scope", [{}, {"scope": "document"}])
def test_another_window_gets_no_keys_at_all(desktop, scope) -> None:
    desktop.while_thinking = lambda: setattr(desktop, "window", "chat")
    result = textedit.cleanup_text(scope)
    assert not result.ok
    assert [key for window, key in desktop.keys if window == "chat"] == []
    assert desktop.clipboard == "hello world"
    assert "clipboard" in result.speech


@pytest.mark.parametrize("now", ["", "another sentence", "helo wrld, and more"])
def test_a_changed_selection_is_not_pasted_over(desktop, now) -> None:
    desktop.while_thinking = lambda: desktop.selected.update(editor=now)
    assert not textedit.cleanup_text({}).ok
    assert desktop.pastes() == 0


def test_an_unknown_window_is_not_pasted_into(desktop) -> None:
    desktop.window = ""
    desktop.selected[""] = "helo wrld"
    assert not textedit.cleanup_text({}).ok
    assert desktop.pastes() == 0


@pytest.mark.parametrize("moved", [False, True])
def test_something_copied_while_waiting_is_kept(desktop, moved) -> None:
    def busy() -> None:
        desktop.clipboard = "copied just now"
        if moved:
            desktop.window = "chat"

    desktop.while_thinking = busy
    assert textedit.cleanup_text({}).ok is not moved
    assert desktop.clipboard == "copied just now"


def test_something_copied_while_waiting_survives_a_model_error(desktop) -> None:
    def fail() -> None:
        desktop.clipboard = "copied just now"
        raise RuntimeError("model gone")

    desktop.while_thinking = fail
    try:
        textedit.cleanup_text({})
    except RuntimeError:
        pass
    assert desktop.clipboard == "copied just now"
    assert desktop.pastes() == 0


@pytest.mark.parametrize("words", ["clean up the whole document", "fix the document", "proofread the entire text"])
def test_the_whole_document_has_to_be_asked_for(words) -> None:
    assert route(words) == ToolCall("cleanup_text", {"scope": "document"})


@pytest.mark.parametrize("words", ["clean this up", "fix the text", "proofread this", "clean up my email"])
def test_everything_else_means_the_selection(words) -> None:
    assert route(words) == ToolCall("cleanup_text", {})
