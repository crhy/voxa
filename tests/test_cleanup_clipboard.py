from __future__ import annotations

import subprocess
from pathlib import Path

from voxa.agent.tools import textedit


def make_clipboard(initial: str):
    state = [initial]
    writes: list[str] = []

    def read() -> str:
        return state[0]

    def write(text: str) -> None:
        writes.append(text)
        state[0] = text

    return state, writes, read, write


def install(monkeypatch, saved: str, window_text: str, edited: str | None = None):
    state, writes, read, write = make_clipboard(saved)
    runs: list[list[str]] = []
    asked: list[list[dict[str, str]]] = []

    def fake_run(command, stdin=None, check=True):
        runs.append(list(command))
        if "ctrl+c" in command:
            state[0] = window_text
        return subprocess.CompletedProcess(command, 0, "", "")

    def ask(messages):
        asked.append(messages)
        return edited

    monkeypatch.setattr(textedit, "_run", fake_run)
    monkeypatch.setattr(textedit, "_active_window_id", lambda: "7")
    monkeypatch.setattr(textedit.time, "sleep", lambda s: None)
    monkeypatch.setattr(textedit, "read_clipboard", read)
    monkeypatch.setattr(textedit, "write_clipboard", write)
    if edited is not None:
        monkeypatch.setattr(textedit, "ask_model", ask)
    return state, writes, runs, asked


def keys(runs: list[list[str]]) -> list[str]:
    return [argv[-1] for argv in runs]


def test_happy_path(monkeypatch):
    saved = "Hello worlde"
    state, writes, runs, asked = install(monkeypatch, saved, saved, "Hello world")
    result = textedit.cleanup_text({})
    assert result.ok
    assert result.speech == "Selection edited for clarity."
    assert state[0] == saved
    assert writes == ["", saved, "", saved, "Hello world", saved]
    assert keys(runs) == ["ctrl+c", "ctrl+c", "ctrl+v"]
    assert all("xclip" not in argv for argv in runs)
    assert len(asked) == 1


def test_empty_window(monkeypatch):
    saved = "saved clipboard"
    state, writes, runs, asked = install(monkeypatch, saved, "", "unused")
    result = textedit.cleanup_text({"scope": "document"})
    assert not result.ok
    assert result.speech == "I could not read any text in that window."
    assert state[0] == saved
    assert writes == ["", saved]
    assert asked == []


def test_model_returns_preamble(monkeypatch):
    saved = "Some text here."
    state, writes, runs, asked = install(monkeypatch, saved, saved, "Sure! Here is your text: Some text here.")
    result = textedit.cleanup_text({})
    assert result.ok
    assert result.speech == "I was not sure about my edit, so I left your text as it was."
    assert state[0] == saved
    assert writes == ["", saved]
    assert "ctrl+v" not in keys(runs)


def test_model_returns_much_longer(monkeypatch):
    saved = "Some text here."
    state, writes, runs, asked = install(monkeypatch, saved, saved, saved * 5)
    result = textedit.cleanup_text({})
    assert result.ok
    assert result.speech == "I was not sure about my edit, so I left your text as it was."
    assert state[0] == saved
    assert writes == ["", saved]
    assert "ctrl+v" not in keys(runs)


def test_hooks_missing(monkeypatch):
    result = textedit.cleanup_text({})
    assert not result.ok
    assert result.speech == "I cannot reach the clipboard here."
    assert textedit.read_clipboard is None
    assert textedit.write_clipboard is None


def test_no_xclip_in_source():
    assert "xclip" not in Path("voxa/agent/tools/textedit.py").read_text()


class Desktop:
    """Two editor windows, a clipboard and a keyboard."""

    def __init__(self, monkeypatch, *, copy_after: int = 0):
        self.selected = {"notes": "helo wrld", "chat": ""}
        self.focus = "notes"
        self.clipboard = "older copy"
        self.pasted: list[tuple[str, str]] = []
        self.pressed: list[str] = []
        self.reviewed: list[str] = []
        self.copy_after, self._waiting = copy_after, None
        self.while_editing = lambda: None
        self.paste_fails = False
        for name, value in {
            "_run": self.run, "_active_window_id": lambda: self.focus, "read_clipboard": lambda: self.clipboard,
            "write_clipboard": self.write, "ask_model": self.ask, "show_review": self.reviewed.append,
        }.items():
            monkeypatch.setattr(textedit, name, value)
        monkeypatch.setattr(textedit.time, "sleep", self.sleep)

    def write(self, text: str) -> None:
        self.clipboard = text

    def run(self, command, **_kwargs):
        key = command[-1]
        self.pressed.append(key)
        if key == "ctrl+c" and self.selected[self.focus]:
            self._waiting = [self.copy_after, self.selected[self.focus]]
            self.sleep(0)
        elif key == "ctrl+v":
            if self.paste_fails:
                raise subprocess.CalledProcessError(1, command)
            self.pasted.append((self.focus, self.clipboard))

    def sleep(self, _seconds: float) -> None:
        if self._waiting is not None:
            self._waiting[0] -= 1
            if self._waiting[0] < 0:
                self.clipboard, self._waiting = self._waiting[1], None

    def ask(self, _messages) -> str:
        self.while_editing()
        return "hello world"


def test_a_slow_copy_is_waited_for_and_never_selects_everything(monkeypatch):
    desktop = Desktop(monkeypatch, copy_after=20)  # a second; the old limit was 0.25 s
    assert textedit.cleanup_text({}).speech == "Selection edited for clarity."
    assert desktop.pasted == [("notes", "hello world")]
    assert "ctrl+a" not in desktop.pressed
    assert desktop.clipboard == "older copy"


def test_an_edit_never_lands_in_another_window(monkeypatch):
    desktop = Desktop(monkeypatch)
    desktop.while_editing = lambda: setattr(desktop, "focus", "chat")
    result = textedit.cleanup_text({})
    assert desktop.pasted == []
    assert desktop.reviewed == ["hello world"]
    assert "another window" in result.speech and "did not change anything" in result.speech
    assert desktop.clipboard == "older copy"


def test_an_edit_is_kept_back_when_the_selection_or_the_text_changed(monkeypatch):
    for now in ("", "helo wrld and more", "another tab"):
        desktop = Desktop(monkeypatch)
        desktop.while_editing = lambda now=now, desktop=desktop: desktop.selected.update(notes=now)
        result = textedit.cleanup_text({})
        assert desktop.pasted == [], now
        assert desktop.reviewed == ["hello world"]
        assert "has changed" in result.speech


def test_nothing_is_pasted_when_the_window_cannot_be_told(monkeypatch):
    desktop = Desktop(monkeypatch)
    monkeypatch.setattr(textedit, "_active_window_id", lambda: "")
    textedit.cleanup_text({})
    assert desktop.pasted == [] and desktop.reviewed == ["hello world"]


def test_a_failed_paste_is_not_repeated(monkeypatch):
    desktop = Desktop(monkeypatch)
    desktop.paste_fails = True
    result = textedit.cleanup_text({})
    assert desktop.pressed.count("ctrl+v") == 1
    assert desktop.reviewed == ["hello world"]
    assert result.speech.startswith("I could not paste my edit.")
    assert desktop.clipboard == "older copy"


def test_what_the_user_copies_meanwhile_stays_on_the_clipboard(monkeypatch):
    def succeed() -> str:
        return "hello world"

    def fail() -> str:
        raise RuntimeError("the model stopped")

    for answer, pasted in ((succeed, 1), (fail, 0)):
        desktop = Desktop(monkeypatch)

        def ask(_messages, desktop=desktop, answer=answer) -> str:
            desktop.clipboard = "newer copy"
            return answer()

        monkeypatch.setattr(textedit, "ask_model", ask)
        textedit.cleanup_text({})
        assert len(desktop.pasted) == pasted
        assert desktop.clipboard == "newer copy"


def test_a_copy_made_while_the_paste_lands_is_kept(monkeypatch):
    desktop = Desktop(monkeypatch)
    run = desktop.run

    def paste_then_copy(command, **kwargs):
        run(command, **kwargs)
        if command[-1] == "ctrl+v":
            desktop.clipboard = "newest copy"

    monkeypatch.setattr(textedit, "_run", paste_then_copy)
    textedit.cleanup_text({})
    assert desktop.pasted == [("notes", "hello world")]
    assert desktop.clipboard == "newest copy"


def test_a_document_that_was_not_edited_is_deselected_but_no_other_window_is_touched(monkeypatch):
    desktop = Desktop(monkeypatch)
    desktop.while_editing = lambda: desktop.selected.update(notes="changed meanwhile")
    textedit.cleanup_text({"scope": "document"})
    assert desktop.pasted == [] and desktop.pressed[-1] == "Right"
    desktop = Desktop(monkeypatch)
    desktop.while_editing = lambda: setattr(desktop, "focus", "chat")
    textedit.cleanup_text({"scope": "document"})
    assert desktop.pasted == [] and "Right" not in desktop.pressed
