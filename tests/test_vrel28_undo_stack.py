"""Issue #197 finding 3 (task vrel28): repeated Undo must never make the read-back
disagree with the document (crhy/voxa#188).

The erase length of an undo comes from a stack of confirmed segments - never from
the newest segment's bookkeeping alone - and a segment leaves the stack only after
its deletion succeeded. Consecutive undos, an empty history and a failed deletion
are exercised against a simulated document: the read-back always matches what the
document holds.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import make_test_application
from test_agent_hearing import close_window  # noqa: F401 - the real MainWindow fixture

import voxa.agent.tools.typing as typing_mod
from voxa.agent.spoken_text import format_dictation
from voxa.dictation_history import DictationHistory


@pytest.fixture(scope="module")
def close_application():
    # This module's own application: a distinct id, so the hearing module's
    # close-order app stays the only one when both run in one session.
    return make_test_application("io.github.crhy.voxa.vrel28-undo")


class Document:
    """A simulated document: what the focused window's text field holds."""

    def __init__(self) -> None:
        self.text = ""

    def type(self, text: str) -> None:
        self.text += text

    def erase(self, count: int) -> None:
        if count <= 0:
            return
        self.text = self.text[: -count] if count < len(self.text) else ""


class EditRig:
    """The window's dictation wiring against a simulated document: every edit is
    serialized on the fake live session (which runs it at once, in order), and the
    erase can be made to fail to prove a failed deletion changes nothing."""

    def __init__(self, win, erase_fails: bool = False) -> None:
        self.document = Document()
        self.erase_calls: list[int] = []
        self.erase_fails = erase_fails
        history = DictationHistory(self.erase)
        win._dictation_history = history
        win._live_dictation = SimpleNamespace(
            partial=lambda text: None,
            final=lambda text, on_success=None: self.final(text, on_success),
            discard=lambda: None,
            edit=lambda action: action(),
        )
        win._external_dictation = True

    def erase(self, count: int) -> None:
        self.erase_calls.append(count)
        if self.erase_fails:
            raise RuntimeError("the window refused the backspace")
        self.document.erase(count)

    def final(self, text: str, on_success) -> None:
        # The live final pass makes the document say exactly the formatted text:
        # the correction runs first, and only a success is recorded afterwards.
        self.document.type(format_dictation(text))
        if on_success is not None:
            on_success()

    def dictate(self, win, text: str) -> None:
        win._dictate_external(text)


@pytest.fixture
def rigged(close_window):  # noqa: F811 - the imported fixture, by the name pytest resolves
    win = close_window
    typing_mod.LAST_DICTATED = ""
    yield win
    win._external_dictation = False
    typing_mod.LAST_DICTATED = ""


def test_consecutive_undos_keep_the_read_back_matching_the_document(rigged) -> None:
    """Astra's repro (issue #197): two dictated segments, then Undo twice. The
    second undo must erase the remaining segment - never zero backspaces - and the
    read-back must agree with the document at every step."""
    win = rigged
    rig = EditRig(win)

    rig.dictate(win, "buy milk")
    rig.dictate(win, "and eggs")
    assert rig.document.text == "buy milk and eggs "
    assert typing_mod.LAST_DICTATED == "buy milk and eggs "

    rig.dictate(win, "undo that")
    assert rig.document.text == "buy milk "
    assert typing_mod.LAST_DICTATED == "buy milk "

    rig.dictate(win, "undo that")
    assert rig.document.text == ""
    assert typing_mod.LAST_DICTATED == ""
    # The second undo erased a real segment, not zero characters.
    assert rig.erase_calls == [len("and eggs "), len("buy milk ")]


def test_an_undo_with_an_empty_history_erases_nothing(rigged) -> None:
    """An undo with nothing confirmed takes nothing back: no backspaces, no crash,
    and the read-back stays empty - it agrees with the (empty) session."""
    win = rigged
    rig = EditRig(win)

    rig.dictate(win, "undo that")
    assert rig.erase_calls == []
    assert rig.document.text == ""
    assert typing_mod.LAST_DICTATED == ""

    rig.dictate(win, "buy milk")
    rig.dictate(win, "undo that")
    assert rig.document.text == ""
    rig.dictate(win, "undo that")  # the history is empty now
    assert rig.document.text == ""
    assert typing_mod.LAST_DICTATED == ""
    assert rig.erase_calls == [len("buy milk ")]


def test_a_failed_deletion_keeps_the_segment_and_the_read_back(rigged) -> None:
    """When the backspace fails the segment stays on the stack: the document is
    unchanged and the read-back keeps speaking what the document still holds."""
    win = rigged
    rig = EditRig(win, erase_fails=True)

    rig.dictate(win, "buy milk")
    assert rig.document.text == "buy milk "
    assert typing_mod.LAST_DICTATED == "buy milk "

    rig.dictate(win, "undo that")  # the deletion fails
    assert rig.document.text == "buy milk "
    assert typing_mod.LAST_DICTATED == "buy milk "

    # The segment is still confirmed: once typing works again the undo succeeds.
    rig.erase_fails = False
    rig.dictate(win, "undo that")
    assert rig.document.text == ""
    assert typing_mod.LAST_DICTATED == ""


def test_the_read_back_is_the_joined_confirmed_segments(rigged) -> None:
    """The read-back speaks the whole session - every confirmed segment joined -
    and an undo takes the last segment back out of what it speaks."""
    win = rigged
    rig = EditRig(win)

    rig.dictate(win, "buy milk")
    rig.dictate(win, "and eggs")
    rig.dictate(win, "and cereal")
    assert typing_mod.LAST_DICTATED == "buy milk and eggs and cereal "
    assert rig.document.text == "buy milk and eggs and cereal "

    rig.dictate(win, "undo that")
    assert typing_mod.LAST_DICTATED == "buy milk and eggs "
    assert rig.document.text == "buy milk and eggs "