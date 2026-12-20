"""Issue #197 finding 2 (task vrel28): dictation must never type in the wrong window.

The partial callback used to go live while the asynchronous destination switch was
still running, so input went to whichever window had focus - and a failed switch
left dictation active over the wrong window. The guard holds every edit until the
requested window is confirmed, tracks its identity, and pauses the run when focus
moves before an edit runs: unrelated windows receive no keystrokes at all.
"""

from __future__ import annotations

import threading
import time

from voxa.dictation_focus import DictationFocusGuard


class Desk:
    """The focused window, driven by the test; every keystroke lands on the window
    that has focus at that moment, recorded under that window's name."""

    def __init__(self) -> None:
        self.focus = "unrelated"
        self.keystrokes: dict[str, list[str]] = {}

    def active(self) -> str:
        return self.focus

    def type_into_focused(self, text: str) -> None:
        self.keystrokes.setdefault(self.focus, []).append(text)


class Harness:
    """A guard whose drain replays the held partials by typing them into whichever
    window has focus - exactly what the window wires up for a live dictation run."""

    def __init__(self) -> None:
        self.desk = Desk()
        self.guard = DictationFocusGuard(active_window_id=self.desk.active, drain=self.drain)
        self.drained: list[tuple[str, tuple]] = []

    def drain(self) -> None:
        for op, args in self.guard.take():
            self.drained.append((op, args))
            if op == "partial":
                self.desk.type_into_focused(args[0])

    def close(self) -> None:
        self.guard.close()


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_input_is_buffered_until_the_requested_window_is_confirmed() -> None:
    """A slow focus change: while the destination switch is in flight the run is
    held, so the window that has focus right now receives nothing."""
    h = Harness()
    try:
        h.guard.begin()  # the switch to the destination is in flight
        assert h.guard.ready() is False

        h.guard.hold("partial", "hello")
        assert h.guard.take() == [("partial", ("hello",))]
        assert h.drained == []  # nothing may be typed while the switch is pending
        assert h.desk.keystrokes == {}

        h.desk.focus = "target-app"
        h.guard.confirm()
        assert h.guard.ready() is True
        assert _wait_until(lambda: h.drained == [("partial", ("hello",))]), (
            "the held input was never released"
        )
        assert h.desk.keystrokes.get("target-app") == ["hello"]
        assert h.desk.keystrokes.get("unrelated") is None
    finally:
        h.close()


def test_a_failed_switch_never_types_anything() -> None:
    """A failed destination switch retires the run: the held input is dropped and
    no keystroke ever reaches any window."""
    h = Harness()
    try:
        h.guard.begin()
        h.guard.hold("partial", "hello")

        h.guard.fail()
        assert h.guard.ready() is False
        assert h.guard.take() == []
        assert h.drained == []
        time.sleep(0.4)  # give a watcher a chance to (wrongly) resume
        assert h.drained == []
        assert h.desk.keystrokes == {}
    finally:
        h.close()


def test_a_window_switch_mid_sentence_pauses_the_run() -> None:
    """Focus moving away from the confirmed window mid-sentence pauses the run:
    the unrelated window receives no keystrokes, and the held input resumes on
    the confirmed window when focus returns."""
    h = Harness()
    try:
        h.guard.begin()
        h.desk.focus = "target-app"
        h.guard.confirm()
        assert h.guard.ready() is True

        # Mid-sentence the user switches to an unrelated window.
        h.desk.focus = "unrelated"
        assert h.guard.ready() is False
        h.guard.hold("partial", " world")
        assert h.guard.take() == [("partial", (" world",))]

        # The unrelated window has received nothing; the run resumes when focus returns.
        assert h.desk.keystrokes.get("unrelated") is None
        h.desk.focus = "target-app"
        assert _wait_until(lambda: h.drained == [("partial", (" world",))]), (
            "the run never resumed when focus returned"
        )
        assert h.guard.ready() is True
        assert h.desk.keystrokes.get("unrelated") is None
    finally:
        h.close()


def test_the_watcher_resumes_a_paused_run_without_a_new_call() -> None:
    """The guard polls on its own while input is held: a run paused by a focus
    change resumes when focus returns, with no further call from the user."""
    h = Harness()
    try:
        h.guard.begin()
        h.desk.focus = "target-app"
        h.guard.confirm()
        h.desk.focus = "unrelated"
        h.guard.hold("partial", " world")
        time.sleep(0.1)
        assert h.drained == []  # still paused: focus is on the wrong window

        h.desk.focus = "target-app"  # focus returns; the watcher must notice by itself
        assert _wait_until(lambda: h.drained == [("partial", (" world",))]), (
            "the watcher never resumed the run"
        )
    finally:
        h.close()


def test_a_closed_guard_never_resumes() -> None:
    h = Harness()
    h.guard.begin()
    h.guard.hold("partial", "hello")
    h.close()
    h.desk.focus = "target-app"
    h.guard.confirm()
    time.sleep(0.4)
    assert h.drained == []
    assert h.desk.keystrokes == {}


def test_no_keystroke_reaches_an_unrelated_window_while_the_switch_runs() -> None:
    """The window's full pattern with a slow switch: the destination switch is in
    flight while the user dictates - the unrelated window (the one that has focus
    during the switch) receives no keystrokes, and everything lands on the
    confirmed window once the switch completes."""
    h = Harness()
    try:
        h.guard.begin()
        released = threading.Event()

        def dictate() -> None:
            h.guard.hold("partial", "hello ")
            released.wait(5.0)
            h.guard.hold("partial", "world")

        thread = threading.Thread(target=dictate, name="dictator")
        thread.start()

        time.sleep(0.2)
        assert h.desk.keystrokes == {}, "the unrelated window received keystrokes during the switch"
        assert h.drained == []

        h.desk.focus = "target-app"
        h.guard.confirm()
        released.set()  # the "switch completed": the dictator finishes its sentence
        thread.join(5.0)
        assert _wait_until(lambda: len(h.drained) == 2), "the held dictation never finished"
        assert h.desk.keystrokes.get("unrelated") is None
        assert h.desk.keystrokes.get("target-app") == ["hello ", "world"]
    finally:
        h.close()