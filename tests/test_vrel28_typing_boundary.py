"""Issue #197 finding 1 (task vrel28): a typing timeout must never erase pre-existing
text (crhy/voxa#174). The failed chunk's length is an upper bound, never an exact
deletion count: finalization and discard must not backspace beyond the confirmed
inserted text. When the boundary is unknown the session pauses editing and the
recoverable text stays on screen - the original prefix survives every combination
of zero/partial/full insertion, with and without a reported count, for both
finalization and discard.
"""

from __future__ import annotations

import pytest

from voxa.livedictation import LiveDictation

PRE = "KEEP:"


class Screen:
    """A focused text field holding pre-existing text plus whatever dictation typed."""

    def __init__(self, prefix: str = "") -> None:
        self.text = prefix
        self.prefix = prefix

    def type(self, s: str) -> None:
        self.text += s

    def erase(self, n: int) -> None:
        self.text = self.text[:-n] if n else self.text


class LandedTimeout(TimeoutError):
    """A timed-out xdotool type that reports how much of the chunk reached the screen."""

    def __init__(self, landed: int) -> None:
        super().__init__("xdotool type timed out mid-chunk")
        self.landed = landed


class ChunkTyper:
    """Stands in for xdotool (issue #174): the first run lands ``lands`` characters -
    zero, partial or all of the chunk - and then times out, with or without reporting
    the count; every later run lands in full."""

    def __init__(self, screen: Screen, lands: int, report: bool) -> None:
        self.screen = screen
        self.lands = lands
        self.report = report
        self.timed_out = False

    def __call__(self, text: str) -> None:
        if not self.timed_out:
            self.timed_out = True
            self.screen.type(text[: self.lands])
            if self.report:
                raise LandedTimeout(self.lands)
            raise TimeoutError("xdotool type timed out mid-chunk")
        self.screen.type(text)


def _dictate_through_timeout(lands: int, report: bool) -> tuple[LiveDictation, Screen]:
    """Astra's repro (issue #197): ``KEEP:`` on screen, ``hello`` agreed by two
    passes, the typing run lands ``lands`` characters and then times out."""
    screen = Screen(PRE)
    live = LiveDictation(ChunkTyper(screen, lands, report), screen.erase)
    live.partial("hello")  # first pass: nothing has been agreed yet
    with pytest.raises(TimeoutError):
        live.partial("hello")  # second pass agrees "hello " and times out mid-chunk
    return live, screen


@pytest.mark.parametrize("lands", [0, 2, 6], ids=["zero", "partial", "full"])
@pytest.mark.parametrize("report", [True, False], ids=["no-count", "count"])
@pytest.mark.parametrize("finalize", [True, False], ids=["discard", "finalize"])
def test_the_original_prefix_survives_the_timeout(lands: int, report: bool, finalize: bool) -> None:
    live, screen = _dictate_through_timeout(lands, report)
    if finalize:
        live.final("hello")
    else:
        live.discard()
    assert screen.text.startswith(PRE), (
        f"lands={lands} report={report} finalize={finalize}: {screen.text!r}"
    )


def test_a_reported_count_recovers_the_exact_sentence() -> None:
    """Astra's repro with the boundary known: the recovery lands exactly ``KEEP:hello``."""
    live, screen = _dictate_through_timeout(2, report=True)
    live.final("hello")
    assert screen.text == "KEEP:hello "


def test_a_failed_chunk_is_never_backspaced_as_an_exact_count() -> None:
    """The upper bound of the failed chunk may not become the deletion count: with
    no reported count the session erases only what it can prove it inserted."""
    live, screen = _dictate_through_timeout(2, report=False)
    live.final("hello")
    # The original prefix is intact and the recoverable fragment "he" is preserved
    # or the sentence re-typed - either way nothing of "KEEP:" may be gone.
    assert screen.text.startswith(PRE)
    assert "he" in screen.text or screen.text == "KEEP:hello "

@pytest.mark.parametrize("lands", [0, 2, 6])
@pytest.mark.parametrize("finish", ["final", "discard"])
def test_worker_never_counts_an_unknown_chunk_after_more_typing(lands, finish):
    from threading import Event

    from voxa.livedictation import LiveDictationSession

    screen = Screen(PRE)
    errors = []
    done = Event()
    worker = LiveDictationSession(ChunkTyper(screen, lands, False), screen.erase, on_error=errors.append)
    try:
        for text in ("hello", "hello", "hello world", "hello world"):
            worker.partial(text)
        if finish == "final":
            worker.final("hello world")
        else:
            worker.discard()
        worker.edit(done.set)
        assert done.wait(3)
    finally:
        worker.close()
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
    assert screen.text == PRE + "hello "[:lands] + ("hello world " if finish == "final" else "")


def test_later_reported_timeout_cannot_confirm_an_earlier_unknown_chunk():
    screen = Screen(PRE)
    counts = iter([None, 2])

    def type_chunk(text):
        landed = next(counts)
        if landed is None:
            raise TimeoutError()
        screen.type(text[:landed])
        raise LandedTimeout(landed)

    live = LiveDictation(type_chunk, screen.erase)
    for text in ("hello", "hello world"):
        live.partial(text)
        with pytest.raises(TimeoutError):
            live.partial(text)
    assert live.discard() == 2
    assert screen.text == PRE
