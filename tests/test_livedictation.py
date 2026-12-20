"""Live dictation: words appear while the user talks; the end of the utterance corrects them."""

from __future__ import annotations

from voxa.livedictation import LiveDictation


class Screen:
    """What a focused text field would show after the typed keystrokes."""

    def __init__(self) -> None:
        self.text = ""
        self.ops: list[tuple[str, object]] = []

    def type(self, s: str) -> None:
        self.ops.append(("type", s))
        self.text += s

    def erase(self, n: int) -> None:
        self.ops.append(("erase", n))
        self.text = self.text[:-n] if n else self.text


def _live(wake: str = "voxa") -> tuple[LiveDictation, Screen]:
    screen = Screen()
    return LiveDictation(screen.type, screen.erase, wake_word=wake), screen


def test_words_appear_while_talking_once_two_passes_agree() -> None:
    live, screen = _live()
    live.partial("This is")  # first pass: nothing has been confirmed yet
    assert screen.text == ""
    live.partial("This is the part")  # "This is" agreed by two passes
    assert screen.text == "This is "
    live.partial("This is the part of the show")
    assert screen.text == "This is the part "


def test_the_end_of_the_sentence_fixes_what_was_typed() -> None:
    live, screen = _live()
    live.partial("I wonder why it lacks")
    live.partial("I wonder why it lacks so much")
    assert screen.text == "I wonder why it lacks "
    live.final("I wonder why it lags so much when I first start talking.")
    assert screen.text == "I wonder why it lags so much when I first start talking. "
    # Only the changed tail was redone ("cks " -> "gs ..."), not the whole sentence.
    erased = sum(n for op, n in screen.ops if op == "erase")
    assert 0 < erased <= len("lacks ")


def test_a_final_that_matches_types_only_the_rest() -> None:
    live, screen = _live()
    live.partial("The dictation seems")
    live.partial("The dictation seems almost")
    live.final("The dictation seems almost perfect.")
    assert screen.text == "The dictation seems almost perfect. "
    assert not any(op == "erase" for op, _ in screen.ops)


def test_the_next_sentence_starts_fresh() -> None:
    live, screen = _live()
    live.partial("First one")
    live.partial("First one here")
    live.final("First one here.")
    live.partial("Second")
    live.partial("Second sentence")
    assert screen.text == "First one here. Second "


def test_command_words_are_never_typed_early() -> None:
    live, screen = _live()
    for text in ("Stop", "Stop dictating", "Stop dictating."):
        live.partial(text)
    assert screen.text == ""
    live.partial("Voxa what")
    live.partial("Voxa what time")
    assert screen.text == ""  # her name starts a command, not text


def test_a_command_takes_back_what_its_utterance_typed() -> None:
    live, screen = _live()
    screen.text = "Earlier sentence. "
    live.partial("Send the report")
    live.partial("Send the report now")
    assert screen.text == "Earlier sentence. Send the report "
    assert live.discard() == len("Send the report ")
    assert screen.text == "Earlier sentence. "


def test_a_settled_word_that_changes_form_waits_for_the_final_pass() -> None:
    live, screen = _live()
    live.partial("hello world")
    live.partial("hello world again")
    assert screen.text == "hello world "
    live.partial("Hello, world again")  # punctuation reshaped the typed words
    assert screen.text == "hello world "  # never rewritten mid-sentence
    live.final("Hello, world again.")
    assert screen.text == "Hello, world again. "


def test_a_partial_that_lands_after_the_final_pass_changes_nothing() -> None:
    """Task vdict2 (issue #188 step 2): a partial pass started before the segment
    ended can land after the final pass corrected the sentence. Its text is stale -
    the final pass is newer - so it must not retype anything over the correction."""
    live, screen = _live()
    live.partial("the cat sat on the")
    live.partial("the cat sat on the mat and slept all afternoon")
    assert screen.text == "the cat sat on the "
    live.final("the cat sat on the mat and slept all afternoon.")
    assert screen.text == "the cat sat on the mat and slept all afternoon. "
    # The stale partial pass lands now, after the final pass: nothing happens.
    live.partial("the cat sat on the mat and slept")
    assert screen.text == "the cat sat on the mat and slept all afternoon. "
