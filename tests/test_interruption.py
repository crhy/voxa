"""Talking over her: nothing you say is lost (#231).

The window's real decision path and the real listener run here. Only the sound, the speech recognition and the
widgets are stand-ins.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_vfix8_yield import _window, _yield_outcome
from voxa.attribution import USER
from voxa.bargectl import INTERRUPT, BargeOutcome
from voxa.conversation import ConversationController

FRAME = 0.04
LOUD = 5000.0


def _sound(marker: int) -> bytes:
    """40 ms of loud sound that can be told apart from every other frame."""
    return np.full(int(16000 * FRAME), 4000 + marker, dtype="<i2").tobytes()


class _Recogniser:
    """Reads the markers back, so a test sees exactly which sound was recognised, in which order."""

    ready = True

    def __init__(self) -> None:
        self.passes: list[list[int]] = []

    def transcribe(self, pcm: bytes, *_args, **_kwargs) -> str:
        frames = np.frombuffer(pcm, dtype="<i2").reshape(-1, int(16000 * FRAME))
        markers = [int(frame[0]) - 4000 for frame in frames if frame[0] >= 4000]
        self.passes.append(markers)
        return " ".join(f"w{marker}" for marker in markers)


@pytest.fixture
def listener():
    heard: list[str] = []
    recogniser = _Recogniser()
    controller = ConversationController(
        wake_whisper=recogniser, prompt_whisper=recogniser, language="en", wake_word="voxa", threshold=450,
        silence_ms=200, max_segment_seconds=20.0, early_silence_ms=100, voice_detector=False,
        on_woken=lambda: None, on_prompt=heard.append, on_status=lambda _text: None, on_error=pytest.fail,
    )
    controller.mute()  # she is speaking
    controller.heard, controller.recogniser = heard, recogniser
    yield controller
    controller.stop()


def _outcome(action: str) -> BargeOutcome:
    if action == "first sound":
        return _yield_outcome()
    return BargeOutcome(action=INTERRUPT, onset=True, generation=0, level=0.6, onset_audio_ms=400.0,
                        heard="no the", raw="no the", source=USER)


@pytest.mark.parametrize("action", ["first sound", "words"])
def test_the_words_that_stop_her_reach_the_request(listener, action) -> None:
    win = _window()
    win.conversation = listener
    listener.start()
    listener.mute()  # her answer begins
    win.assistant = SimpleNamespace(barge_in=lambda _token: True, token=lambda: 0)
    win._toast = lambda _text: None
    win._note_reply_start("Here is a long answer.")
    for _ in range(20):
        listener.feed(bytes(1280), 0.0)
    for marker in range(1, 13):  # "No, the", while she still speaks
        listener.feed(_sound(marker), LOUD)
    if action == "words":
        listener.note_onset(level_floor=1000.0, onset_audio_ms=400.0)
        listener.candidate_text()
        for marker in range(13, 17):  # spoken while those first words were being recognised
            listener.feed(_sound(marker), LOUD)
    listener.recogniser.passes.clear()

    win._apply_barge_decision(_outcome(action))

    first = 17 if action == "words" else 13
    for marker in range(first, first + 10):  # "other one", with the microphone open
        listener.feed(_sound(marker), LOUD)
    deadline = time.monotonic() + 5.0
    while not listener.heard and time.monotonic() < deadline:
        listener.feed(bytes(1280), 0.0)
        time.sleep(FRAME)
    assert listener.heard == [" ".join(f"w{marker}" for marker in range(1, first + 10))]


def test_no_frame_is_lost_or_doubled_while_the_microphone_opens(listener) -> None:
    listener.feed(_sound(0), LOUD)
    listener.note_onset(level_floor=1000.0)
    talking = threading.Thread(target=lambda: [listener.feed(_sound(n), LOUD) for n in range(1, 2000)])
    talking.start()
    listener.give_floor(words_judged=False)
    talking.join()
    queued = [int(np.frombuffer(listener.queue.get()[0], dtype="<i2")[0]) - 4000 for _ in range(listener.queue.qsize())]
    assert queued == list(range(2000))


def test_words_left_from_an_earlier_check_are_not_put_in_the_users_mouth(listener) -> None:
    listener.feed(_sound(1), LOUD)
    listener.note_onset(level_floor=1000.0)
    assert listener.candidate_text() == "w1"
    listener.give_floor(words_judged=False)
    assert listener.take_turn_prefix()[0] == ""
