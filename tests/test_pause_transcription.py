from __future__ import annotations

import threading
import time

from voxa.conversation import ConversationController
from voxa.dictation import SpeechSegmenter

LOUD_CHUNK = (b"\x00\x10" * 1000, 1000.0)  # 2000 bytes, above any test threshold
QUIET_CHUNK = (b"\x00\x00" * 1000, 0.0)


def wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def make_segmenter(calls: list[bytes], early_check=lambda _segment: False) -> SpeechSegmenter:
    return SpeechSegmenter(
        threshold=500,
        silence_seconds=0.7,
        max_segment_seconds=10.0,
        early_silence_seconds=0.3,
        early_check=early_check,
        pause_transcribe=lambda segment: calls.append(segment),
    )


def test_pause_hook_fires_once_per_pause_with_the_pending_audio() -> None:
    calls: list[bytes] = []
    seg = make_segmenter(calls)
    t = 0.0
    for _ in range(10):
        seg.step(LOUD_CHUNK[0], LOUD_CHUNK[1], t)
        t += 0.02
    for _i in range(1, 16):  # silence 0.02..0.30: the hook starts at the early floor
        seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], t)
        t += 0.02
    # One call with the pending segment (the silence chunks consumed up to the
    # early floor are part of it),
    assert len(calls) == 1
    assert calls[0].startswith(LOUD_CHUNK[0] * 10)
    assert len(calls[0]) == 25 * len(LOUD_CHUNK[0])
    # and staying in the same pause never fires it again.
    for _ in range(20):
        seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], t)
        t += 0.02
    assert len(calls) == 1


def test_pause_hook_stays_quiet_before_the_early_floor() -> None:
    calls: list[bytes] = []
    seg = make_segmenter(calls)
    seg.step(LOUD_CHUNK[0], LOUD_CHUNK[1], 0.0)
    for i in range(1, 15):  # silence 0.02..0.28, below the 0.3 early floor
        seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], i * 0.02)
    assert calls == []


def test_pause_hook_refires_for_a_rearmed_pause_with_the_longer_segment() -> None:
    calls: list[bytes] = []
    seg = make_segmenter(calls)
    t = 0.0
    for _ in range(10):
        seg.step(LOUD_CHUNK[0], LOUD_CHUNK[1], t)
        t += 0.02
    for _ in range(15):
        seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], t)
        t += 0.02
    for _ in range(5):
        seg.step(LOUD_CHUNK[0], LOUD_CHUNK[1], t)
        t += 0.02
    for _ in range(15):
        seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], t)
        t += 0.02
    assert len(calls) == 2
    assert len(calls[1]) > len(calls[0])


def test_pause_hook_skipped_when_the_early_check_completes_the_turn() -> None:
    calls: list[bytes] = []
    seg = make_segmenter(calls, early_check=lambda _segment: True)
    t = 0.0
    for _ in range(10):
        seg.step(LOUD_CHUNK[0], LOUD_CHUNK[1], t)
        t += 0.02
    completed = None
    for _ in range(15):
        completed = seg.step(QUIET_CHUNK[0], QUIET_CHUNK[1], t)
        t += 0.02
    assert completed is not None
    assert calls == []


class FakePromptWhisper:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str, str]] = []
        self.started = threading.Event()

    def transcribe(self, pcm_s16le: bytes, language: str = "en", hint: str = "") -> str:
        self.calls.append((pcm_s16le, language, hint))
        self.started.set()
        return "the capital of france is paris"


def make_controller(prompt: FakePromptWhisper) -> ConversationController:
    return ConversationController(
        wake_whisper=object(),
        prompt_whisper=prompt,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=700,
        voice_detector=False,
        max_segment_seconds=5.0,
        on_woken=lambda: None,
        on_prompt=lambda _text: None,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )


def test_pause_pass_is_reused_for_the_audio_it_covers_plus_trailing_silence() -> None:
    prompt = FakePromptWhisper()
    controller = make_controller(prompt)  # silence_ms=700: the cap is 0.5 s of trailing silence
    segment = b"\x00\x10" * 500  # the audio as it stood at the early pause

    controller._pause_transcribe(segment)
    assert prompt.started.wait(2.0)
    turn = segment + b"\x00\x00" * 4000  # plus 0.25 s of trailing silence
    assert controller._take_pause_transcription(turn, "en", "") == \
        "the capital of france is paris"
    assert len(prompt.calls) == 1
    # The take clears the cache either way: the same turn cannot reuse it twice.
    assert controller._take_pause_transcription(turn, "en", "") is None

    controller._pause_transcribe(segment)
    assert wait_for(lambda: len(prompt.calls) == 2)
    # A turn that kept 1.25 s more audio than the pause floor could add is a
    # different utterance: the pause text does not cover it and must not be used.
    long_turn = segment + b"\x00\x00" * 20000
    assert controller._take_pause_transcription(long_turn, "en", "") is None


def test_pause_pass_waits_for_an_in_flight_pass_instead_of_running_it_again() -> None:
    prompt = FakePromptWhisper()
    release = threading.Event()

    def slow_transcribe(pcm_s16le: bytes, language: str = "en", hint: str = "") -> str:
        prompt.calls.append((pcm_s16le, language, hint))
        prompt.started.set()
        release.wait(2.0)
        return "capital of france: paris"

    prompt.transcribe = slow_transcribe  # type: ignore[method-assign]
    controller = make_controller(prompt)
    segment = b"\x01\x20" * 400

    controller._pause_transcribe(segment)
    assert prompt.started.wait(2.0)  # the pass has started but not finished
    taken: list[str | None] = []
    worker = threading.Thread(
        target=lambda: taken.append(controller._take_pause_transcription(segment, "en", "")),
    )
    worker.start()
    assert worker.is_alive()  # the wait is the point: no second pass was started
    release.set()
    worker.join(3.0)
    assert taken == ["capital of france: paris"]
    assert len(prompt.calls) == 1


def test_only_one_partial_pass_is_in_flight_at_a_time() -> None:
    prompt = FakePromptWhisper()
    release = threading.Event()

    def slow_transcribe(pcm_s16le, language="en", hint=""):
        prompt.calls.append((pcm_s16le, language, hint))
        release.wait(5.0)
        return "capital of france is paris"

    prompt.transcribe = slow_transcribe  # type: ignore[method-assign]
    controller = make_controller(prompt)
    controller._pause_transcribe(b"\x00" * 100)
    assert wait_for(lambda: len(prompt.calls) == 1)
    # A second pause re-arms while the first pass is still running: it must not
    # queue a second pass, because the whole-utterance pass waits behind them all.
    controller._pause_transcribe(b"\x00" * 200)
    assert len(controller._pause_transcriptions) == 1
    release.set()
    assert wait_for(lambda: all(e["event"].is_set() for e in controller._pause_transcriptions.values()))
    controller._pause_transcribe(b"\x00" * 300)  # the first finished: a new pass may run
    assert wait_for(lambda: len(prompt.calls) == 2)


def test_pause_transcribe_is_gated_off_for_dictation_and_stop() -> None:
    prompt = FakePromptWhisper()
    controller = make_controller(prompt)
    controller.keep_prompt = True
    controller._pause_transcribe(b"\x00\x10" * 100)
    assert controller._pause_transcriptions == {}

    controller.keep_prompt = False
    controller.stop()
    controller._pause_transcribe(b"\x00\x10" * 100)
    assert controller._pause_transcriptions == {}
