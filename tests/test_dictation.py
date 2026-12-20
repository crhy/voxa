from __future__ import annotations

import queue
import threading
import time

import pytest

from voxa.conversation import ConversationController
from voxa.dictation import DICTATION_CHUNK_SECONDS, DictationController, segment_stream

LOUD_CHUNK = (b"\x00\x10" * 1000, 1000.0)  # 2000 bytes, above any test threshold
QUIET_CHUNK = (b"\x00\x00" * 1000, 0.0)


def test_segment_stream_yields_one_segment_after_a_pause() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(10):
        q.put(LOUD_CHUNK)

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.3,
        )
    )

    assert len(segments) == 1
    assert len(segments[0]) == 10 * len(LOUD_CHUNK[0])


def test_segment_stream_ignores_audio_below_threshold() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(5):
        q.put(QUIET_CHUNK)

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.3,
        )
    )

    assert segments == []


def test_segment_stream_stops_immediately_when_stop_event_is_set() -> None:
    q: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    stop_event.set()

    segments = list(
        segment_stream(
            q,
            stop_event,
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
        )
    )

    assert segments == []


def test_segment_stream_calls_on_idle_timeout() -> None:
    q: queue.Queue = queue.Queue()
    called = threading.Event()

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.2,
            on_idle_timeout=called.set,
        )
    )

    assert segments == []
    assert called.is_set()


def test_segment_stream_ends_after_trailing_silence_without_stop_event() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(5):
        q.put(LOUD_CHUNK)
    for _ in range(5):
        q.put(QUIET_CHUNK)

    stop_event = threading.Event()
    segments = list(
        segment_stream(
            q,
            stop_event,
            threshold=500,
            silence_seconds=5.0,
            max_segment_seconds=10.0,
            trailing_silence_seconds=0.3,
        )
    )

    assert len(segments) == 1
    assert len(segments[0]) == 10 * len(LOUD_CHUNK[0])
    assert not stop_event.is_set()


class StoppingTranscriber:
    """Sets the controller's stop event mid-"transcription"."""

    def __init__(self, controller: DictationController) -> None:
        self.controller = controller

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        self.controller.stop()
        return "hello there"


def test_stop_during_transcription_drops_text_callback() -> None:
    texts: list[str] = []
    controller = DictationController(
        whisper=object(),
        language="en",
        threshold=500,
        silence_ms=100,
        max_segment_seconds=5.0,
        on_text=texts.append,
        on_status=lambda _status: None,
        on_auto_stop=lambda: None,
        on_error=lambda _error: None,
    )
    controller.whisper = StoppingTranscriber(controller)

    controller.start()
    for _ in range(10):
        controller.feed(*LOUD_CHUNK)
    for _ in range(5):
        controller.feed(*QUIET_CHUNK)
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)

    assert texts == []


class BlockingTranscriber:
    """Holds the worker inside a transcription until released, reproducing a dictation
    stuck in a long pass when stop()/a restart arrives (issue #173)."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.block = threading.Event()

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        self.entered.set()
        self.block.wait(5.0)
        return ""


def _live_dictation_workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate()
            if t.name == "dictation-worker" and t.is_alive()]


def test_double_start_stop_never_doubles_the_worker() -> None:
    """Issue #173: the old stop() returned without joining and the old start() overwrote
    self.thread unconditionally, so a restart could stack a SECOND dictation-worker on top of
    one still inside a long transcription - both then sharing the queue and the stop event.
    The handle must survive until the worker is really gone, and a restart must wait for the
    old worker to exit rather than double up."""
    controller = DictationController(
        whisper=BlockingTranscriber(),
        language="en",
        threshold=500,
        silence_ms=100,
        max_segment_seconds=5.0,
        on_text=lambda _text: None,
        on_status=lambda _status: None,
        on_auto_stop=lambda: None,
        on_error=lambda _error: None,
    )
    controller.start()
    for _ in range(10):
        controller.feed(*LOUD_CHUNK)
    for _ in range(5):
        controller.feed(*QUIET_CHUNK)
    assert controller.whisper.entered.wait(3.0), \
        "the worker never reached the blocking transcription"

    # stop() while the worker is blocked: the join times out and the handle must stay.
    controller.stop()
    assert controller.thread is not None and controller.thread.is_alive(), \
        "stop() must keep the thread handle while the worker is still inside a long call"
    assert len(_live_dictation_workers()) == 1

    # Restart: release the blocked worker, then start again. Exactly one worker may exist.
    controller.whisper.block.set()
    controller.start()
    assert len(_live_dictation_workers()) == 1, \
        f"a restart stacked a second worker: {len(_live_dictation_workers())} alive"
    controller.stop()
    assert len(_live_dictation_workers()) == 0


def test_dictation_caps_long_general_command_segments() -> None:
    controller = DictationController(
        whisper=object(),
        language="en",
        threshold=500,
        silence_ms=100,
        max_segment_seconds=20.0,
        on_text=lambda _text: None,
        on_status=lambda _status: None,
        on_auto_stop=lambda: None,
        on_error=lambda _error: None,
    )

    assert controller.max_segment_seconds == DICTATION_CHUNK_SECONDS


def test_early_check_ends_segment_before_full_silence() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(10):
        q.put(LOUD_CHUNK)
    for _ in range(5):
        q.put(QUIET_CHUNK)

    calls: list[int] = []

    def early_check(segment: bytes) -> bool:
        calls.append(len(segment))
        return True

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=5.0,
            max_segment_seconds=10.0,
            idle_timeout_seconds=0.3,
            early_silence_seconds=0.3,
            early_check=early_check,
        )
    )

    assert len(segments) == 1
    assert len(segments[0]) == 15 * len(LOUD_CHUNK[0])
    assert len(calls) == 1


def test_early_check_false_runs_to_full_silence() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(10):
        q.put(LOUD_CHUNK)
    for _ in range(5):
        q.put(QUIET_CHUNK)

    calls: list[int] = []

    def early_check(segment: bytes) -> bool:
        calls.append(len(segment))
        return False

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.3,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.3,
            early_silence_seconds=0.05,
            early_check=early_check,
        )
    )

    assert len(segments) == 1
    assert len(segments[0]) == 15 * len(LOUD_CHUNK[0])
    assert len(calls) == 1


def test_early_check_called_once_per_pause() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(10):
        q.put(LOUD_CHUNK)
    for _ in range(5):
        q.put(QUIET_CHUNK)

    calls: list[int] = []

    def early_check(segment: bytes) -> bool:
        calls.append(len(segment))
        return False

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.3,
            early_silence_seconds=0.05,
            early_check=early_check,
        )
    )

    assert len(segments) == 1
    assert len(calls) == 1


def test_without_early_parameters_timing_is_unchanged() -> None:
    q: queue.Queue = queue.Queue()
    for _ in range(10):
        q.put(LOUD_CHUNK)

    segments = list(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=0.1,
            max_segment_seconds=5.0,
            idle_timeout_seconds=0.3,
        )
    )

    assert len(segments) == 1
    assert len(segments[0]) == 10 * len(LOUD_CHUNK[0])



def test_segment_stream_reads_a_callable_max_segment_on_every_chunk() -> None:
    """Dictation switched on mid-utterance caps the segment already in progress."""
    q: queue.Queue = queue.Queue()
    for _ in range(40):
        q.put(LOUD_CHUNK)
    chunk_seconds = len(LOUD_CHUNK[0]) / 32000
    reads = []

    def limit() -> float:
        reads.append(1)
        # A long command limit for the first chunks, then the short dictation one.
        return 30.0 if len(reads) <= 3 else 6 * chunk_seconds

    segment = next(
        segment_stream(
            q,
            threading.Event(),
            threshold=500,
            silence_seconds=5.0,
            max_segment_seconds=limit,
        )
    )
    assert len(segment) == 6 * len(LOUD_CHUNK[0])


def _seg_probe_steps(probe, verdict_calls) -> list[float]:
    """Feed one voiced second, then silence; return (t, completed_len) per step."""
    from voxa.dictation import SpeechSegmenter
    from voxa.endpoint import EndpointPolicy

    seg = SpeechSegmenter(threshold=500, silence_seconds=0.7, max_segment_seconds=10.0,
                          endpoint_probe=probe, endpoint_policy=EndpointPolicy("default"))
    chunk = b"\x02\x00" * 1600  # 100 ms of int16 samples
    completed_at: list[float] = []
    t = 0.0
    for _ in range(10):
        seg.step(chunk, 600.0, t)
        t += 0.1
    for _ in range(28):
        out = seg.step(b"\x00\x00" * 1600, 100.0, t)
        if out is not None:
            completed_at.append(t)
            break
        t += 0.1
    return completed_at


def test_endpoint_probe_true_ends_at_the_complete_floor() -> None:
    calls: list[int] = []

    def probe(segment: bytes) -> bool:
        calls.append(len(segment))
        return True

    assert _seg_probe_steps(probe, calls) == [pytest.approx(1.4)]  # 0.5 s floor, not 0.7
    assert len(calls) == 1  # 250 ms trigger into the pause


def test_endpoint_probe_false_holds_until_the_incomplete_wait() -> None:
    calls: list[int] = []

    def probe(segment: bytes) -> bool:
        calls.append(len(segment))
        return False

    assert _seg_probe_steps(probe, calls) == [pytest.approx(2.9)]  # 2.0 s incomplete floor
    assert len(calls) == 1


def test_endpoint_probe_none_keeps_the_silence_floor() -> None:
    calls: list[int] = []

    def probe(segment: bytes) -> None:
        calls.append(len(segment))
        return None

    assert _seg_probe_steps(probe, calls) == [pytest.approx(1.6)]  # the 0.7 s the app already had
    assert len(calls) == 1


def test_endpoint_probe_reruns_on_each_new_pause() -> None:
    calls: list[int] = []

    def probe(segment: bytes) -> bool:
        calls.append(len(segment))
        return False

    from voxa.dictation import SpeechSegmenter
    from voxa.endpoint import EndpointPolicy

    seg = SpeechSegmenter(threshold=500, silence_seconds=0.7, max_segment_seconds=10.0,
                          endpoint_probe=probe, endpoint_policy=EndpointPolicy("default"))
    chunk = b"\x02\x00" * 1600
    t = 0.0
    for _ in range(10):
        seg.step(chunk, 600.0, t)
        t += 0.1
    for _ in range(4):  # 0.4 s pause: trigger fires, False holds the turn open
        seg.step(b"\x00\x00" * 1600, 100.0, t)
        t += 0.1
    for _ in range(3):  # the user resumes
        seg.step(chunk, 600.0, t)
        t += 0.1
    for _ in range(4):  # second pause: the probe runs again
        seg.step(b"\x00\x00" * 1600, 100.0, t)
        t += 0.1
    assert len(calls) == 2


def test_segment_stream_hands_the_growing_utterance_to_on_partial_before_the_pause() -> None:
    # Live dictation: the words are read while the user is still talking.
    q: queue.Queue = queue.Queue()
    for _ in range(20):  # 20 x 2000 bytes = 1.25 s of 16 kHz audio, no pause yet
        q.put(LOUD_CHUNK)
    partials: list[int] = []
    stop_event = threading.Event()

    def on_partial(pending: bytes) -> None:
        partials.append(len(pending))
        if len(partials) >= 3:
            stop_event.set()

    list(
        segment_stream(
            q,
            stop_event,
            threshold=500.0,
            silence_seconds=10.0,
            max_segment_seconds=30.0,
            on_partial=on_partial,
            partial_every_seconds=0.0,
        )
    )
    assert len(partials) >= 3
    assert partials == sorted(partials) and len(set(partials)) == len(partials)  # it grows
    assert partials[0] >= 12800  # at least 0.4 s before the first pass


class _GatedWhisper:
    """Records every transcribe call with its mode. The first command-mode pass and
    every dictation-mode pass block on a gate the test releases, so a test can watch
    the final pass start while a partial pass is still running."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.calls: list[str] = []
        self.command_entered = threading.Event()
        self.dictation_entered = threading.Event()
        self.command_gate = threading.Event()
        self.dictation_gate = threading.Event()
        self._command_passes = 0

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "",
                   mode: str = "command") -> str:
        self.calls.append(mode)
        if mode == "dictation":
            self.dictation_entered.set()
            assert self.dictation_gate.wait(5)
        else:
            self._command_passes += 1
            if self._command_passes == 1:
                self.command_entered.set()
                assert self.command_gate.wait(5)
        return self.texts.get(mode, "")


def _dictating_controller(whisper: _GatedWhisper, on_partial_text) -> ConversationController:
    controller = ConversationController(
        wake_whisper=whisper,
        prompt_whisper=whisper,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        max_segment_seconds=5.0,
        voice_detector=False,
        on_woken=lambda: None,
        on_prompt=lambda _text: None,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller.hold_prompt()
    controller.on_partial_text = on_partial_text
    return controller


def test_the_dictation_final_pass_never_waits_behind_a_running_partial() -> None:
    """Task vdict2 (issue #188 cause 3): the field report's 1.4-8.5 s outliers were
    final passes waiting behind the live dictation partials on the model. Once the
    segment ends the final pass owns the model: no new partial starts, and the final
    pass - decoded with the dictation profile - runs while the one partial already
    in flight finishes on its own."""
    whisper = _GatedWhisper({"command": "a live partial", "dictation": "the final sentence"})
    controller = _dictating_controller(whisper, lambda _text: None)

    controller._dictation_partial(b"\x00\x00" * 1600)  # a partial is reading the utterance
    assert whisper.command_entered.wait(5)

    # The segment ends: the final pass owns the model from here on.
    controller._final_pass_pending.set()
    controller._final_generation += 1

    # A new partial must not start while the final pass is owed the model.
    controller._dictation_partial(b"\x00\x00" * 1600)
    assert whisper.calls == ["command"]

    final = threading.Thread(
        target=controller._transcribe,
        args=(b"\x00\x00" * 1600, whisper),
        kwargs={"hint": "Apps: Pluma."},
        daemon=True,
    )
    final.start()
    # The final pass starts while the partial is still running - it never waits behind it.
    assert whisper.dictation_entered.wait(5)
    assert whisper.calls == ["command", "dictation"]

    whisper.dictation_gate.set()
    final.join(5)
    whisper.command_gate.set()  # the in-flight partial finishes on its own
    deadline = time.monotonic() + 5
    while controller._partial_running.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)

    # The final pass is done: the next utterance's partial passes may run again.
    controller._final_pass_pending.clear()
    controller._dictation_partial(b"\x00\x00" * 1600)
    deadline = time.monotonic() + 5
    while len(whisper.calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert whisper.calls == ["command", "dictation", "command"]


def test_a_partial_that_lands_after_the_segment_ended_is_dropped() -> None:
    """Task vdict2 (issue #188 step 2): a partial pass started before the segment
    ended is retired when it lands - its generation is older than the final pass's -
    so its text never reaches the typed output and the final sentence survives."""
    whisper = _GatedWhisper({"command": "a stale partial", "dictation": "the final sentence"})
    typed: list[str] = []
    controller = _dictating_controller(whisper, typed.append)

    controller._dictation_partial(b"\x00\x00" * 1600)
    assert whisper.command_entered.wait(5)

    # The segment ends while the partial is still reading the utterance.
    controller._final_pass_pending.set()
    controller._final_generation += 1

    whisper.command_gate.set()  # let the stale partial land
    deadline = time.monotonic() + 5
    while controller._partial_running.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert typed == []  # the stale partial's text is dropped: the final pass is newer

    whisper.dictation_gate.set()  # the final pass runs straight through
    text = controller._transcribe(b"\x00\x00" * 1600, whisper, hint="Apps: Pluma.")
    assert text == "the final sentence"  # the final pass's text is delivered
