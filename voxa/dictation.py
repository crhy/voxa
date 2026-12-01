from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator

from .transcription import WhisperService

PRE_ROLL_BYTES = int(0.6 * 16000) * 2  # 0.6 s of 16 kHz 16-bit audio kept before the first loud moment
DICTATION_CHUNK_SECONDS = 6.0


def segment_stream(
    input_queue: queue.Queue[tuple[bytes, float] | None],
    stop_event: threading.Event,
    *,
    threshold: int,
    silence_seconds: float,
    max_segment_seconds: float | Callable[[], float],
    idle_timeout_seconds: float | None = None,
    on_idle_timeout: Callable[[], None] | None = None,
    trailing_silence_seconds: float | None = None,
    early_silence_seconds: float | None = None,
    early_check: Callable[[bytes], bool] | None = None,
    is_voice: Callable[[bytes, float], bool] | None = None,
) -> Iterator[bytes]:
    """Yield PCM segments split at speech pauses from a live audio queue.

    Pulls ``(pcm, level)`` pairs fed by an audio capture callback and yields
    a complete segment once a pause (or the max segment length) is reached.
    If ``idle_timeout_seconds`` elapses with no speech at all, ``on_idle_timeout``
    fires and the generator ends (without touching ``stop_event``, so callers
    decide what ending idle means for them).

    If ``trailing_silence_seconds`` elapses after the first voice in the stream,
    the pending segment (if it contains voice) is yielded and the generator ends
    on its own; ``on_idle_timeout`` is not called for this case. ``None`` (the
    default) keeps the behaviour unchanged.

    If ``early_silence_seconds`` and ``early_check`` are both given, then once a
    pause reaches ``early_silence_seconds`` (before the full ``silence_seconds``
    boundary) ``early_check`` is called once for that pause with the audio heard
    so far; if it returns True the segment is yielded immediately. The check
    runs at most once per pause, and a new burst of voice arms it again.

    If ``is_voice`` is given it replaces the ``level >= threshold`` loudness rule:
    a chunk counts as voice only when ``level >= threshold / 2`` (so pure silence
    stays cheap) and ``is_voice(pcm, level)`` returns True.

    ``max_segment_seconds`` may be a callable, read on every chunk, so a mode
    switched on mid-utterance (dictation) applies to the segment already in progress.
    """
    segment = bytearray()
    heard_voice = False
    heard_any_voice = False
    last_voice = time.monotonic()
    last_any_voice = last_voice
    early_checked = False

    while not stop_event.is_set():
        try:
            item = input_queue.get(timeout=0.25)
        except queue.Empty:
            item = None
        now = time.monotonic()

        if item is None:
            if stop_event.is_set():
                break
        else:
            pcm, level = item
            segment.extend(pcm)
            if is_voice is not None:
                voiced = level >= threshold / 2 and is_voice(pcm, level)
            else:
                voiced = level >= threshold
            if voiced:
                heard_voice = True
                heard_any_voice = True
                last_voice = now
                last_any_voice = now
                early_checked = False

        duration = len(segment) / (16000 * 2)
        # Require a little recorded content before treating a pause as a
        # boundary; scale it with the silence setting so short pauses cut
        # sooner instead of accumulating toward the max-segment cutoff.
        min_content = min(0.8, max(0.3, silence_seconds / 2.0))
        if (
            early_check is not None
            and early_silence_seconds is not None
            and heard_voice
            and duration >= min_content
            and not early_checked
            and now - last_voice >= early_silence_seconds
        ):
            early_checked = True
            if early_check(bytes(segment)):
                yield bytes(segment)
                segment = bytearray()
                heard_voice = False
                last_voice = now
                early_checked = False
        pause_ready = heard_voice and duration >= min_content and now - last_voice >= silence_seconds
        limit = max_segment_seconds() if callable(max_segment_seconds) else max_segment_seconds
        max_ready = heard_voice and duration >= limit
        if pause_ready or max_ready:
            yield bytes(segment)
            segment = bytearray()
            heard_voice = False
            last_voice = now

        if not heard_voice and duration > 2.0:
            # Keep the last moments instead of emptying the buffer: a soft first syllable ("Vo…")
            # that arrived just before the buffer was emptied was lost with it.
            del segment[:-PRE_ROLL_BYTES]

        if (
            trailing_silence_seconds is not None
            and heard_any_voice
            and now - last_any_voice > trailing_silence_seconds
        ):
            if heard_voice and segment:
                yield bytes(segment)
            return

        if idle_timeout_seconds is not None and now - last_any_voice > idle_timeout_seconds:
            if on_idle_timeout is not None:
                on_idle_timeout()
            return

    if heard_voice and segment:
        yield bytes(segment)


class DictationController:
    """Segments live PCM around speech pauses and transcribes off the UI thread."""

    IDLE_TIMEOUT_SECONDS = 15.0

    def __init__(
        self,
        whisper: WhisperService,
        *,
        language: str,
        threshold: int,
        silence_ms: int,
        max_segment_seconds: float,
        wake_word: str = "Voxa",
        on_text: Callable[[str], None],
        on_status: Callable[[str], None],
        on_auto_stop: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> None:
        self.whisper = whisper
        self.language = language
        self.wake_word = wake_word
        self.threshold = threshold
        self.silence_seconds = silence_ms / 1000.0
        # Dictation should put text on screen while somebody is still speaking.
        # The general command limit can be much longer, so cap only this mode.
        self.max_segment_seconds = min(max_segment_seconds, DICTATION_CHUNK_SECONDS)
        self.on_text = on_text
        self.on_status = on_status
        self.on_auto_stop = on_auto_stop
        self.on_error = on_error
        self.queue: queue.Queue[tuple[bytes, float] | None] = queue.Queue(maxsize=80)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="dictation-worker", daemon=True)
        self.thread.start()

    def feed(self, pcm: bytes, level: float) -> None:
        if self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait((pcm, level))
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait((pcm, level))
            except queue.Full:
                pass

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass

    def _on_idle_timeout(self) -> None:
        if self.stop_event.is_set():
            return
        self.on_status("No speech detected; dictation stopped.")
        self.on_auto_stop()

    def _run(self) -> None:
        for segment in segment_stream(
            self.queue,
            self.stop_event,
            threshold=self.threshold,
            silence_seconds=self.silence_seconds,
            max_segment_seconds=self.max_segment_seconds,
            idle_timeout_seconds=self.IDLE_TIMEOUT_SECONDS,
            on_idle_timeout=self._on_idle_timeout,
        ):
            self._flush(segment)

    def _flush(self, segment: bytes) -> None:
        if not segment or self.stop_event.is_set():
            return
        self.on_status("Transcribing…")
        try:
            from . import spellings
            from .vocabulary import build_hint, refresh_app_names

            hint = build_hint(refresh_app_names(), self.wake_word, people=spellings.names())
            text = self.whisper.transcribe(segment, self.language, hint)
        except Exception as exc:  # noqa: BLE001 - worker boundary
            if not self.stop_event.is_set():
                self.on_error(str(exc))
            return
        if text and not self.stop_event.is_set():
            self.on_text(text)
