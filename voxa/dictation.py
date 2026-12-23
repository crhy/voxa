from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator

from .transcription import WhisperService
from .voicedetect import SILERO_TRAILING_PAD_MS

PRE_ROLL_BYTES = int(0.6 * 16000) * 2  # 0.6 s of 16 kHz 16-bit audio kept before the first loud moment
DICTATION_CHUNK_SECONDS = 6.0
# Roadmap task 6: the shortest gap the caller treats as the end of a turn. Silero's off-threshold
# plus this 200 ms trailing pad keep a soft last syllable or a mid-word breath from cutting the
# utterance short and eating the user's last word (premature_cutoff_rate).
TRAILING_PAD_SECONDS = SILERO_TRAILING_PAD_MS / 1000.0
# Speech waits here while a slow computer transcribes. 80 chunks were one to three seconds, and everything
# after that was dropped without a word (#216). This is a minute at the shortest chunk (10 ms), about 6 MB.
AUDIO_QUEUE_CHUNKS = 6000



class SpeechSegmenter:
    """The per-chunk state of :func:`segment_stream`, split out so a file-driven caller
    can drive the same speech-pause rules with its own clock (roadmap B2: the hearing
    bench replays WAV files faster than real time and must segment exactly as the live
    app does, without sleeping).

    ``step(pcm, level, now)`` takes one chunk plus the clock reading the caller took for
    it and returns the segment completed by that chunk, or ``None``. The live queue,
    the stop event and the two wall-clock timeouts stay in :func:`segment_stream`.
    """

    def __init__(
        self,
        *,
        threshold: int,
        silence_seconds: float,
        max_segment_seconds: float | Callable[[], float],
        early_silence_seconds: float | None = None,
        early_check: Callable[[bytes], bool] | None = None,
        is_voice: Callable[[bytes, float], bool] | None = None,
        endpoint_probe: Callable[[bytes], bool | None] | None = None,
        endpoint_policy: object = None,
        pause_transcribe: Callable[[bytes], None] | None = None,
        on_vad_end: Callable[[], None] | None = None,
    ) -> None:
        self.threshold = threshold
        self.silence_seconds = silence_seconds
        self.max_segment_seconds = max_segment_seconds
        self.early_silence_seconds = early_silence_seconds
        self.early_check = early_check
        self.is_voice = is_voice
        # issue #69 (task vs01): once a pause reaches the early floor, the prompt model may
        # already read the pending turn: ``pause_transcribe`` gets the audio heard so far once
        # per pause and decides nothing - a caller that ends the turn on exactly this audio
        # spares the wait for the same pass after the endpoint.
        self.pause_transcribe = pause_transcribe
        # Roadmap task 9: the acoustic endpoint decision. ``endpoint_probe`` is
        # called once per pause, ``endpoint_policy.trigger_seconds`` into it, with
        # the whole turn heard so far; True means end the turn at
        # ``complete_seconds`` of silence, False keep the turn open up to
        # ``incomplete_wait_seconds`` (or the cap), None fall back to plain
        # silence timing. It may run on the capture side's clock (the bench feeds
        # it silence steps while the mic is muted), which is the point: endpoint
        # decisions must not need the microphone to be unmuted.
        self.endpoint_probe = endpoint_probe
        self.endpoint_policy = endpoint_policy
        # Task vspeed1: the first stage of a turn. ``on_vad_end`` fires once per pause,
        # the moment voice activity ends (the chunk after the last voiced one); new voice
        # re-arms it. It decides nothing - the endpoint rules are unchanged.
        self.on_vad_end = on_vad_end
        self._vad_announced = False
        self.segment = bytearray()
        self.heard_voice = False
        self.heard_any_voice = False
        self.last_voice = 0.0
        self.last_any_voice = 0.0
        # Task vfix1c rule A: when the CURRENT utterance's speech began, and the onset /
        # limit-cut shape of the segment that just ended. The follow-up window reads these
        # so a clip whose speech started outside the window, or that continues a clip the
        # max-segment limit cut, never counts as a wake-word-free follow-up.
        self.segment_voice_start: float | None = None
        self.last_onset: float | None = None
        self.last_limit_cut = False
        self.last_after_limit = False
        self.early_checked = False
        self._probe_checked = False
        self._probe_floor: float | None = None
        self._pause_transcribed = False
        # issue #69 (task f631): the early tiny check reads on its own thread with a
        # deadline tied to the early floor, so a slow read can never hold the
        # segmenter thread past the point where the pause hook should have started.
        # The verdict is picked up by a later step when it lands, or dropped as
        # stale; an overrun only means the hook starts and the release waits for
        # nothing. ``_check_epoch`` counts voiced chunks so a verdict armed before
        # new speech is never applied to the audio that followed.
        self._check_done = threading.Event()
        self._check_result = False
        self._check_in_flight = False
        self._check_epoch = 0
        self._check_epoch_at_start = -1

    def step(self, pcm: bytes | None, level: float, now: float) -> bytes | None:
        """Consume one chunk (``pcm is None`` means nothing arrived) and return the
        segment it completed, or None. ``now`` is the caller's clock for this chunk."""
        if not self.last_voice:
            self.last_voice = self.last_any_voice = now
        completed: bytes | None = None
        chunk_voiced = False
        if self._check_in_flight and self._check_done.is_set():
            # issue #69 (task f631): the early check overran its deadline and has
            # landed since. Its verdict still ends the pause when this utterance
            # is open on the same audio it read; once new voice arrived or the
            # turn ended it is stale and only clears the in-flight mark.
            self._check_in_flight = False
            if (
                self._check_result
                and self.early_checked
                and self.heard_voice
                and self._check_epoch == self._check_epoch_at_start
            ):
                self.last_onset = self.segment_voice_start
                self.last_after_limit = self.last_limit_cut
                self.last_limit_cut = False
                self.segment_voice_start = None
                completed = bytes(self.segment)
                self.segment = bytearray()
                self.heard_voice = False
                self.last_voice = now
                self.early_checked = False
        if pcm is not None:
            self.segment.extend(pcm)
            if self.is_voice is not None:
                voiced = level >= self.threshold / 2 and self.is_voice(pcm, level)
            else:
                voiced = level >= self.threshold
            if voiced:
                chunk_voiced = True
                if not self.heard_voice:
                    self.segment_voice_start = now
                self.heard_voice = True
                self.heard_any_voice = True
                self.last_voice = now
                self.last_any_voice = now
                self.early_checked = False
                # The pause ended: the endpoint probe runs again at the next one.
                self._probe_checked = False
                self._probe_floor = None
                self._pause_transcribed = False
                # New voice re-arms the vad_end report for the next pause.
                self._vad_announced = False
                # New audio invalidates any early-check verdict still in flight.
                self._check_epoch += 1

        # Task vspeed1: voice activity just ended - the pause began. Report it once per
        # pause, before any endpoint rule runs; it decides nothing.
        if (
            self.on_vad_end is not None
            and self.heard_voice
            and not chunk_voiced
            and not self._vad_announced
        ):
            self._vad_announced = True
            try:
                self.on_vad_end()
            except Exception:
                logging.debug("vad_end hook failed", exc_info=True)

        duration = len(self.segment) / (16000 * 2)
        # Require a little recorded content before treating a pause as a
        # boundary; scale it with the silence setting so short pauses cut
        # sooner instead of accumulating toward the max-segment cutoff.
        min_content = min(0.8, max(0.3, self.silence_seconds / 2.0))
        # Never end the turn sooner than the 200 ms trailing pad after the last voiced frame.
        early_floor = max(self.early_silence_seconds or 0.0, TRAILING_PAD_SECONDS)
        pause_floor = max(self.silence_seconds, TRAILING_PAD_SECONDS)
        silence = now - self.last_voice
        if (
            self.endpoint_probe is not None
            and self.heard_voice
            and duration >= min_content
            and not self._probe_checked
            and silence >= getattr(self.endpoint_policy, "trigger_seconds", 0.25)
        ):
            # Roadmap task 9: one probe per pause, on the WHOLE turn heard so
            # far. True ends it at the minimum silence floor; False keeps the
            # turn open for the speaker to resume, bounded by the cap; None
            # (no model, model failure) keeps the pause rule the app had.
            # issue #147 (vrel24): the probe runs BEFORE the early check below,
            # so the acoustic verdict for this pause always exists by the time
            # the text-based early completion decides - a mid-sentence pause is
            # never cut on transcript completeness alone.
            self._probe_checked = True
            try:
                verdict = self.endpoint_probe(bytes(self.segment))
            except Exception as exc:  # noqa: BLE001 - an endpoint probe must not lose the turn
                logging.debug("endpoint probe failed: %s", exc)
                verdict = None
            if verdict is True:
                self._probe_floor = max(getattr(self.endpoint_policy, "complete_seconds", 0.5),
                                        TRAILING_PAD_SECONDS)
            elif verdict is False:
                self._probe_floor = min(getattr(self.endpoint_policy, "incomplete_wait_seconds", 2.0),
                                        getattr(self.endpoint_policy, "cap_seconds", 3.0))
            else:
                self._probe_floor = None
        if (
            self.early_check is not None
            and self.early_silence_seconds is not None
            and self.heard_voice
            and duration >= min_content
            and not self.early_checked
            # issue #147 (vrel24): with an endpoint probe wired, the early check
            # waits until this pause's acoustic verdict has been read. A patient
            # endpoint trigger can sit past the early floor; cutting on the text
            # before the probe ran would hide exactly the mid-sentence case.
            and (self.endpoint_probe is None or self._probe_checked)
            and silence >= early_floor
        ):
            self.early_checked = True
            # issue #69 (task f631): the check reads on its own thread with a
            # deadline tied to the early floor. Inside the deadline it works as
            # before (True ends the segment here); past it the hook below still
            # starts on schedule and the release waits for nothing. One tiny-model
            # read at a time: while the previous pause's check is still running,
            # this pause waits for the full floor instead of piling a second pass
            # on the model (its verdict is dropped as stale when it lands).
            if not self._check_in_flight:
                self._check_done.clear()
                self._check_result = False
                self._check_in_flight = True
                self._check_epoch_at_start = self._check_epoch
                threading.Thread(
                    target=self._run_early_check,
                    args=(bytes(self.segment),),
                    name="early-check",
                    daemon=True,
                ).start()
                if self._check_done.wait(early_floor):
                    self._check_in_flight = False
                    if self._check_result:
                        self.last_onset = self.segment_voice_start
                        self.last_after_limit = self.last_limit_cut
                        self.last_limit_cut = False
                        self.segment_voice_start = None
                        completed = bytes(self.segment)
                        self.segment = bytearray()
                        self.heard_voice = False
                        self.last_voice = now
                        self.early_checked = False
        if (
            self.pause_transcribe is not None
            and self.early_silence_seconds is not None
            and self.heard_voice
            and duration >= min_content
            and not self._pause_transcribed
            and silence >= early_floor
        ):
            # One pass of the prompt model on the audio heard so far, started while the
            # pause still waits: the hook decides nothing, and a caller that ends the
            # turn on exactly this audio never waits for the same pass afterwards.
            self._pause_transcribed = True
            try:
                self.pause_transcribe(bytes(self.segment))
            except Exception:  # noqa: BLE001 - the pause rules must not break on a hook
                logging.debug("pause transcribe hook failed", exc_info=True)
        if self._probe_floor is not None:
            pause_floor = self._probe_floor
        pause_ready = (
            self.heard_voice
            and duration >= min_content
            and silence >= pause_floor
        )
        limit = (
            self.max_segment_seconds()
            if callable(self.max_segment_seconds)
            else self.max_segment_seconds
        )
        max_ready = self.heard_voice and duration >= limit
        if pause_ready or max_ready:
            self.last_onset = self.segment_voice_start
            self.last_after_limit = self.last_limit_cut
            self.last_limit_cut = max_ready and not pause_ready
            self.segment_voice_start = None
            completed = bytes(self.segment)
            self.segment = bytearray()
            self.heard_voice = False
            self.last_voice = now
            self._probe_checked = False
            self._probe_floor = None

        if not self.heard_voice and duration > 2.0:
            # Keep the last moments instead of emptying the buffer: a soft first syllable ("Vo…")
            # that arrived just before the buffer was emptied was lost with it.
            del self.segment[:-PRE_ROLL_BYTES]
        return completed

    def _run_early_check(self, snapshot: bytes) -> None:
        """The early tiny check on its own thread (issue #69, task f631): never
        raises, so the deadline pickup always finds a verdict."""
        try:
            result = self.early_check(snapshot)
        except Exception:  # noqa: BLE001 - a lost verdict only delays a turn
            logging.debug("early check failed", exc_info=True)
            result = False
        self._check_result = result
        self._check_done.set()

    def pending(self) -> bytes:
        """The audio collected since the last boundary (empty when no voice was heard)."""
        return bytes(self.segment) if self.heard_voice else b""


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
    endpoint_probe: Callable[[bytes], bool | None] | None = None,
    endpoint_policy: object = None,
    pause_transcribe: Callable[[bytes], None] | None = None,
    on_partial: Callable[[bytes], None] | None = None,
    partial_every_seconds: float = 0.7,
    voice_state: dict | None = None,
    on_vad_end: Callable[[], None] | None = None,
) -> Iterator[bytes]:
    """Yield PCM segments split at speech pauses from a live audio queue.

    Pulls ``(pcm, level)`` pairs fed by an audio capture callback and yields
    a complete segment once a pause (or the max segment length) is reached.
    If ``idle_timeout_seconds`` elapses with no speech at all, ``on_idle_timeout``
    fires and the generator ends (without touching ``stop_event``, so callers
    decide what ending idle means for them).

    If ``trailing_silence_seconds`` elapses after the first voice in the stream, the
    pending segment (if it contains voice) is yielded and the generator ends
    on its own; ``on_idle_timeout`` is not called for this case.

    If ``early_silence_seconds`` and ``early_check`` are both given, then once a
    pause reaches ``early_silence_seconds`` (before the full ``silence_seconds``
    boundary) ``early_check`` is called once for that pause with the audio heard
    so far; if it returns True the segment is yielded immediately. The check
    runs at most once per pause, and a new burst of voice arms it again.

    ``pause_transcribe`` (issue #69, task vs01) hands the pending turn's audio to the
    caller once per pause, once the pause reaches the early floor, so the prompt model
    can read the turn while the silence wait still runs; it decides nothing.

    If ``is_voice`` is given it replaces the ``level >= threshold`` loudness rule:
    a chunk counts as voice only when ``level >= threshold / 2`` (so pure silence
    stays cheap) and ``is_voice(pcm, level)`` returns True.

    ``max_segment_seconds`` may be a callable, read on every chunk, so a mode
    switched on mid-utterance (dictation) applies to the segment already in progress.

    The per-chunk rules live in :class:`SpeechSegmenter`; this function only supplies
    the queue, the stop event and the two wall-clock timeouts.

    ``on_partial`` (live dictation, voxa/livedictation.py) receives the utterance heard so
    far every ``partial_every_seconds`` while it grows, so words can be typed before the
    pause.

    ``voice_state``, when given, receives ``onset`` (when this segment's speech began) and
    ``after_limit`` (whether it continues a clip the max-segment limit cut) at every yield,
    so the follow-up window can tell a fresh follow-up from a continuation (task vfix1c).
    ``speaking`` follows the live sound: True from the first voice until the segment is complete.
    """
    segmenter = SpeechSegmenter(
        threshold=threshold,
        silence_seconds=silence_seconds,
        max_segment_seconds=max_segment_seconds,
        early_silence_seconds=early_silence_seconds,
        early_check=early_check,
        is_voice=is_voice,
        endpoint_probe=endpoint_probe,
        endpoint_policy=endpoint_policy,
        pause_transcribe=pause_transcribe,
        on_vad_end=on_vad_end,
    )
    last_partial = time.monotonic()
    last_partial_size = 0

    while not stop_event.is_set():
        try:
            item = input_queue.get(timeout=0.25)
        except queue.Empty:
            item = None
        # A chunk that waited keeps the time it was heard: read late and all at once, a backlog has no pauses.
        now = item[2] if item is not None and len(item) > 2 else time.monotonic()

        completed = segmenter.step(
            item[0] if item is not None else None,
            item[1] if item is not None else 0.0,
            now,
        )
        if voice_state is not None:
            voice_state["speaking"] = segmenter.heard_voice
        if completed is not None:
            last_partial = now
            last_partial_size = 0
            if voice_state is not None:
                voice_state["onset"] = segmenter.last_onset
                voice_state["after_limit"] = segmenter.last_after_limit
            yield completed
        elif on_partial is not None and now - last_partial >= partial_every_seconds:
            pending = segmenter.pending()
            # At least 0.4 s of 16 kHz 16-bit audio, and only when it grew.
            if len(pending) >= 12800 and len(pending) > last_partial_size:
                last_partial = now
                last_partial_size = len(pending)
                on_partial(pending)

        if (
            trailing_silence_seconds is not None
            and segmenter.heard_any_voice
            and now - segmenter.last_any_voice > trailing_silence_seconds
        ):
            if segmenter.pending():
                if voice_state is not None:
                    voice_state["onset"] = segmenter.segment_voice_start
                    voice_state["after_limit"] = False
                yield segmenter.pending()
            return

        if idle_timeout_seconds is not None and now - segmenter.last_any_voice > idle_timeout_seconds:
            if on_idle_timeout is not None:
                on_idle_timeout()
            return

    if segmenter.pending():
        if voice_state is not None:
            voice_state["onset"] = segmenter.segment_voice_start
            voice_state["after_limit"] = False
        yield segmenter.pending()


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
        on_text: Callable[[str], None],
        on_status: Callable[[str], None],
        on_auto_stop: Callable[[], None],
        on_error: Callable[[str], None],
        endpoint_probe: Callable[[bytes], bool | None] | None = None,
        endpoint_policy: object = None,
    ) -> None:
        self.whisper = whisper
        self.language = language
        self.threshold = threshold
        self.silence_seconds = silence_ms / 1000.0
        # Dictation should put text on screen while somebody is still speaking.
        # The general command limit can be much longer, so cap only this mode.
        self.max_segment_seconds = min(max_segment_seconds, DICTATION_CHUNK_SECONDS)
        self.on_text = on_text
        self.on_status = on_status
        self.on_auto_stop = on_auto_stop
        self.on_error = on_error
        # Roadmap task 9: dictation gets the same endpoint probe with its wider
        # silence cap (5 s), and the patience setting scales the waits.
        self.endpoint_probe = endpoint_probe
        self.endpoint_policy = endpoint_policy
        if endpoint_probe is not None and endpoint_policy is None:
            from .endpoint import EndpointPolicy

            self.endpoint_policy = EndpointPolicy(dictation=True)
        self.queue: queue.Queue[tuple[bytes, float, float] | None] = queue.Queue(maxsize=AUDIO_QUEUE_CHUNKS)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        # Issue #173: serialises the worker handle, so a restart can neither orphan a live
        # worker nor spawn a second one on top of a first that is still exiting.
        self._thread_lock = threading.Lock()

    def start(self) -> None:
        # Issue #173: the old start() overwrote self.thread unconditionally, so a restart (or a
        # double start) spawned a second dictation-worker on top of the first; both then shared
        # self.queue and self.stop_event and fought over the same segments. A worker that is
        # already running and has not been asked to stop is left alone. One that was asked to
        # stop but has not exited yet - it can sit inside a long transcription - is joined here,
        # so the restart blocks until it is gone and then spawns exactly one replacement. The
        # fresh per-session stop_event means a superseded loop still draining the queue can
        # never be resurrected by clearing a shared event.
        with self._thread_lock:
            thread = self.thread
            if thread is not None and thread.is_alive():
                if not self.stop_event.is_set():
                    return
                thread.join()
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self._run, name="dictation-worker", daemon=True)
            self.thread.start()

    def feed(self, pcm: bytes, level: float) -> None:
        if self.stop_event.is_set():
            return
        item = (pcm, level, time.monotonic())
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                pass

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        # Issue #173: the old stop() returned without joining, so the caller could not tell when
        # the worker was actually gone and an immediate restart could overlap it. Wait for the
        # worker here - unless stop() was called FROM the worker itself (the transcription
        # callback does exactly that), where joining the current thread would raise. The handle
        # is left in place either way: if this join timed out the worker is still alive, and a
        # following start() joins it before spawning, so the two never overlap.
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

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
            endpoint_probe=self.endpoint_probe,
            endpoint_policy=self.endpoint_policy,
        ):
            self._flush(segment)

    def _flush(self, segment: bytes) -> None:
        if not segment or self.stop_event.is_set():
            return
        self.on_status("Transcribing…")
        try:
            text = self.whisper.transcribe(segment, self.language)
        except Exception as exc:  # noqa: BLE001 - worker boundary
            if not self.stop_event.is_set():
                self.on_error(str(exc))
            return
        if text and not self.stop_event.is_set():
            self.on_text(text)
