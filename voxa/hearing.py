"""Barge-in off the frame clock (roadmap A3, step 2).

The GTK thread owns two things and nothing else: the frame clock (it knows when a level sample
was taken and how much audio it stands for) and the effects (only it can stop playback, unmute
the microphone or arm a prompt). Everything in between - the onset rule, the evidence windows,
the candidate transcript - runs here, on one worker thread, and comes back as a decision.

Two properties are load-bearing:

*BOUNDED QUEUES.* The frame clock must never wait for the decision, and a worker that falls
behind must not accumulate a backlog that decides something minutes later. The sample queue
holds what the rules need of the recent past (``SAMPLE_QUEUE`` frames); when it is full the
OLDEST sample is dropped, because the newest evidence is the one that says whether to yield
now. Dropped samples are counted, and ``voxa/bench`` reports the count as a transport drop.

*GENERATIONS.* Every sample and every decision carries the generation it belongs to. Yielding
bumps the generation: the samples queued for the reply that was just interrupted are stale, the
decisions already queued for it are stale, and the callbacks the interrupted reply's own
synthesis and prefetch still hold are stale. A stale decision is not applied, not half-applied.

Nothing in this module imports GTK: the caller decides how a decision reaches the frame clock
(``voxa/window.py`` hands it to ``idle()``, the bench drains ``poll()`` synchronously).
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .bargectl import BargeInController, BargeOutcome
from .bargein import FRAME_MS

# Task v11d (21:20 root cause): the frame queue must ride out a slow worker WITHOUT eating
# the recent past - 8 frames was 0.4 s of audio, so the drop-oldest fired almost every reply
# (100+ hearing-drop lines per minute live). At the bench's 20 ms frame this is >= 2 s.
SAMPLE_QUEUE = 100
DECISION_QUEUE = 8
# Issue #168: the turn-event queue is bounded too. It only ever carries a handful of events per
# reply, so this bound is never reached in practice - it exists so a worker that stalls for a
# very long time accumulates a finite backlog (the module docstring's bounded promise), and the
# drops it forces are counted and traced rather than silent.
CONTROL_QUEUE = 64
POLL_SECONDS = 0.25


@dataclass(slots=True)
class HearingSample:
    """One frame's worth of evidence, as the frame clock hands it over.

    The numbers are read on the frame clock and JUDGED here. ``candidate`` and ``evidence`` are
    callables, not values: the transcript of the captured span is produced on the worker thread,
    only when the words stage actually needs it, and never on the frame clock.
    """

    level01: float = 0.0
    speaking: bool = False
    paused: bool = False
    muted: bool = False
    wake_word: str = "voxa"
    media_just_started: bool = False
    mic_db: float | None = None
    reference_db: float | None = None
    delay_ms: float | None = None
    dt_ms: float = FRAME_MS
    # The echo reference on the microphone level's 0..1 scale (task v17); 0.0 when no monitor runs.
    ref_level01: float = 0.0
    candidate: Callable[[], tuple[str, str]] | None = None
    evidence: Callable[[], object] | object | None = None
    generation: int = 0


@dataclass(slots=True)
class ReplyStarted:
    """A reply began being read out: the gate's baseline and the onset evidence restart.

    This is the command that replaced the grace period. The evidence starts over; the microphone
    does not get folded.
    """

    text: str = ""


@dataclass(slots=True)
class ReplyEnded:
    """The reply finished, was stopped or the mode closed."""


@dataclass(slots=True)
class PieceStarted:
    """A new piece of the SAME reply began being read out.

    The evidence restarts (the speaker onset is the loudest moment of every piece) while the
    words being spoken stay: the own-voice check still needs what is being said.
    """


@dataclass(slots=True)
class TurnStarted:
    """The reply's FIRST ``speak-start``: one turn of which every piece is part (task v08).

    The text veto and the ``speaking`` signal are turn-wide from here: the echo of piece 1 lands
    while piece 2 plays, and the whole reply is one continuous render for the reference.
    """

    text: str = ""


@dataclass(slots=True)
class PieceSpoken:
    """A later piece of the turn in progress began being read out (task v08)."""

    text: str = ""


class HearingDirector:
    """The barge-in decision, on its own thread, fed by bounded queues.

    ``start`` and ``stop`` bracket the thread; every other method is safe to call from the
    frame clock while it runs.
    """

    def __init__(
        self,
        *,
        controller: BargeInController | None = None,
        on_decision: Callable[[BargeOutcome], None] | None = None,
        sample_queue: int = SAMPLE_QUEUE,
        decision_queue: int = DECISION_QUEUE,
        trace: Callable[..., None] | None = None,
    ) -> None:
        self.controller = controller if controller is not None else BargeInController()
        self._on_decision = on_decision
        self._trace = trace
        self._events: queue.Queue = queue.Queue(maxsize=max(1, sample_queue))
        # Issue #72, task v11d (Claude's 21:20 root cause, measured in barge.log: 1695
        # hearing-drop lines since 20:20): this ONE bounded queue carried both mic samples
        # AND the turn events, and _push dropped the OLDEST item when full - which could be
        # a ReplyStarted/TurnStarted/ReplyEnded, corrupting the gate's turn state (she no
        # longer knew she was speaking, or what she was saying, and her own echo became the
        # user). Control events ride their OWN queue, so frame drops never touch them.
        # Issue #168: that queue is now BOUNDED (CONTROL_QUEUE) too - the turn events only
        # number a handful per reply, so the bound is never reached in practice, but a worker
        # that stalls for a very long time can no longer grow it without limit. A forced drop
        # is counted (``control_dropped``) and traced, never silent.
        self._control: queue.Queue = queue.Queue(maxsize=CONTROL_QUEUE)
        self._control_dropped = 0
        self._decisions: deque[BargeOutcome] = deque(maxlen=max(1, decision_queue))
        # Issue #168: the generation and the drop accounting are written by the frame clock
        # (submit/invalidate) and read or reset by the worker thread (_judge), so every access
        # to them happens under this lock - the read-modify-write of the dropped audio time
        # must not lose an update between the two threads.
        self._gen_lock = threading.Lock()
        self._generation = 0
        self._dropped = 0
        self._dropped_audio_ms = 0.0
        self._stale = 0
        # Issue #168: the thread handle is only cleared once its worker has actually exited,
        # so a stop() whose join timed out leaves the handle in place and a following start()
        # can never spawn a second worker on top of one that is still inside a long call.
        self._thread_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        # Issue #168: the old worker must be GONE before a new one exists - two workers would
        # share the controller, the queues and the generation. A worker that is already running
        # is left alone; a worker that is still exiting (stop() was called, its join timed out
        # because it sits inside a long ASR/candidate call) is waited for here, so the restart
        # blocks until the old thread has exited and then spawns exactly one replacement.
        with self._thread_lock:
            thread = self._thread
            if thread is not None and thread.is_alive():
                if not self._stop.is_set():
                    return
                thread.join()
            self._thread = None
            self._stop.clear()
            self._thread = threading.Thread(target=self._drain, name="voxa-hearing", daemon=True)
            self._thread.start()

    def stop(self, join: bool = True) -> None:
        self._stop.set()
        with self._thread_lock:
            thread = self._thread
            if thread is None:
                return
            if join:
                thread.join(timeout=2.0)
            if thread.is_alive():
                # The worker is still inside a long call (or join=False did not wait for it).
                # The handle stays so a following start() waits for THIS thread to exit and
                # never spawns a second worker next to it (issue #168: the old stop() cleared
                # the handle unconditionally here, and the restart doubled the worker).
                return
            self._thread = None

    def _drain(self) -> None:
        while not self._stop.is_set():
            # Issue #72, task v11d (Claude's 21:20 root cause, measured in barge.log: 1695
            # hearing-drop lines since 20:20): this ONE bounded queue carried both mic samples
            # AND the turn events, and _push dropped the OLDEST item when full - which could be
            # a ReplyStarted/TurnStarted/ReplyEnded, corrupting the gate's turn state (she no
            # longer knew she was speaking, and her echo became the user). Control events ride
            # their OWN queue and are taken BEFORE any frame, so the turn state is never more
            # than one already-running frame behind. Issue #168: that queue is bounded now -
            # a drop there means the worker stalled long enough to fill CONTROL_QUEUE, and it
            # is counted (control_dropped) and traced, never silent.
            if not self._drain_control():
                break
            try:
                event = self._events.get(timeout=POLL_SECONDS)
            except queue.Empty:
                continue
            self._judge(event)
        # Final flush: turn events are never dropped, even when the thread is stopping. A
        # ReplyEnded that never reaches the controller would leave the gate believing she is
        # still mid-reply forever (the exact state that turned her echo into the user).
        while True:
            try:
                event = self._control.get_nowait()
            except queue.Empty:
                break
            self._judge(event)

    def _drain_control(self) -> bool:
        """Process every pending control event before the next frame.

        Returns the stop state: True while the thread should keep running (control empty),
        False once the stop event has been set (the caller leaves the loop).
        """
        while not self._stop.is_set():
            try:
                event = self._control.get_nowait()
            except queue.Empty:
                return True
            self._judge(event)
        return False

    def _judge(self, event: object) -> None:
        if isinstance(event, HearingSample):
            # Issue #168: the generation and the dropped-audio accounting are written by the
            # frame clock (submit/invalidate) and read or reset here on the worker thread, so
            # the read-modify-write happens under the lock. The controller call itself stays
            # OUTSIDE the lock - it can be a model pass and must not hold the frame clock up.
            with self._gen_lock:
                stale = event.generation != self._generation
                dropped_audio_ms = 0.0
                if stale:
                    self._stale += 1
                else:
                    dropped_audio_ms = self._dropped_audio_ms
                    self._dropped_audio_ms = 0.0
            if stale:
                return
            if dropped_audio_ms:
                # This frame also stands for the dropped frames' audio (see _push): the gate's
                # windows are counted in milliseconds of audio, and the mic timeline must not
                # drift from the render map because the worker was busy.
                event.dt_ms += dropped_audio_ms
            outcome = self.controller.observe(
                event.level01,
                speaking=event.speaking,
                paused=event.paused,
                muted=event.muted,
                wake_word=event.wake_word,
                media_just_started=event.media_just_started,
                candidate=event.candidate,
                evidence=event.evidence,
                mic_db=event.mic_db,
                reference_db=event.reference_db,
                delay_ms=event.delay_ms,
                dt_ms=event.dt_ms,
                ref_level01=event.ref_level01,
            )
            with self._gen_lock:
                outcome.generation = self._generation
            self._deliver(outcome)
        elif isinstance(event, ReplyStarted):
            self.controller.reply_started(event.text)
        elif isinstance(event, ReplyEnded):
            self.controller.reply_ended()
        elif isinstance(event, PieceStarted):
            self.controller.note_speaking()
        elif isinstance(event, TurnStarted):
            self.controller.note_turn(event.text)
            self.controller.reply_started(event.text)
        elif isinstance(event, PieceSpoken):
            self.controller.note_piece(event.text)
            self.controller.reply_started(event.text)

    def _deliver(self, outcome: BargeOutcome) -> None:
        self._decisions.append(outcome)
        if self._on_decision is not None:
            self._on_decision(outcome)

    def _push(self, sample: HearingSample) -> bool:
        """Queue one FRAME, dropping the oldest frame when the worker has fallen behind.

        Only frames are ever dropped (turn events ride ``self._control``), and the drop is not
        silent: the dropped frame's audio time is kept exactly, so the next judged frame can
        stand for the gap too and the microphone timeline never claims less audio than passed
        (the gate's windows count milliseconds of AUDIO, not callbacks).
        """
        sample.generation = self._generation
        try:
            self._events.put_nowait(sample)
            return True
        except queue.Full:
            pass
        try:
            oldest = self._events.get_nowait()
        except queue.Empty:
            return False
        # Issue #168: the drop accounting is a read-modify-write shared with the worker thread
        # (_judge resets it), so it happens under the lock - an unguarded += here could lose an
        # update against the worker's reset and silently under-count the dropped audio.
        with self._gen_lock:
            self._dropped += 1
            self._dropped_audio_ms += getattr(oldest, "dt_ms", 0.0)
        if self._trace is not None:
            try:
                self._trace("hearing-drop", dropped=self._dropped, queued=self._events.qsize())
            except Exception:
                pass
        try:
            self._events.put_nowait(sample)
            return True
        except queue.Full:
            with self._gen_lock:
                self._dropped += 1
                self._dropped_audio_ms += getattr(sample, "dt_ms", 0.0)
            return False

    def _push_control(self, event: object) -> bool:
        """Queue a turn event. The gate's turn state is what the drop-oldest policy must NEVER
        corrupt (issue #72, v11d) - which is why turn events never share the frame queue.
        Issue #168: the queue is bounded, so a worker stalled long enough to fill it forces a
        drop after all - the OLDEST (most stale) turn event goes, and the drop is counted
        (``control_dropped``) and traced rather than silent. A reply only numbers a handful of
        these events, so in practice the bound is never reached."""
        try:
            self._control.put_nowait(event)
            return True
        except queue.Full:
            pass
        try:
            self._control.get_nowait()
        except queue.Empty:
            return False
        self._control_dropped += 1
        if self._trace is not None:
            try:
                self._trace(
                    "hearing-control-drop",
                    dropped=self._control_dropped,
                    queued=self._control.qsize(),
                )
            except Exception:
                pass
        try:
            self._control.put_nowait(event)
            return True
        except queue.Full:
            self._control_dropped += 1
            return False

    def submit(self, sample: HearingSample) -> bool:
        """Hand one frame's evidence over. Never blocks, whatever the worker is doing."""
        return self._push(sample)

    def reply_started(self, text: str) -> bool:
        return self._push_control(ReplyStarted(text=text))

    def turn_started(self, text: str) -> bool:
        return self._push_control(TurnStarted(text=text))

    def piece_spoken(self, text: str) -> bool:
        return self._push_control(PieceSpoken(text=text))

    def reply_ended(self) -> bool:
        return self._push_control(ReplyEnded())

    def piece_started(self) -> bool:
        return self._push_control(PieceStarted())

    def generation(self) -> int:
        return self._generation

    def accept(self, outcome: BargeOutcome) -> bool:
        """Is this decision still about the reply the app is in?

        The frame clock asks this before it performs any effect. A decision that crossed a
        yield is dropped whole: applying half of it is what made an interruption twice.
        """
        return outcome.generation == self._generation

    def invalidate(self) -> int:
        """The floor was yielded: everything queued for this reply is stale.

        Returns the new generation, which is what the caller stamps on the callbacks its own
        synthesis and prefetch still hold.
        """
        # Issue #168: the generation bump and the stale accounting are shared with the worker
        # thread (_judge), so they happen under the lock - an unguarded += could lose an
        # increment when a yield races the worker. The controller call stays outside the lock.
        with self._gen_lock:
            self._generation += 1
            generation = self._generation
            stale_now = 0
            while True:
                try:
                    event = self._events.get_nowait()
                except queue.Empty:
                    break
                if isinstance(event, HearingSample) and event.generation != generation:
                    stale_now += 1
            self._stale += stale_now
        self._decisions.clear()
        self.controller.invalidate()
        return generation

    def poll(self) -> BargeOutcome | None:
        """Take the oldest decision waiting for the frame clock."""
        return self._decisions.popleft() if self._decisions else None

    @property
    def dropped(self) -> int:
        """Samples thrown away because the worker could not keep up."""
        return self._dropped

    @property
    def control_dropped(self) -> int:
        """Turn events forced out of the bounded control queue (issue #168). Never reached in
        practice - a reply only numbers a handful of them - so a non-zero count means the worker
        stalled long enough to need the bound."""
        return self._control_dropped

    @property
    def stale(self) -> int:
        """Samples and decisions discarded because their generation was invalidated."""
        return self._stale

    @property
    def pending(self) -> int:
        """Events waiting to be judged (frames on the bounded queue, turn events on the control queue)."""
        return self._events.qsize() + self._control.qsize()

    @property
    def pending_frames(self) -> int:
        """Frames waiting to be judged on the sample queue (turn events ride the control queue)."""
        return self._events.qsize()

    @property
    def dropped_audio_ms(self) -> float:
        """Audio time dropped with frames the worker never saw, waiting to be paid back.

        Task v11d: the live check's numbers are worthless if the mic timeline silently lost
        samples on the way to the canceller. A drop is not silent - its audio time is kept
        here and credited to the next judged frame, so gate windows and the alignment stay
        aligned with the render map (which never drops her own samples).
        """
        return self._dropped_audio_ms
