"""vx07: the barge-in capture holds only what was said since the last request.

rhY's live test (barge.log, 2026-12-03): four requests were asked and each ANSWERED,
then one barge-in promoted them all - `promote frames=11110 span_seconds=119.993` - so
she "interrupted herself" on speech that was already answered, and the barge-in check
re-transcribed 120 s of old audio every time (the `hearing-drop` lines). The pinned
span was never cleared when a request was handed to the assistant.

Everything here is offline: synthetic 20 ms frames with explicit sequence ids, a
simulated clock on the capture ring, a silent stub recogniser. No model, no network,
no sound device - capture and conversation objects are driven directly.
"""

from __future__ import annotations

import queue

from voxa.capture import CaptureRing
from voxa.conversation import ConversationController

USER_LEVEL = 3000  # the user's voice
ECHO_LEVEL = 800  # her own reply back from the speakers
FRAME_SECONDS = 0.02  # one 20 ms frame at 16 kHz
FRAME_BYTES = int(16000 * FRAME_SECONDS) * 2  # 640 bytes of int16


class SilentASR:
    """The frames, not the words, are what these fixtures measure."""

    model_name = "stub"

    def transcribe(self, pcm: bytes, language: str = "en", hint: str = "") -> str:
        return ""


def controller_with_clock() -> tuple[ConversationController, list[float]]:
    """A controller on a simulated clock: the SAME clock the capture ring timestamps
    frames with, so span_seconds measures the frames, never wall time."""
    asr = SilentASR()
    controller = ConversationController(
        wake_whisper=asr,
        prompt_whisper=asr,
        language="en",
        wake_word="voxa",
        threshold=450,
        silence_ms=700,
        max_segment_seconds=20.0,
        early_silence_ms=300,
        voice_detector=False,
        on_woken=lambda: None,
        on_prompt=lambda text: None,
        on_status=lambda text: None,
        on_error=lambda text: None,
    )
    clock = [0.0]
    controller.capture = CaptureRing(clock=lambda: clock[0])
    return controller, clock


def say(controller: ConversationController, clock: list[float], seconds: float,
        level: float, first_seq: int, *, pin_onset: bool = False) -> tuple[int, int]:
    """Feed one utterance worth of frames, ticking the clock by 20 ms per frame. With
    ``pin_onset`` the barge-in gate opens at the first frame (the live pin). Returns
    (first_seq, last_seq) of the frames that made it."""
    count = int(round(seconds / FRAME_SECONDS))
    for k in range(count):
        clock[0] += FRAME_SECONDS
        controller.feed(b"\x00" * FRAME_BYTES, level, seq=first_seq + k)
        if k == 0 and pin_onset:
            controller.note_onset(level_floor=None)
    return first_seq, first_seq + count - 1


def drain(controller: ConversationController) -> list[bytes]:
    """Take everything the worker queue holds (what a completed turn leaves behind)."""
    out: list[bytes] = []
    while True:
        try:
            out.append(controller.queue.get_nowait()[0])
        except queue.Empty:
            return out


# ------------------------------------------------------------------ the buffer starts here


def test_the_promoted_span_starts_at_the_first_speech_after_the_last_request() -> None:
    """(i) Utterance A -> request consumed -> she speaks her answer -> utterance B over
    the reply: the promoted span is B, never A or the reply."""
    controller, clock = controller_with_clock()
    a_first, a_last = say(controller, clock, 1.0, USER_LEVEL, 0)
    controller.note_onset(level_floor=None)  # a barge-in check pinned the ring at A
    drain(controller)
    controller.consume_request()  # A became a request and was answered
    assert controller.capture.pin_from is None, "the pin moves past the request"

    controller.mute()
    e_first, e_last = say(controller, clock, 4.0, ECHO_LEVEL, a_last + 1)  # her answer
    b_first, b_last = say(controller, clock, 1.0, USER_LEVEL, e_last + 1,
                          pin_onset=True)  # B over her reply, the gate opens at B

    promoted = controller.promote_pinned()
    assert promoted, "B is promoted"
    promoted_seqs = {frame.seq for frame in promoted}
    assert not (promoted_seqs & set(range(a_first, a_last + 1))), \
        "an answered utterance is never promoted again"
    assert b_first in promoted_seqs and b_last in promoted_seqs
    # B's length + 2 s: the span starts at the first speech after A, not 6 s of history.
    assert controller.capture.span_seconds < 1.0 + 2.0


def test_two_consumed_requests_then_silence_promotes_nothing_and_pins_nothing() -> None:
    """(ii) Two consumed requests, then silence while she speaks: no INTERRUPT is
    possible from old audio - nothing is pinned, nothing old is transcribable."""
    controller, clock = controller_with_clock()
    a_first, a_last = say(controller, clock, 1.0, USER_LEVEL, 0)
    drain(controller)
    controller.consume_request()
    b_first, b_last = say(controller, clock, 1.0, USER_LEVEL, a_last + 1)
    drain(controller)
    controller.consume_request()
    old_seqs = set(range(a_first, a_last + 1)) | set(range(b_first, b_last + 1))

    controller.mute()
    e_first, e_last = say(controller, clock, 2.0, ECHO_LEVEL, b_last + 1)

    assert controller.capture.pin_from is None, "nothing pinned after the requests"
    assert controller.capture.pinned() == []
    assert controller.promote_pinned() == [], "old audio cannot become an interruption"
    assert old_seqs <= controller.capture.consumed, "the answered turns are spent"
    echo_frames = int(round(2.0 / FRAME_SECONDS))
    assert controller.capture.snapshot() == b"\x00" * (FRAME_BYTES * echo_frames), \
        "the barge-in check only ever sees audio newer than the last consumed request"


def test_the_accepted_interruption_words_still_become_the_request() -> None:
    """(iii) The accepted interruption's own words still become the request: the frames
    spoken over her reply are promoted and queued exactly once, pin pre-roll included."""
    controller, clock = controller_with_clock()
    a_first, a_last = say(controller, clock, 1.0, USER_LEVEL, 0)
    drain(controller)
    controller.consume_request()

    controller.mute()
    e_first, e_last = say(controller, clock, 4.0, ECHO_LEVEL, a_last + 1)
    b_first, b_last = say(controller, clock, 1.0, USER_LEVEL, e_last + 1,
                          pin_onset=True)  # accepted at the first frame of B

    promoted = controller.promote_pinned()
    assert promoted, "the interruption is accepted: its span becomes the request"
    promoted_seqs = {frame.seq for frame in promoted}
    assert b_first in promoted_seqs and b_last in promoted_seqs
    assert not promoted_seqs & set(range(a_first, a_last + 1))
    assert all(frame.seq >= e_first for frame in promoted), \
        "at most the half-second pre-roll of her reply joins the turn"
    queued = drain(controller)
    assert b"".join(queued) == b"".join(frame.pcm for frame in promoted), \
        "the accepted words reach the request exactly once"
    assert all(controller.capture.was_consumed(frame.seq) for frame in promoted)
