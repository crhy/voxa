"""vconv1: conversational follow-ups work end to end (field report, 2026-12-20, rc14).

Three field defects plus the standby text, each reproduced here BEFORE the fix:

  a. a follow-up segment inside an open window was transcribed with the small wake
     model, so "Tell me about space clinics" came out garbled or missing;
  b. "tell me ...", "explain ...", "describe ..." requests were not recognised as
     follow-ups at all;
  c. the window could expire while the user was still talking: an utterance whose
     onset was INSIDE the window was dropped when the deadline passed before it ended;
  d. the standby text must say when "Voxa" is required: while a follow-up window is
     open no name is needed, once it closes the wake word is required again.

The strict owner rule stays: outside an open follow-up window nothing is heard
without her name - every rejection here is still a rejection.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")

from voxa.conversation import ConversationController  # noqa: E402
from voxa.endpoint import followup_needs_wake, is_followup  # noqa: E402


class _RecordingTranscriber:
    """A fake whisper service that records the audio it saw and returns a fixed text."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.segments: list[bytes] = []

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "",
                   mode: str = "command") -> str:
        self.segments.append(segment)
        return self.text


def _make_controller(wake_text: str, prompt_text: str, *, max_segment_seconds: float = 0.3,
                     ) -> tuple[ConversationController, list[str], _RecordingTranscriber, _RecordingTranscriber]:
    prompts: list[str] = []
    wake = _RecordingTranscriber(wake_text)
    prompt = _RecordingTranscriber(prompt_text)
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=prompt,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=max_segment_seconds,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    return controller, prompts, wake, prompt


def _feed_utterance(controller: ConversationController) -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(5):
        controller.feed(*loud)
    time.sleep(0.25)


def _feed_speech(controller: ConversationController, seconds: float) -> None:
    """Feed loud frames at wall-clock pace, so the utterance spans real time."""
    loud = (b"\x00\x10" * 1000, 1000.0)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        controller.feed(*loud)
        time.sleep(0.05)


def _wait_for_prompt(prompts: list[str], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while not prompts and time.monotonic() < deadline:
        time.sleep(0.05)
    return bool(prompts)


def _drain(controller: ConversationController) -> None:
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)


# --------------------------------------------------------------------------- a

def test_followup_segment_inside_the_window_is_transcribed_with_the_full_model() -> None:
    """A follow-up segment inside the window is heard by the full ASR model, not the wake one."""
    controller, prompts, wake, prompt = _make_controller(
        "the room is quiet", "and the hallway too")
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["and the hallway too"]
    assert prompt.segments, "the full transcription model must see the follow-up audio"


# --------------------------------------------------------------------------- b

def test_is_followup_accepts_conversational_request_forms() -> None:
    for text in [
        "Tell me about space clinics",
        "tell me more about that",
        "tell me more",
        "explain how that works",
        "describe it",
        "explain that to me",
        "tell us a story",
    ]:
        assert is_followup(text), text


def test_is_followup_still_rejects_plain_speech() -> None:
    for text in [
        "nice weather today",
        "the cat sat",
        "I like coffee",
        "walk the dog",
        "banana",
        "purple dinosaur",
        "tell",
        "explain",
        "describe",
        "tell him I said hello",
        "tell them dinner is ready",
        "tell mom I'll call back",
    ]:
        assert not is_followup(text), text


def test_request_forms_do_not_bypass_the_narration_gate() -> None:
    """The new request forms stay wake-gated exactly like the old follow-up shapes."""
    assert is_followup("tell me about the space clinic")
    assert followup_needs_wake("tell me about the space clinic she opened")
    assert followup_needs_wake("tell me " + " ".join(["about"] * 11))  # 13 words
    assert not followup_needs_wake("tell me about space clinics")


# --------------------------------------------------------------------------- c

def test_utterance_started_inside_the_window_is_accepted_past_the_deadline() -> None:
    """Fix 3: the deadline must not expire while the user is still talking."""
    controller, prompts, _wake, _prompt = _make_controller("and the hallway too", "and the hallway too",
                                           max_segment_seconds=2.0)
    controller.start()
    controller.open_followup(0.5)  # the window closes mid-sentence
    _feed_speech(controller, 0.8)  # onset inside the window, speech crosses the deadline
    accepted = _wait_for_prompt(prompts)
    _drain(controller)
    assert accepted, "a follow-up that started inside the window must be delivered"
    assert prompts == ["and the hallway too"]


def test_utterance_started_after_the_deadline_is_still_rejected() -> None:
    """The strict owner rule survives fix 3: no name, no window, nothing heard."""
    controller, prompts, _wake, _prompt = _make_controller("and the hallway too", "and the hallway too",
                                           max_segment_seconds=2.0)
    controller.start()
    controller.open_followup(0.3)
    time.sleep(0.45)  # the window closes before this utterance starts
    _feed_utterance(controller)
    time.sleep(0.5)  # let the segment finish and be judged before the stop
    _drain(controller)
    assert prompts == []


def test_expiry_mid_sentence_keeps_the_window_record_for_the_speaker() -> None:
    """What the pipeline timer does when the window's time runs out mid-utterance."""
    controller, prompts, _wake, _prompt = _make_controller("and the hallway too", "and the hallway too",
                                           max_segment_seconds=2.0)
    controller.start()
    controller.open_followup(0.5)
    _feed_speech(controller, 0.8)  # utterance in flight, onset inside the window
    controller.expire_followup()  # the timer fires while the user is still speaking
    assert not controller._followup_open()
    accepted = _wait_for_prompt(prompts)
    _drain(controller)
    assert accepted, "the sentence in flight must still be heard when it finishes"
    assert prompts == ["and the hallway too"]


def test_explicit_close_still_erases_the_window_completely() -> None:
    """Pause, media and the screen lock close the window for good: no span survives."""
    controller, prompts, _wake, _prompt = _make_controller("and the hallway too", "and the hallway too")
    controller.start()
    controller.open_followup(6.0)
    controller.expire_followup()
    controller.open_followup(0)  # what pause / media / lock call
    assert controller.followup_started is None
    assert controller.followup_deadline is None
    assert not controller._followup_open()
    controller._last_segment_onset = time.monotonic()
    assert not controller._onset_in_followup_window()
    _drain(controller)


# --------------------------------------------------------------------------- d

def test_standby_hint_open_window_says_the_name_is_not_needed() -> None:
    from voxa.ui.assistant_view import standby_hint

    assert standby_hint(True) == "Go ahead — no need to say “Voxa”"


def test_standby_hint_closed_window_requires_the_wake_word() -> None:
    from voxa.ui.assistant_view import STATE_HINTS, standby_hint
    from voxa.ui.state import AssistantState

    assert standby_hint(False) == STATE_HINTS[AssistantState.READY]
    assert standby_hint(False) == "Say “Voxa”, then your request"
    assert standby_hint(True) != standby_hint(False)


def test_ready_tips_followup_open_says_the_name_is_not_needed() -> None:
    from voxa.tips import tips_for

    tips = tips_for("READY", {"followup_open": True})
    assert tips[0] == "Go ahead — no need to say “Voxa”"
    assert tips_for("READY", {})[0] == "Say “Voxa”, then your request"