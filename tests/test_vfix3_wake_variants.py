"""Task vfix3: real mishearings of "Voxa" wake her; ordinary speech never does.

rhY (2026-12-11): she must hear nothing unless her name is spoken, AND answer when it is.
From rhY's real logs Whisper wrote her name as "Vloksa", "Voxel", "Vox a", "Fox" and "Box".
The rule (task vfix3): a near-name only counts at the very START of the utterance AND when
what follows reads as a request - a question to her, a known command phrase, or an imperative.
Narration that merely sounds like her name ("Fox News said...", "Voxel art is fun.",
"Box the leftovers before the party.") never wakes her.

Every test carries the exact transcript line from rhY's brief.
"""

from __future__ import annotations

import time

import pytest

from voxa.conversation import (
    ConversationController,
    reads_as_request,
    strip_addressed_wake,
    strip_wake_word,
)
from voxa.pausewords import is_pause_request

WAKE = "voxa"

# The five utterances from rhY's logs that ARE "Voxa, ..." - (heard, request text).
ADDRESSED = [
    ("Vloksa, what are you doing?", "what are you doing"),
    ("Voxel, what's the price of Bitcoin?", "what's the price of Bitcoin"),
    ("Vox a change to the Windows XP theme.", "change to the Windows XP theme"),
    ("Fox, spin the cube left.", "spin the cube left"),
    ("Box of paws.", "of paws"),
]

# The narration lines from rhY's brief that must never wake her.
NARRATION = [
    "What's happening party people? Rye from Spaced Linux here...",
    "And it also matched the skybox to each theme as well...",
    "Okay, I had to pause her manually...",
    "Box the leftovers before the party.",
    "Fox News said...",
    "Voxel art is fun.",
]


@pytest.mark.parametrize("heard, want", ADDRESSED)
def test_real_mishearings_with_a_request_wake_her(heard: str, want: str) -> None:
    assert strip_addressed_wake(heard, WAKE) == want


@pytest.mark.parametrize("heard", NARRATION)
def test_narration_never_wakes_her(heard: str) -> None:
    assert strip_addressed_wake(heard, WAKE) is None


def test_box_of_paws_is_voxa_pause() -> None:
    """15:30:41 (vfix1c case C): "Box of paws." is "Voxa, pause" - a known command phrase."""
    assert strip_addressed_wake("Box of paws.", WAKE) == "of paws"
    assert is_pause_request("Box of paws.", media_playing=False) is True


def test_reads_as_request_shapes() -> None:
    # A question to her.
    for text in ("what are you doing", "what's the price of bitcoin", "why is the sky dark",
                 "can you hear me", "is it working"):
        assert reads_as_request(text), text
    # A known command phrase or a routed tool call.
    for text in ("open Pluma", "spin the cube left", "change to the Windows XP theme",
                 "stop the timer", "go offline", "pause", "lock the screen"):
        assert reads_as_request(text), text
    # The name alone: she wakes and waits for the request.
    assert reads_as_request("") is True
    # Statements and noun phrases are narration, never a request.
    for text in ("the leftovers before the party", "News said", "art is fun",
                 "of the day", "called", "she's come a long way"):
        assert reads_as_request(text) is False, text


def test_exact_wake_word_always_counts() -> None:
    """Her name written exactly is her name spoken; the request rule only guards near-names."""
    assert strip_addressed_wake("Voxa, list your capabilities.", WAKE) == "list your capabilities"
    assert strip_addressed_wake("Voxa", WAKE) == ""
    assert strip_addressed_wake("Okay, Voxa, go offline.", WAKE) == "go offline"


def test_the_matcher_still_finds_the_near_names_the_rule_rejects() -> None:
    """strip_wake_word is unchanged (tests/test_pausepolicy.py pins it): the rule layers on top."""
    for heard in ("Fox News said...", "Voxel art is fun.", "Box the leftovers before the party."):
        assert strip_wake_word(heard, WAKE) is not None, heard


# --------------------------------------------------------------------------- the live wake decision

class _ConstTranscriber:
    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        return self.text


def _make_controller(text: str, woken: list[str]) -> ConversationController:
    prompts: list[str] = []
    transcriber = _ConstTranscriber(text)
    controller = ConversationController(
        wake_whisper=transcriber,
        prompt_whisper=transcriber,
        language="en",
        wake_word=WAKE,
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=0.3,
        on_woken=lambda: woken.append("woken"),
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller._prompts = prompts
    return controller


def _drive(controller: ConversationController) -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(5):
        controller.feed(*loud)
    time.sleep(0.25)
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)


def test_controller_wakes_on_a_real_mishearing_with_a_request() -> None:
    woken: list[str] = []
    controller = _make_controller("Fox, spin the cube left.", woken)
    controller.start()
    _drive(controller)
    assert woken == ["woken"]
    assert controller._prompts == ["spin the cube left"]


def test_controller_wakes_on_a_question_to_her() -> None:
    woken: list[str] = []
    controller = _make_controller("Voxel, what's the price of Bitcoin?", woken)
    controller.start()
    _drive(controller)
    assert woken == ["woken"]
    assert controller._prompts == ["what's the price of Bitcoin"]


@pytest.mark.parametrize("heard", [
    "Fox News said...",
    "Voxel art is fun.",
    "Box the leftovers before the party.",
])
def test_controller_never_wakes_on_narration(heard: str) -> None:
    woken: list[str] = []
    controller = _make_controller(heard, woken)
    controller.start()
    _drive(controller)
    assert woken == []
    assert controller._prompts == []


# ------------------------------------------------- task vdict3: wake-word-free dictation (#87, #188 cause 4)
# rhY's field log (issue #188): "Start dictation." was dropped twice as no-wake; only
# "Voxa start dictation." worked. #87 (closed) asked that a bare "Dictation" start
# dictation. The ONE request that needs no wake word in conversation mode is a
# whole-utterance dictation start - exact phrase only, punctuation-insensitive.
# Paused (#136) stays wake-word-only.


def test_bare_start_dictation_starts_dictation_without_a_wake_word() -> None:
    woken: list[str] = []
    events: list[str] = []
    controller = _make_controller("Start dictation.", woken)
    controller.on_wakeless_dictation = events.append
    controller.start()
    _drive(controller)
    assert controller._prompts == ["Start dictation."]
    assert events == ["Start dictation."]  # a distinct barge.log event, not a no-wake drop
    assert woken == []  # no wake word was spoken: she is not woken, the request just runs


def test_start_dictation_with_a_destination_needs_no_wake_word() -> None:
    woken: list[str] = []
    controller = _make_controller("start dictation in Pluma", woken)
    controller.start()
    _drive(controller)
    assert controller._prompts == ["start dictation in Pluma"]
    assert woken == []


def test_a_bare_dictation_request_is_dropped_while_paused() -> None:
    """Issue #136: paused, nothing but the wake word may act - even an exact dictation start."""
    woken: list[str] = []
    controller = _make_controller("Start dictation.", woken)
    controller.is_paused = lambda: True
    controller.start()
    _drive(controller)
    assert controller._prompts == []
    assert woken == []


@pytest.mark.parametrize("heard", [
    "The dictation was garbled.",
    "I really enjoy dictation.",
    "Start the dictation of the minutes, please.",
])
def test_a_sentence_merely_containing_dictation_never_acts(heard: str) -> None:
    woken: list[str] = []
    controller = _make_controller(heard, woken)
    controller.start()
    _drive(controller)
    assert controller._prompts == []
    assert woken == []