from __future__ import annotations

import logging
import threading
import time

import pytest

from voxa.conversation import (
    ConversationController,
    ConversationHistory,
    detect_addressed_exit_phrase,
    detect_exit_phrase,
    strip_wake_word,
)
from voxa.vocabulary import build_hint


def test_strip_wake_word_returns_none_when_absent() -> None:
    assert strip_wake_word("what time is it", "computer") is None


def test_strip_wake_word_returns_empty_remainder_for_bare_wake_word() -> None:
    assert strip_wake_word("Computer", "computer") == ""


def test_strip_wake_word_returns_trailing_command_in_same_utterance() -> None:
    assert (
        strip_wake_word("Computer, what's the weather today", "computer")
        == "what's the weather today"
    )


def test_strip_wake_word_is_case_insensitive_and_matches_multi_word_phrase() -> None:
    assert strip_wake_word("Hey Voice Assistant tell me a joke", "hey voice assistant") == "tell me a joke"


def test_strip_wake_word_with_empty_configured_word_never_matches() -> None:
    assert strip_wake_word("computer", "") is None


def test_detect_exit_phrase_matches_cancel_phrases() -> None:
    for utterance in ("Never mind.", "CANCEL", "Forget it!", "nevermind"):
        assert detect_exit_phrase(utterance) == "cancel", utterance


def test_detect_exit_phrase_matches_goodbye_phrases() -> None:
    for utterance in ("Goodbye", "Bye", "Goodbye for now", "See you!", "That's all", "thats all", "Done"):
        assert detect_exit_phrase(utterance) == "goodbye", utterance


def test_detect_exit_phrase_matches_addressed_and_polite_offline_commands() -> None:
    for utterance in (
        "Voxa, go offline.",
        "Hey Voxa, please go offline",
        "Voxer, go off-line",
        "Could you go offline?",
        "Go offline now",
        "Turn yourself off",
    ):
        assert detect_exit_phrase(utterance, "voxa") == "goodbye", utterance


def test_detect_exit_phrase_ignores_plain_questions() -> None:
    for utterance in (
        "never mind that detail, what's the weather?",
        "good",
        "I'm done with my homework",
        "can you stop the weather updating?",
        "bye, and tell me a joke later",
        "Voxa, tell me why the server went offline",
        "When could you go offline?",
    ):
        assert detect_exit_phrase(utterance, "voxa") is None, utterance


def test_addressed_exit_phrase_is_safe_for_interrupting_own_speech() -> None:
    assert detect_addressed_exit_phrase("Voxa, go offline", "voxa") == "goodbye"
    assert detect_addressed_exit_phrase("Hey Voxa, please go offline", "voxa") == "goodbye"
    assert detect_addressed_exit_phrase("Voxer, turn yourself off", "voxa") == "goodbye"
    # While Voxa is speaking, an unaddressed echo must never trip the kill switch.
    assert detect_addressed_exit_phrase("go offline", "voxa") is None
    assert detect_addressed_exit_phrase("the server went offline", "voxa") is None


def test_detect_exit_phrase_requires_exact_utterance() -> None:
    assert detect_exit_phrase("please cancel that") is None
    assert detect_exit_phrase("goodbye everyone") is None


def test_system_prompt_survives_many_turns() -> None:
    history = ConversationHistory("You are Voxa.", max_turns=24)
    for i in range(50):
        history.add_user(f"question {i}")
        history.add_assistant(f"answer {i}")

    messages = history.messages()
    assert messages[0] == {"role": "system", "content": "You are Voxa."}
    assert messages[-1] == {"role": "assistant", "content": "answer 49"}


def test_turn_limit_evicts_only_oldest_turns() -> None:
    history = ConversationHistory("You are Voxa.", max_turns=4)
    for i in range(10):
        history.add_user(f"question {i}")
        history.add_assistant(f"answer {i}")

    messages = history.messages()
    assert len(messages) == 5
    assert messages[1] == {"role": "user", "content": "question 8"}


def test_drop_last_and_clear_only_touch_turns() -> None:
    history = ConversationHistory("You are Voxa.", max_turns=4)
    history.add_user("question")
    history.add_assistant("answer")
    history.drop_last()
    assert history.messages() == [
        {"role": "system", "content": "You are Voxa."},
        {"role": "user", "content": "question"},
    ]
    history.drop_last()
    history.drop_last()
    assert history.messages() == [{"role": "system", "content": "You are Voxa."}]
    history.add_user("question")
    history.clear()
    assert history.messages() == [{"role": "system", "content": "You are Voxa."}]


class StoppingTranscriber:
    """Sets the controller's stop event mid-"transcription"."""

    def __init__(self, controller: ConversationController) -> None:
        self.controller = controller

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        self.controller.stop()
        return "voxa, what time is it"


def test_stop_during_transcription_drops_prompt_callback() -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    quiet = (b"\x00\x00" * 1000, 0.0)

    prompts: list[str] = []
    woken: list[bool] = []
    controller = ConversationController(
        wake_whisper=object(),
        prompt_whisper=object(),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=5.0,
        on_woken=lambda: woken.append(True),
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller.wake_whisper = StoppingTranscriber(controller)

    controller.start()
    for _ in range(10):
        controller.feed(*loud)
    for _ in range(5):
        controller.feed(*quiet)
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)

    assert prompts == []
    assert woken == []


class BlockingWhisper:
    """Holds the worker inside a transcription until released, reproducing a conversation
    stuck mid-utterance when stop()/a restart arrives (issue #173)."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.block = threading.Event()

    def transcribe(self, segment, language, hint="", hotwords="", **kwargs) -> str:
        self.entered.set()
        self.block.wait(5.0)
        return ""


def _live_conversation_workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate()
            if t.name == "conversation-worker" and t.is_alive()]


def test_double_start_stop_never_doubles_the_worker(monkeypatch) -> None:
    """Issue #173: the old stop() returned without joining and the old start() overwrote
    self.thread unconditionally (and spawned a fresh hint builder every time), so a restart
    could stack a SECOND conversation-worker on top of one still inside a long transcription,
    and clear the SHARED stop event the superseded worker's segment loop was still polling.
    The handle must survive until the worker is really gone, and a restart must wait for the
    old worker to exit rather than double up."""
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    controller = ConversationController(
        wake_whisper=BlockingWhisper(),
        prompt_whisper=BlockingWhisper(),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=5.0,
        on_woken=lambda: None,
        on_prompt=lambda _text: None,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller.start()
    loud = (b"\x00\x10" * 1000, 1000.0)
    quiet = (b"\x00\x00" * 1000, 0.0)
    for _ in range(10):
        controller.feed(*loud)
    for _ in range(5):
        controller.feed(*quiet)
    assert controller.wake_whisper.entered.wait(3.0), \
        "the worker never reached the blocking transcription"

    # stop() while the worker is blocked: the join times out and the handle must stay.
    controller.stop()
    assert controller.thread is not None and controller.thread.is_alive(), \
        "stop() must keep the thread handle while the worker is still inside a long call"
    assert len(_live_conversation_workers()) == 1

    # Restart: release the blocked worker, then start again. Exactly one worker may exist.
    controller.wake_whisper.block.set()
    controller.start()
    assert len(_live_conversation_workers()) == 1, \
        f"a restart stacked a second worker: {len(_live_conversation_workers())} alive"
    controller.stop()
    assert len(_live_conversation_workers()) == 0


def test_strip_wake_word_tolerates_close_misspelling_at_start() -> None:
    assert strip_wake_word("Vox, what time is it", "voxa") == "what time is it"
    assert strip_wake_word("Voxer what time is it", "voxa") == "what time is it"


def test_strip_wake_word_fuzzy_does_not_fire_on_ordinary_speech() -> None:
    assert strip_wake_word("what time is it", "voxa") is None
    assert strip_wake_word("Mark, sir, what time is it?", "voxa") is None
    assert strip_wake_word("the voice is loud", "voxa") is None


# Issue #72, task v11e step 2: her name on a quiet, far microphone. The tiny model
# mis-hears "Voxa" several ways; each must be recognised at the START of the utterance.
# (A word that merely rhymes is rejected by the strict resume gate, tested in
# tests/test_pausepolicy.py, not by the loose wake-word matcher.)
def test_wake_word_phonetic_mishearings_matched_at_the_start() -> None:
    for heard, want in {
        "Boxa, open Pluma": "open Pluma",
        "Vox what time is it": "what time is it",
        "Vatza what time is it": "what time is it",
        "Bazaar what windows are open": "what windows are open",
        "Voxo open the map": "open the map",
        "Fox-a open the map": "open the map",
        "vox a open the map": "open the map",
        "Voxer, what time is it": "what time is it",
    }.items():
        assert strip_wake_word(heard, "voxa") == want, heard


def test_wake_word_phonetic_never_fires_mid_sentence() -> None:
    # the same mis-hearings, but not at the start: never addressed to her
    for heard in ("tell me about vox", "describe the box", "open the map vox",
                  "the vatza", "a fox a", "we open the map"):
        assert strip_wake_word(heard, "voxa") is None, heard


def test_a_rhyming_ordinary_word_never_wakes_her_on_resume() -> None:
    # The loose matcher may still see a near-miss, but the strict pause-resume gate
    # (voxa/pausepolicy.wake_allowed) refuses to wake her on an ordinary word or a
    # word that is not an address.
    from voxa.pausepolicy import wake_allowed

    for heard in ("box open the map", "fox run", "voice assistant", "we open the map",
                  "forget it all", "voxel of the day", "locks the drawer"):
        allowed, _rest, why = wake_allowed(heard, "voxa")
        assert not allowed, (heard, why)


def _shared_controller(texts: list[str]):
    """A controller whose wake and prompt model are one object, so the same-breath
    refinement pass is skipped and each segment is transcribed exactly once."""
    prompts: list[str] = []
    transcriber = QueueTranscriber(texts)
    controller = ConversationController(
        wake_whisper=transcriber,
        prompt_whisper=transcriber,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=0.3,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _s: None,
        on_error=lambda _e: None,
        on_exit=lambda _k: None,
    )
    return controller, prompts


def test_pause_never_cuts_the_wake_word_off_its_request() -> None:
    """Issue #72, task v11e: a short pause splits one spoken request in two. The
    first segment holds the wake word, the second is the tail. The first segment is
    joined onto the tail, not dropped, so the whole request reaches the prompt."""
    controller, prompts = _shared_controller(
        ["voxa open the map for walking directions", "to the library and the door"])
    controller.JOIN_TURN_GAP_SECONDS = 5.0
    controller.start()
    _feed_utterance(controller)  # the half that held "voxa"
    _feed_utterance(controller)  # the half after the pause, with no wake word
    _drain(controller)
    joined = [p for p in prompts if "walking directions to the library" in p]
    assert joined, prompts
    # the lone fragment (no wake word) is never delivered on its own
    assert "to the library and the door" not in prompts


def test_a_long_gap_does_not_join_the_two_turns() -> None:
    controller, prompts = _shared_controller(
        ["voxa open the map", "play some jazz"])
    controller.JOIN_TURN_GAP_SECONDS = 0.0  # the gap is never short enough
    controller.start()
    _feed_utterance(controller)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["open the map"]  # second turn dropped for no wake word, not joined








def test_detect_exit_phrase_stop_and_go_offline() -> None:
    for utterance in ("Stop.", "Stop talking", "stop it", "Stop dictation"):
        assert detect_exit_phrase(utterance) == "stop", utterance
    for utterance in ("Go offline", "go offline.", "Turn off", "Goodbye"):
        assert detect_exit_phrase(utterance) == "goodbye", utterance
    assert detect_exit_phrase("stop the presses and tell me the news") is None


class QueueTranscriber:
    """Returns one queued utterance per segment it is asked to transcribe."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "",
                   mode: str = "command") -> str:
        return self.texts.pop(0) if self.texts else ""


def _make_controller(texts: list[str]) -> tuple[ConversationController, list[str], list[str]]:
    prompts: list[str] = []
    exits: list[str] = []
    controller = ConversationController(
        wake_whisper=QueueTranscriber(texts),
        prompt_whisper=QueueTranscriber(texts),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=0.3,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
        on_exit=exits.append,
    )
    return controller, prompts, exits


def _feed_utterance(controller: ConversationController) -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(5):
        controller.feed(*loud)
    time.sleep(0.25)


def _drain(controller: ConversationController) -> None:
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)


def test_hold_prompt_delivers_two_wake_word_free_utterances() -> None:
    controller, prompts, exits = _make_controller(["the cat sat", "on the mat"])
    controller.start()
    controller.hold_prompt()
    _feed_utterance(controller)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["the cat sat", "on the mat"]
    assert exits == []
    assert controller.keep_prompt


def test_hold_prompt_delivers_stop_as_a_prompt_not_an_exit() -> None:
    controller, prompts, exits = _make_controller(["stop", "cancel the alarm"])
    controller.start()
    controller.hold_prompt()
    _feed_utterance(controller)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["stop", "cancel the alarm"]
    assert exits == []


def test_dictation_switched_on_mid_utterance_caps_that_utterance() -> None:
    """The first dictated sentence must not wait for the long command limit."""
    controller, prompts, _exits = _make_controller(["first words", "more words"])
    controller.max_segment_seconds = 30.0
    controller.silence_seconds = 30.0  # no pauses: only the length limit can end a segment
    controller.start()
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(3):
        controller.feed(*loud)
    time.sleep(0.3)
    # Dictation turns on while this utterance is already being collected.
    controller.hold_prompt()
    for _ in range(200):  # 6.25 s of audio, past the 6 s dictation limit
        controller.feed(*loud)
        time.sleep(0.001)
    deadline = time.monotonic() + 3.0
    while not prompts and time.monotonic() < deadline:
        time.sleep(0.05)
    _drain(controller)
    assert prompts[:1] == ["first words"]


def test_release_prompt_returns_to_wake_word_gated_listening() -> None:
    controller, prompts, exits = _make_controller(["hello there", "hello again"])
    controller.start()
    controller.hold_prompt()
    _feed_utterance(controller)
    controller.release_prompt()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["hello there"]
    assert not controller.keep_prompt


def test_without_hold_prompt_behaviour_is_unchanged() -> None:
    controller, prompts, exits = _make_controller(["hello there", "stop"])
    controller.start()
    _feed_utterance(controller)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == []
    assert exits == ["stop"]


def test_one_breath_wake_word_and_offline_command_exits_immediately() -> None:
    controller, prompts, exits = _make_controller(["Voxa, please go offline."])
    controller.start()
    _feed_utterance(controller)
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)

    assert exits == ["goodbye"]
    assert prompts == []
    assert controller.thread is not None and not controller.thread.is_alive()


class CountingTranscriber:
    """Returns a fixed utterance and counts how many times it was asked."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        self.calls += 1
        return self.text


def _make_early_controller(
    text: str,
    *,
    early_final_pass: bool,
) -> tuple[ConversationController, list[str], CountingTranscriber]:
    prompts: list[str] = []
    wake = CountingTranscriber(text)
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=CountingTranscriber(text),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        early_silence_ms=50,
        early_final_pass=early_final_pass,
        max_segment_seconds=5.0,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    return controller, prompts, wake


def _feed_early_utterance(controller: ConversationController) -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(6):
        controller.feed(*loud)
    time.sleep(0.4)


def test_early_completion_reuses_quick_transcript_when_final_pass_off() -> None:
    controller, prompts, wake = _make_early_controller("voxa open gmail", early_final_pass=False)
    controller.start()
    _feed_early_utterance(controller)
    _drain(controller)
    assert prompts == ["open gmail"]
    assert wake.calls == 1


def test_early_completion_retranscribes_when_final_pass_on() -> None:
    controller, prompts, wake = _make_early_controller("voxa open gmail", early_final_pass=True)
    controller.start()
    _feed_early_utterance(controller)
    _drain(controller)
    assert prompts == ["open gmail"]
    assert wake.calls == 2


class HintRecordingTranscriber:
    """Records the hint and hotwords each utterance is transcribed with."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.hints: list[str] = []
        self.hotwords: list[str] = []

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "",
                   mode: str = "command") -> str:
        self.hints.append(hint)
        self.hotwords.append(hotwords)
        return self.texts.pop(0) if self.texts else ""


def _make_recording_controller(wake: HintRecordingTranscriber, prompt: HintRecordingTranscriber) -> tuple[ConversationController, list[str]]:
    prompts: list[str] = []
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=prompt,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=0.3,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    return controller, prompts


def test_wake_phase_keeps_its_short_hint(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: ["GIMP"])
    wake = HintRecordingTranscriber(["voxa open gimp"])
    controller, prompts = _make_recording_controller(wake, HintRecordingTranscriber([]))
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["open gimp"]
    assert wake.hints and set(wake.hints) == {"Voxa."}
    # Task v11e: the wake model is also handed the name as a hotword, so a quiet far
    # mic biases towards "Voxa" instead of dropping it.
    assert wake.hotwords and set(wake.hotwords) == {"Voxa"}


def test_prompt_model_recovers_wake_word_dropped_from_connected_speech(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber(["tell me the time"])
    prompt = HintRecordingTranscriber(["Voxa, tell me the time"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["tell me the time"]
    assert len(prompt.hints) == 1


def test_prompt_model_refines_same_breath_command_after_wake_is_confirmed(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber(["Voxa tell time"])
    prompt = HintRecordingTranscriber(["tell me the time"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["tell me the time"]


@pytest.mark.parametrize(
    "command",
    ["start dictation in Pluma", "start dictation in Write"],
)
def test_same_breath_targeted_dictation_skips_slow_refinement(monkeypatch, command: str) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber([f"Voxa {command}"])
    prompt = HintRecordingTranscriber(["this should not be used"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == [command]
    assert prompt.hints == []


def test_wake_is_acknowledged_before_same_breath_refinement(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    events: list[str] = []
    wake = HintRecordingTranscriber(["Voxa tell time"])
    prompt = HintRecordingTranscriber(["tell me the time"])
    original_transcribe = prompt.transcribe

    def transcribe(segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        events.append("refine")
        return original_transcribe(segment, language, hint)

    prompt.transcribe = transcribe
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.on_woken = lambda: events.append("woken")
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["tell me the time"]
    assert events == ["woken", "refine"]


def test_second_model_cannot_bypass_wake_word_gate(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber(["tell me the time"])
    prompt = HintRecordingTranscriber(["tell me the time"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == []


def test_prompt_transcription_gets_the_built_vocabulary_hint(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: ["GIMP", "Firefox"])
    expected = build_hint(["GIMP", "Firefox"], "voxa")
    wake = HintRecordingTranscriber([])
    prompt = HintRecordingTranscriber(["open gimp"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    controller.hold_prompt()
    # The vocabulary hint is built on a background thread started in start(); wait
    # for it so the prompt pass is never transcribed before the hint exists.
    hint_deadline = time.monotonic() + 2.0
    while not controller._prompt_hint and time.monotonic() < hint_deadline:
        time.sleep(0.01)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["open gimp"]
    assert prompt.hints == [expected]
    assert wake.hints == []


class _ConstTranscriber:
    """Always returns the same text, so early-check and final pass agree."""

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "",
                   mode: str = "command") -> str:
        return self.text


def _make_followup_controller(text: str) -> tuple[ConversationController, list[str], list[str]]:
    prompts: list[str] = []
    exits: list[str] = []
    controller = ConversationController(
        wake_whisper=_ConstTranscriber(text),
        prompt_whisper=_ConstTranscriber(text),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        max_segment_seconds=0.3,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
        on_exit=exits.append,
    )
    return controller, prompts, exits


def test_followup_delivers_continuation_without_wake_word() -> None:
    controller, prompts, exits = _make_followup_controller("and the hallway too")
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["and the hallway too"]
    assert exits == []


def test_followup_delivers_question_without_wake_word() -> None:
    controller, prompts, exits = _make_followup_controller("what is the weather")
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["what is the weather"]
    assert exits == []


def test_followup_ignores_plain_speech_without_wake_word() -> None:
    controller, prompts, exits = _make_followup_controller("nice weather today")
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == []
    assert exits == []


def test_followup_ignores_speech_after_the_window_closes() -> None:
    controller, prompts, exits = _make_followup_controller("and the hallway too")
    controller.start()
    controller.open_followup(0.05)
    time.sleep(0.1)
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == []
    assert exits == []


def test_dictation_ignores_the_followup_gate() -> None:
    controller, prompts, exits = _make_followup_controller("nice weather today")
    controller.start()
    controller.hold_prompt()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["nice weather today"]
    assert exits == []


def test_the_wake_hint_can_swallow_the_wake_word_and_bare_retry_recovers(monkeypatch) -> None:
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber(["nice to meet you"])

    class HintAwareTranscriber(HintRecordingTranscriber):
        """The wake word survives only a pass with no hint (mirrors real VAD+prompt behaviour)."""

        def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
            self.hints.append(hint)
            return "Voxa, nice to meet you" if not hint else "nice to meet you"

    prompt = HintAwareTranscriber([])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["nice to meet you"]
    # vf04: exactly ONE extra pass, and it is the no-hint one: the wake-hint
    # retry that vf02 inserted is gone, so background speech costs two prompt
    # passes total, not three.
    assert len(prompt.hints) == 2
    assert prompt.hints[0]  # the first pass used a hint
    assert prompt.hints[-1] == ""


def test_background_speech_gets_exactly_two_prompt_passes(monkeypatch) -> None:
    """TV conversation with no wake word: the prompt model runs twice, not three times."""
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    wake = HintRecordingTranscriber(["the weather is fine today"])
    prompt = HintRecordingTranscriber(["the weather is fine today",
                                       "the weather is fine today"])
    controller, prompts = _make_recording_controller(wake, prompt)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == []  # never became a command
    assert len(prompt.hints) == 2


# --- issue #148 (vrel22): bound the redundant Whisper passes a slow machine pays per turn ---


def test_pause_wait_is_bounded_not_unbounded(monkeypatch) -> None:
    """The pause pass is a HEAD START, not a requirement. When it has not landed by the time
    the turn ends, the turn must not block on it forever: the wait is bounded and a timeout
    is a cache miss (the final pass then runs). Before vrel22 the wait was unbounded."""
    monkeypatch.setattr("voxa.conversation.PAUSE_PASS_WAIT_SECONDS", 0.05)
    controller = ConversationController(
        wake_whisper=object(),
        prompt_whisper=object(),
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
    # A pause pass that never lands: the turn must give up on it after the bound, not hang.
    controller._pause_transcriptions[(b"audio", "en", "")] = {"event": threading.Event(), "text": None}
    start = time.monotonic()
    result = controller._take_pause_transcription(b"audio", "en", "")
    elapsed = time.monotonic() - start
    assert result is None
    assert elapsed < 1.0, f"the pause wait was not bounded: {elapsed:.2f}s"


class _CompleteSmartTurn:
    """Smart Turn stub whose acoustic verdict is always "complete", so the probe reaches its
    transcript step (the only part the slow-machine skip and the reuse care about)."""

    def is_complete(self, segment: bytes) -> bool:
        return True


def test_slow_machine_skips_the_endpoint_probe() -> None:
    """The endpoint probe is an optional pass. On a machine the RTF guard says is behind it
    is skipped (None -> the plain silence timing runs) and spends no wake pass; off a slow
    machine it still reads the turn."""
    wake = CountingTranscriber("open the map")
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=CountingTranscriber("open the map"),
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
    controller._smart_turn = _CompleteSmartTurn()
    controller.slow_machine = lambda: True
    assert controller._endpoint_probe(b"audio") is None
    assert wake.calls == 0, "the slow machine must skip the probe before any transcription"
    controller.slow_machine = lambda: False
    controller._endpoint_probe(b"audio")
    assert wake.calls == 1, "off a slow machine the probe still reads the turn"


def test_early_check_reuses_the_endpoint_probe_transcript() -> None:
    """The endpoint probe and the early check read the same turn with the same wake route.
    When the probe already cached exactly this audio, the early check reuses the transcript
    and spends no second wake pass (issue #148: "reuse the endpoint-probe transcript")."""
    wake = CountingTranscriber("voxa open gmail")
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=CountingTranscriber("voxa open gmail"),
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
    with controller._wake_transcript_lock:
        controller._wake_transcript_cache = (b"audio", "voxa open gmail")
    assert controller._early_check(b"audio", controller._early_epoch) is True
    assert wake.calls == 0, "the early check must reuse the cached probe transcript"
    # Any audio the probe did not read is still transcribed: the reuse is exact-match only.
    assert controller._early_check(b"other", controller._early_epoch) is True
    assert wake.calls == 1


def test_slow_machine_skips_the_refine_pass(monkeypatch) -> None:
    """On a machine the RTF guard says is behind, the optional wake refinement (and its
    hintless retry) is skipped: the quick model's transcript is delivered as-is and the
    prompt model spends no pass on it. The quick early check still reads the turn."""
    monkeypatch.setattr("voxa.conversation.refresh_app_names", lambda: [])
    prompts: list[str] = []
    wake = CountingTranscriber("voxa open gmail")
    prompt = CountingTranscriber("voxa open gmail")
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=prompt,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=False,
        early_silence_ms=50,
        early_final_pass=False,
        max_segment_seconds=5.0,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller.slow_machine = lambda: True
    controller.start()
    _feed_early_utterance(controller)
    _drain(controller)
    assert prompts == ["open gmail"]
    assert wake.calls == 1, "the quick early check still reads the turn"
    assert prompt.calls == 0, "the optional refinement pass was skipped on the slow machine"


def test_slow_machine_skip_is_logged_once_per_turn(caplog) -> None:
    """The slow-machine decision is logged once per turn, not once per skipped pass, so a
    slow turn drops the optional passes quietly."""
    controller = ConversationController(
        wake_whisper=object(),
        prompt_whisper=object(),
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
    controller.slow_machine = lambda: True
    with caplog.at_level(logging.INFO):
        first = controller._skip_for_slow_machine()
        second = controller._skip_for_slow_machine()
    assert first and second
    logged = [r for r in caplog.records if "slow machine" in r.getMessage()]
    assert len(logged) == 1, "the skip decision must be logged once, not per pass"
    # A new turn re-arms the once-per-turn log (the flag is reset in _next_segment).
    controller._slow_skip_logged = False
    with caplog.at_level(logging.INFO):
        controller._skip_for_slow_machine()
    assert len([r for r in caplog.records if "slow machine" in r.getMessage()]) == 2


def test_debug_logs_do_not_carry_the_users_raw_words(caplog) -> None:
    """Issue #183: the own-speech filter used to log the user's words verbatim at debug level.
    It now logs a length + short sha256 fingerprint, so what was said never lands on disk."""
    secret = "open the secret document"
    controller, _prompts, _exits = _make_controller([])

    class EchoingOwnSpeech:
        def active(self) -> bool:
            return True

        def features(self, text, protect=None):
            return {}

        def is_echo(self, text, protect=None, evidence=None, confirmed_user=False, **_kw):
            return True

    controller.own_speech = EchoingOwnSpeech()
    with caplog.at_level(logging.DEBUG):
        dropped = controller._filter_own_speech(secret)
    assert dropped is None, "the whole utterance is her own voice: it is dropped"
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("ignored her own words" in m for m in debug)
    assert all(secret not in m for m in debug), "the raw words must not reach the log"
    assert any("sha256:" in m and f"{len(secret)} chars" in m for m in debug)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("and the hallway too", ["and the hallway too"]),
        ("what about tomorrow", ["what about tomorrow"]),
        ("nice weather today", []),
    ],
)
@pytest.mark.parametrize("recent_turn", [False, True])
def test_followup_after_reply_uses_one_pass_and_never_replays_old_command(
    monkeypatch, text: str, expected: list[str], recent_turn: bool,
) -> None:
    wake = HintRecordingTranscriber([])
    prompt = HintRecordingTranscriber([text] * 3)
    controller, prompts = _make_recording_controller(wake, prompt)
    controller._prompt_hint = "Voxa."
    if recent_turn:
        controller._recent_wake_turn = ("voxa tell me a story", time.monotonic())
    controller.open_followup(6.0)
    audio = iter([b"follow-up"])

    def next_segment(_timeout):
        segment = next(audio, None)
        if segment is None:
            controller.stop_event.set()
        else:
            controller._last_segment_onset = controller.followup_started
        return segment

    monkeypatch.setattr(controller, "_next_segment", next_segment)
    controller._run()
    assert prompts == expected
    assert wake.hints == []
    assert prompt.hints == ["Voxa."]
    assert controller._followup_open() == (not expected)
