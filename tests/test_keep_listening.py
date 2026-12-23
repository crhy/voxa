"""Nothing but the user, by name, takes Voxa offline (#212), and one bad utterance never ends her hearing (#213)."""

import threading
import time

import pytest
from test_conversation import _drain, _feed_utterance, _make_controller

from voxa import conversation as conversation_module


@pytest.mark.parametrize("heard", ["Bye.", "Done.", "Turn off.", "See you!", "Offline.", "Go offline."])
def test_goodbye_without_her_name_does_not_take_her_offline(heard) -> None:
    controller, prompts, exits = _make_controller([heard, "Voxa, hello there"])
    controller.prompt_whisper = controller.wake_whisper  # one model, so each utterance reads one line
    controller.start()
    _feed_utterance(controller)
    assert controller.thread.is_alive()
    _feed_utterance(controller)
    _drain(controller)
    assert exits == []
    assert prompts == ["hello there"]


def test_goodbye_by_name_still_goes_offline_at_once() -> None:
    controller, _prompts, exits = _make_controller(["Voxa, go offline."])
    controller.start()
    _feed_utterance(controller)
    controller.thread.join(timeout=3.0)
    assert exits == ["goodbye"]
    assert not controller.thread.is_alive()


def test_goodbye_answers_an_open_question_without_her_name() -> None:
    controller, _prompts, exits = _make_controller(["Goodbye."])
    controller.start()
    controller.arm_prompt()
    _feed_utterance(controller)
    controller.thread.join(timeout=3.0)
    assert exits == ["goodbye"]


def test_goodbye_in_the_follow_up_window_needs_no_name() -> None:
    controller, _prompts, exits = _make_controller(["Goodbye."])
    controller.start()
    controller.open_followup(8.0)
    _feed_utterance(controller)
    controller.thread.join(timeout=3.0)
    assert exits == ["goodbye"]


def test_her_name_found_only_by_the_accurate_model_still_goes_offline() -> None:
    controller, prompts, exits = _make_controller(["Go offline."])
    controller.prompt_whisper = type("Accurate", (), {
        "model_name": "accurate", "transcribe": lambda self, *a, **k: "Voxa, go offline."})()
    controller.start()
    _feed_utterance(controller)
    controller.thread.join(timeout=3.0)
    assert exits == ["goodbye"]
    assert prompts == []


def test_one_bad_utterance_does_not_end_her_hearing(monkeypatch) -> None:
    controller, prompts, _exits = _make_controller(["Voxa, first", "Voxa, second one"])
    controller.prompt_whisper = controller.wake_whisper
    said: list[str] = []
    controller.on_status = said.append
    real = conversation_module.detect_exit_phrase
    calls = {"n": 0}

    def breaks_once(*args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("one bad transcript")
        return real(*args)

    monkeypatch.setattr(conversation_module, "detect_exit_phrase", breaks_once)
    controller.start()
    _feed_utterance(controller)
    time.sleep(0.4)
    assert controller.thread.is_alive()
    _feed_utterance(controller)
    _drain(controller)
    assert prompts == ["second one"]
    assert sum("went wrong" in line for line in said) == 1


def test_a_permanent_fault_neither_spins_nor_blocks_stopping(monkeypatch) -> None:
    controller, _prompts, _exits = _make_controller(["x"])
    calls = {"n": 0}

    def always(*_args):
        calls["n"] += 1
        raise RuntimeError("broken")

    monkeypatch.setattr(controller, "_next_segment", always)
    controller.start()
    time.sleep(1.0)
    assert calls["n"] < 10
    controller.stop()
    assert not controller.thread.is_alive()
    assert threading.active_count() < 50
