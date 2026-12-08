"""f621: the tiny resident brain extracts the intent when the rule router misses (#69 plan item 3).

Fake ask callables and fake apps only: no Ollama, no audio, no display, no network. The
fallback answers inside the wall budget or returns None, and the miss path still reaches
the free model turn whenever it does.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import voxa
from voxa.agent.intent_fallback import (
    DEFAULT_BUDGET_SECONDS,
    handle_miss,
    intent_for_miss,
    little_brain_ask,
)
from voxa.agent.intents import ToolCall

VOCABULARY = ["open_site", "compose_gmail", "now_playing"]
VALID = '{"tool": "open_site", "args": {"name": "gmail"}}'


def _fixed(answer: str):
    def ask(text: str) -> str:
        return answer

    return ask


def _counting(answer: str) -> tuple[Callable[[str], str], list[str]]:
    calls: list[str] = []

    def ask(text: str) -> str:
        calls.append(text)
        return answer

    return ask, calls


class FakeLittleBrain:
    def __init__(self, answer: str = '{"tool": null}', on_call=None) -> None:
        self.answer = answer
        self.on_call = on_call
        self.prompts: list[str] = []
        self.models: list[str] = []

    def generate_stream(self, *, model: str, prompt: str, cancel_event, on_chunk, messages=None) -> str:
        if self.on_call is not None:
            self.on_call()
        self.prompts.append(prompt)
        self.models.append(model)
        return self.answer


def _never(*args, **kwargs):
    raise AssertionError("the fallback must not touch a brain it was not given")


def test_valid_json_known_tool_returns_the_call():
    ask, calls = _counting(VALID)
    assert intent_for_miss("open the mail site", ask, VOCABULARY) == ToolCall("open_site", {"name": "gmail"})
    assert len(calls) == 1  # one strict prompt, no retries


def test_the_prompt_carries_the_vocabulary_and_the_request():
    ask, calls = _counting('{"tool": null}')
    intent_for_miss("what is the capital of France", ask, VOCABULARY)
    prompt = calls[0]
    assert "open_site" in prompt and "compose_gmail" in prompt and "now_playing" in prompt
    assert "what is the capital of France" in prompt
    assert "JSON" in prompt


def test_unknown_tool_is_none():
    assert intent_for_miss("do something", _fixed('{"tool": "format_disk", "args": {}}'), VOCABULARY) is None


def test_no_tool_fit_is_none():
    assert intent_for_miss("hello there", _fixed('{"tool": null}'), VOCABULARY) is None


def test_garbage_empty_or_missing_json_is_none():
    for answer in ("", "   ", "I do not know", "open_site", "[1, 2]", '{"tool":', "None", '{"tool": "open_site"}'):
        assert intent_for_miss("open gmail", _fixed(answer), VOCABULARY) is None


def test_wrong_args_shape_is_none():
    for answer in (
        '{"tool": "open_site", "args": "gmail"}',
        '{"tool": "open_site", "args": {"name": 5}}',
        '{"tool": "open_site", "args": {"name": null}}',
    ):
        assert intent_for_miss("open gmail", _fixed(answer), VOCABULARY) is None


def test_ask_raising_is_none():
    def ask(text: str) -> str:
        raise RuntimeError("the little brain is cold")

    assert intent_for_miss("open gmail", ask, VOCABULARY) is None


def test_budget_exhausted_is_none():
    def slow(text: str) -> str:
        time.sleep(0.5)
        return VALID

    assert intent_for_miss("open gmail", slow, VOCABULARY, budget_s=0.05) is None


def test_empty_text_never_asks():
    def ask(text: str) -> str:
        raise AssertionError("the fallback must not ask on empty text")

    assert intent_for_miss("", ask, VOCABULARY) is None
    assert intent_for_miss("   ", ask, VOCABULARY) is None


def test_empty_vocabulary_is_none():
    assert intent_for_miss("open gmail", _fixed(VALID), []) is None


def test_default_budget_is_two_and_a_half_seconds():
    assert DEFAULT_BUDGET_SECONDS == 2.5


def test_little_brain_ask_sends_to_the_local_brain(tmp_path):
    model = tmp_path / "spaced-0.8b.gguf"
    model.write_text("gguf")
    brain = FakeLittleBrain()
    app = SimpleNamespace(
        settings=SimpleNamespace(ai_backend="llamacpp", llamacpp_model=str(model)),
        _ai_client=lambda: brain,
        _chat_model=lambda: "spaced-0.8b",
    )
    ask = little_brain_ask(app)
    assert ask is not None
    assert ask("open gmail") == '{"tool": null}'
    assert brain.prompts == ["open gmail"]
    assert brain.models == ["spaced-0.8b"]


def test_no_little_brain_means_no_ask():
    # Strata, Ollama and cloud backends are never asked here, and a missing model file
    # is never loaded: no callable, and the app's client is never touched.
    for backend in ("strata", "ollama", "openai"):
        app = SimpleNamespace(
            settings=SimpleNamespace(ai_backend=backend, llamacpp_model=""),
            _ai_client=_never,
            _chat_model=_never,
        )
        assert little_brain_ask(app) is None
    app = SimpleNamespace(
        settings=SimpleNamespace(ai_backend="llamacpp", llamacpp_model=""),
        _ai_client=_never,
        _chat_model=_never,
    )
    assert little_brain_ask(app) is None
    app = SimpleNamespace(
        settings=SimpleNamespace(ai_backend="llamacpp", llamacpp_model="/no/such/brain.gguf"),
        _ai_client=_never,
        _chat_model=_never,
    )
    assert little_brain_ask(app) is None


class FakeAssistant:
    def __init__(self) -> None:
        self.generation = 1
        self.offline = False

    def token(self) -> int:
        return self.generation

    def accepts(self, token: int) -> bool:
        return token == self.generation and not self.offline


def _fake_app(tmp_path, answer: str, on_call=None):
    model = tmp_path / "spaced-0.8b.gguf"
    model.write_text("gguf")
    brain = FakeLittleBrain(answer, on_call=on_call)
    ran: list[tuple[ToolCall, str]] = []
    app = SimpleNamespace(
        settings=SimpleNamespace(ai_backend="llamacpp", llamacpp_model=str(model)),
        assistant=FakeAssistant(),
        tools=SimpleNamespace(names=lambda: list(VOCABULARY)),
        _ai_client=lambda: brain,
        _chat_model=lambda: "spaced-0.8b",
        _run_tool=lambda call, prompt: ran.append((call, prompt)),
    )
    return app, brain, ran


def test_a_valid_intent_runs_as_a_tool_call(tmp_path):
    app, brain, ran = _fake_app(tmp_path, VALID)
    assert handle_miss(app, "open the mail site") is True
    assert ran == [(ToolCall("open_site", {"name": "gmail"}), "open the mail site")]
    assert len(brain.prompts) == 1


def test_the_miss_path_still_reaches_chat_when_the_fallback_returns_none(tmp_path):
    # Garbage from the tiny brain: handle_miss is False and no tool ran, so window.py
    # falls through to the free model turn exactly as before.
    app, brain, ran = _fake_app(tmp_path, "sorry, I cannot")
    assert handle_miss(app, "what is the capital of France") is False
    assert ran == []
    assert len(brain.prompts) == 1


def test_offline_while_the_tiny_model_answers_drops_the_stale_intent(tmp_path):
    app, brain, ran = _fake_app(tmp_path, VALID, on_call=lambda: setattr(app.assistant, "offline", True))
    assert handle_miss(app, "open the mail site") is False
    assert ran == []
    assert len(brain.prompts) == 1


def test_the_wiring_exists_in_the_window():
    source = (Path(voxa.__file__).parent / "window.py").read_text(encoding="utf-8")
    assert "intent_fallback.handle_miss(self, prompt)" in source
    assert "intent_fallback," in source