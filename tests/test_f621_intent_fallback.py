"""f621: the tiny resident brain extracts the intent when the rule router misses (#69 plan item 3).

Fake ask callables and fake apps only: no Ollama, no audio, no display, no network. The
fallback answers inside the wall budget or returns None, and the miss path still reaches
the free model turn whenever it does.

f633 adds the window-level pins: with no Ollama model selected the shot must still run
before the "No model is selected yet." toast, an interpreter turn is never hijacked, and
the mail/document/planner utterances keep working without a model.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import voxa
from voxa.agent import repeat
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

    def begin_task(self, caption: str):
        return None

    def prompt_accepted(self, token: int) -> None:
        pass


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


MISS = "what is the capital of France"


class FakeHistory:
    def __init__(self) -> None:
        self.users: list[str] = []

    def add_user(self, text: str) -> None:
        self.users.append(text)

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.users[-1]}] if self.users else []


def _miss_app(tmp_path, monkeypatch, *, ollama_model="", brain_answer=VALID, brain_file=True,
              interpreter_active=False):
    """A fake app shaped exactly like the window ask_ai needs: no GTK window, no mic,
    no Ollama server, no network. ``MainWindow.ask_ai`` runs unbound on it, so the real
    miss-path order in window.py is what the assertions see."""
    MainWindow = pytest.importorskip("voxa.window").MainWindow
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("FACTBASE_DIR", str(tmp_path / "factbase"))
    model = tmp_path / "spaced-0.8b.gguf"
    if brain_file:
        model.write_text("gguf")
    else:
        model = tmp_path / "missing-0.8b.gguf"  # never created: little_brain_ask finds no file
    brain = FakeLittleBrain(brain_answer)
    ran: list[tuple[ToolCall, str]] = []
    toasts: list[str] = []
    refreshed: list[int] = []
    asked: list[dict] = []
    drafted: list[dict] = []
    browsed: list[str] = []
    app = SimpleNamespace(
        settings=SimpleNamespace(ollama_model=ollama_model, ai_backend="llamacpp",
                                 llamacpp_model=str(model)),
        assistant=FakeAssistant(),
        tools=SimpleNamespace(names=lambda: list(VOCABULARY), describe=lambda: ""),
        _ai_client=lambda: brain,
        _chat_model=lambda: ollama_model or "spaced-0.8b",
        _run_tool=lambda call, prompt: ran.append((call, prompt)),
        _refresh_ollama_models=lambda: refreshed.append(1),
        _toast=lambda text: toasts.append(text),
        _log_action=lambda *args, **kwargs: None,
        _restore_reply_language=lambda: None,
        _stop_dictation_for_action=lambda: None,
        conversation_active=False,
        transcript_view=object(),
        response_view=object(),
        _get_text=lambda view: "",
        _set_text=lambda view, text: None,
        _radio_reply=lambda prompt: False,
        _save_flow=None,
        _mail_flow=None,
        _issue_flow=None,
        _external_dictation=False,
        routine_store=SimpleNamespace(match=lambda prompt: None),
        interpreter_session=SimpleNamespace(active=interpreter_active),
        _last_action=repeat.LastAction(),
        _interpreter_turn=lambda: None,
        _begin_query=lambda: (7, threading.Event()),
        _conversation_history=FakeHistory(),
        _query=SimpleNamespace(
            pending_user_generation=None,
            ask=lambda **kwargs: asked.append(kwargs),
            draft=lambda **kwargs: drafted.append(kwargs),
            browse=lambda prompt, generation, cancel_event: browsed.append(prompt),
        ),
        _last_request=None,
        _last_user_prompt=None,
        _reply_language=None,
        _own_language=lambda: "English",
        _end_query_task=lambda outcome, detail="": None,
        shell=SimpleNamespace(exchange_panel=SimpleNamespace(show_question=lambda prompt: None)),
        ask_button=SimpleNamespace(set_sensitive=lambda sensitive: None),
        _set_status=lambda text, busy=False: None,
        _start_gpu_monitor=lambda: None,
        _tool_ran_for_request=False,
    )
    # The real draft/plan/browse paths run against the fake query and UI, so the
    # measurements below are what window.py actually does without a model.
    app._draft_and_act = lambda prompt, system_prompt, user_prompt, label, finish: \
        MainWindow._draft_and_act(app, prompt, system_prompt, user_prompt, label, finish)
    app._plan_and_run = lambda prompt: MainWindow._plan_and_run(app, prompt)
    app._browse_and_report = lambda prompt: MainWindow._browse_and_report(app, prompt)
    return SimpleNamespace(app=app, brain=brain, ran=ran, toasts=toasts, refreshed=refreshed,
                           asked=asked, drafted=drafted, browsed=browsed, MainWindow=MainWindow)


def test_a_missed_utterance_reaches_the_shot_when_no_ollama_model_is_selected(tmp_path, monkeypatch):
    """f633 (#69 item 3): with no Ollama model selected the tiny always-loaded brain still
    gets its shot before the "No model is selected yet." toast; a valid shot runs the tool
    and returns before any toast or free-chat turn."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, MISS)
    assert len(t.brain.prompts) == 1  # the shot ran, despite no ollama_model
    assert t.ran == [(ToolCall("open_site", {"name": "gmail"}), MISS)]
    assert t.toasts == []  # the tool ran before the toast block
    assert t.asked == []  # no free-chat turn


def test_no_model_at_all_still_toasts_after_the_failed_shot(tmp_path, monkeypatch):
    """(a) No Ollama model and no little-brain file: the shot cannot run, the toast still
    fires (with the picker refresh), and the free-chat turn stays untouched exactly as today."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_file=False)
    t.MainWindow.ask_ai(t.app, MISS)
    assert t.brain.prompts == []  # little_brain_ask found no model file: never asked
    assert t.toasts == ["No model is selected yet."]
    assert t.refreshed == [1]
    assert t.ran == []
    assert t.asked == []  # the free-chat turn never runs, as today


def test_with_a_model_selected_the_turn_is_exactly_as_today(tmp_path, monkeypatch):
    """(b) ollama_model set: no toast, the shot still runs in the same place, and a failed
    shot still falls through to the free-chat turn with the same prompt and model."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="tiny", brain_answer="sorry, I cannot")
    t.MainWindow.ask_ai(t.app, MISS)
    assert t.toasts == []
    assert len(t.brain.prompts) == 1  # the shot still runs with a model selected
    assert t.ran == []
    assert len(t.asked) == 1
    assert t.asked[0]["prompt"] == MISS
    assert t.asked[0]["heard"] == MISS
    assert t.asked[0]["model"] == "tiny"


def test_an_interpreter_turn_is_never_hijacked_by_the_shot(tmp_path, monkeypatch):
    """(c) Interpreter session active with no model selected: the heard words are a
    translation, not an intent - the turn toasts and returns, the shot never runs."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID, interpreter_active=True)
    t.MainWindow.ask_ai(t.app, MISS)
    assert t.toasts == ["No model is selected yet."]
    assert t.brain.prompts == []  # no shot on a translation turn
    assert t.ran == []
    assert t.asked == []


def test_a_mail_utterance_with_no_model_reaches_the_draft_path_without_crashing(tmp_path, monkeypatch):
    """(e) The legacy parsers stay in front of the shot: a mail utterance with no model
    selected reaches the draft path (measured: cold_check is the empty selection)."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "draft an email to sam about the meeting")
    assert len(t.drafted) == 1
    assert t.drafted[0]["cold_check"] == ""
    assert t.toasts == []
    assert t.asked == [] and t.browsed == []


def test_a_document_utterance_with_no_model_reaches_the_draft_path_without_crashing(tmp_path, monkeypatch):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "compose a letter about the picnic")
    assert len(t.drafted) == 1
    assert t.drafted[0]["cold_check"] == ""
    assert t.toasts == []


def test_a_planner_utterance_with_no_model_reaches_the_draft_path_without_crashing(tmp_path, monkeypatch):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "copy the text and save the file")
    assert len(t.drafted) == 1
    assert t.drafted[0]["cold_check"] == ""
    assert t.toasts == []


def test_a_browser_utterance_with_no_model_reaches_the_browse_path_without_crashing(tmp_path, monkeypatch):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "find the price on github")
    assert t.browsed == ["find the price on github"]
    assert t.toasts == []
    assert t.drafted == []


def test_the_shot_wiring_sits_before_the_no_model_toast_block():
    """f633: the structural pin - handle_miss runs before the "No model is selected yet."
    block in ask_ai, so the tiny brain always gets its shot first."""
    source = (Path(voxa.__file__).parent / "window.py").read_text(encoding="utf-8")
    shot = source.index("intent_fallback.handle_miss(self, prompt)")
    toast = source.index("if not self.settings.ollama_model:")
    assert shot < toast

def test_a_read_back_utterance_never_reaches_the_model(tmp_path, monkeypatch):
    """Task vdict10 (crhy/voxa#188): the field's "Voxa, read that back to me." sat on
    Thinking for three minutes because it fell through to the model. It now routes to a
    deterministic tool call before any model machinery runs; test_agent_intents.py pins
    the tool's handler speaking the dictated text itself."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="qwen3-4b", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "read that back to me")
    assert t.ran == [(ToolCall("read_back_last", {}), "read that back to me")]
    assert t.asked == []  # no free-chat turn: the model was never called
    assert t.brain.prompts == []  # the little brain never got a shot either
    assert t.drafted == [] and t.browsed == []
    assert t.toasts == []
