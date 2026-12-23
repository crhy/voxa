"""Where a sentence goes when no rule matched it: mail, documents, plans and the web first, then a plain answer.

``MainWindow.ask_ai`` runs unbound on a stand-in window: no GTK, no microphone, no Ollama, no network.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from voxa.agent.hearing import normalize
from voxa.agent.intents import ToolCall

VOCABULARY = ["open_site", "compose_gmail", "now_playing"]
VALID = '{"tool": "open_site", "args": {"name": "gmail"}}'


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
        model = tmp_path / "missing-0.8b.gguf"  # never created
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
        _ringer=SimpleNamespace(answered=lambda: False),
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
        _last_tool_call=None,
        interpreter_session=SimpleNamespace(active=interpreter_active),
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
    app._answer = lambda prompt, interpreter_turn=None: MainWindow._answer(app, prompt, interpreter_turn)
    app._finish_plan = lambda prompt, answer: MainWindow._finish_plan(app, prompt, answer)
    app._without_a_plan = lambda prompt: MainWindow._without_a_plan(app, prompt)
    app._browse_and_report = lambda prompt: MainWindow._browse_and_report(app, prompt)
    return SimpleNamespace(app=app, brain=brain, ran=ran, toasts=toasts, refreshed=refreshed,
                           asked=asked, drafted=drafted, browsed=browsed, MainWindow=MainWindow)


@pytest.mark.parametrize("said", ["I had a rough day at work", "I can't sleep", MISS])
def test_ordinary_talk_goes_straight_to_one_answer_and_runs_no_tool(tmp_path, monkeypatch, said):
    """A small brain that is asked to pick a tool picks one: "I had a rough day at work" cancelled the reminders."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="tiny", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, said)
    assert t.ran == []
    assert [asked["heard"] for asked in t.asked] == [said]
    assert t.brain.prompts == []  # no hidden question before the answer: it kept her silent


@pytest.mark.parametrize("said", ["Go on.", "Look, I'm not angry.", "Bring it on!", "Stop, you're making me laugh."])
def test_talk_that_begins_with_a_verb_is_answered_and_never_planned(tmp_path, monkeypatch, said):
    """#237: the plan request holds every tool, about 6,000 tokens, and then she could not work out how to do it."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="tiny")
    t.MainWindow.ask_ai(t.app, said)
    assert t.drafted == [] and t.ran == []
    assert [asked["heard"] for asked in t.asked] == [normalize(said)]


@pytest.mark.parametrize("answer", ["I am not sure what you mean.", '{"steps": []}', VALID])
def test_without_a_usable_plan_she_answers(tmp_path, monkeypatch, answer):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="tiny")
    t.MainWindow.ask_ai(t.app, "find out who did it")
    assert len(t.drafted) == 1 and t.asked == []
    assert t.drafted[0]["finish"](answer) is None  # nothing to say: the answer is on its way
    assert [asked["heard"] for asked in t.asked] == ["find out who did it"]


def test_a_chain_of_commands_without_a_plan_is_not_talked_about_as_if_it_was_done(tmp_path, monkeypatch):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="tiny")
    t.MainWindow.ask_ai(t.app, "open gmail and start a new message")
    assert t.drafted[0]["finish"]('{"steps": []}') == "I couldn't work out how to do that."
    assert t.asked == []


def test_without_a_model_she_says_so(tmp_path, monkeypatch):
    t = _miss_app(tmp_path, monkeypatch, ollama_model="", brain_file=False)
    t.MainWindow.ask_ai(t.app, MISS)
    assert t.toasts == ["No model is selected yet."]
    assert t.refreshed == [1]
    assert t.ran == [] and t.asked == []


def test_a_mail_utterance_with_no_model_reaches_the_draft_path_without_crashing(tmp_path, monkeypatch):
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


def test_a_read_back_utterance_never_reaches_the_model(tmp_path, monkeypatch):
    """Task vdict10 (crhy/voxa#188): the field's "Voxa, read that back to me." sat on
    Thinking for three minutes because it fell through to the model. It now routes to a
    deterministic tool call before any model machinery runs; test_agent_intents.py pins
    the tool's handler speaking the dictated text itself."""
    t = _miss_app(tmp_path, monkeypatch, ollama_model="qwen3-4b", brain_answer=VALID)
    t.MainWindow.ask_ai(t.app, "read that back to me")
    assert t.ran == [(ToolCall("read_back_last", {}), "read that back to me")]
    assert t.asked == []  # no free-chat turn: the model was never called
    assert t.brain.prompts == []
    assert t.drafted == [] and t.browsed == []
    assert t.toasts == []
