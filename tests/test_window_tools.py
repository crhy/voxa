"""The real window routes recognised commands to tools instead of the model."""

from __future__ import annotations

import threading
import time
from datetime import datetime

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa import apps  # noqa: E402
from voxa.agent import intents  # noqa: E402
from voxa.agent.actionlog import ActionLog  # noqa: E402
from voxa.agent.policy import RiskLevel  # noqa: E402
from voxa.agent.registry import Tool, ToolRegistry  # noqa: E402
from voxa.agent.result import ToolResult  # noqa: E402
from voxa.agent.routines import Routine  # noqa: E402
from voxa.agent.tools import talking  # noqa: E402
from voxa.agent.tools import typing as typing_mod  # noqa: E402
from voxa.agent.tools import windows as windows_mod  # noqa: E402
from voxa.apps import DesktopApp  # noqa: E402
from voxa.audio import AudioDevice  # noqa: E402
from voxa.hardware import MODEL_CATALOG  # noqa: E402
from voxa.ollama import OllamaError  # noqa: E402
from voxa.query_controller import short_model_name  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


def _settle(win, predicate, timeout: float = 5.0) -> bool:
    """Pump the GTK context while a worker thread answers (wall-clock bound)."""
    deadline = time.monotonic() + timeout
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        ctx.iteration(False)
        if predicate():
            return True
        time.sleep(0.001)
    return predicate()


class FakeAudio:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._active = False
        self.recovering = False  # the prompt path's recovery-window gate reads this

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        self.calls.append("start")
        self._active = True

    def stop(self) -> None:
        self.calls.append("stop")
        self._active = False


class FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(
        self,
        text,
        rate,
        voice,
        on_started=None,
        on_done=None,
        on_error=None,
        on_words=None,
    ) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        pass


class FakeClient:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.messages: list[list[dict[str, str]] | None] = []

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str = "") -> bool:
        return True

    def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.queries.append(prompt)
        self.messages.append([dict(message) for message in messages] if messages else None)
        return "Paris."


class LoadingClient:
    def __init__(self, gate: threading.Event, answer: str = "Paris.") -> None:
        self.gate = gate
        self.answer = answer
        self.queries: list[str] = []

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str) -> bool:
        return False

    def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.queries.append(prompt)
        self.gate.wait()
        on_chunk(self.answer)
        return self.answer


class LoadedClient:
    def __init__(self, answer: str = "Paris.") -> None:
        self.answer = answer
        self.queries: list[str] = []

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str) -> bool:
        return True

    def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.queries.append(prompt)
        on_chunk(self.answer)
        return self.answer


class FakeRegistry:
    def __init__(self, speech: str = "Done.") -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.speech = speech

    def call(self, name: str, args: dict[str, str]) -> ToolResult:
        self.calls.append((name, dict(args)))
        return ToolResult.success(self.speech)


def _plan_registry() -> tuple[ToolRegistry, list[tuple[str, dict[str, str]]]]:
    calls: list[tuple[str, dict[str, str]]] = []

    def handler(name: str):
        def run(args: dict[str, str]) -> ToolResult:
            calls.append((name, dict(args)))
            return ToolResult.success("")
        return run

    registry = ToolRegistry()
    registry.register(
        Tool(name="open_site", description="Open a website", parameters={"name": "site"},
             risk=RiskLevel.REVERSIBLE, handler=handler("open_site"), required=("name",))
    )
    registry.register(
        Tool(name="compose_gmail", description="Start a new Gmail message", parameters={},
             risk=RiskLevel.REVERSIBLE, handler=handler("compose_gmail"))
    )
    registry.register(
        Tool(name="press_key", description="Press a key", parameters={"key": "key"},
             risk=RiskLevel.REVERSIBLE, handler=handler("press_key"), required=("key",))
    )
    return registry, calls


class FakePlanClient:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.queries: list[str] = []

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str = "") -> bool:
        return True

    def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.queries.append(prompt)
        return self.answer


@pytest.fixture(scope="module")
def application():
    app = make_test_application("io.github.crhy.voxa.tooltest")
    return app


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    client = FakeClient()
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    win = MainWindow(application)
    win._fake_client = client
    win.action_log = ActionLog(tmp_path / "actions.jsonl")
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = [AudioDevice(identifier="mic", name="Microphone", device=None)]
    win.settings.ollama_model = "tiny"
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def test_open_gmail_goes_to_the_registry_never_to_the_model(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("open gmail")
    assert _settle(window, lambda: registry.calls)
    assert registry.calls == [("open_site", {"name": "gmail"})]
    assert window._fake_client.queries == []
    assert _settle(window, lambda: window._query_task_id is None)


def test_open_gmail_is_logged_as_a_tool_call(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("open gmail")
    assert _settle(window, window.action_log.read)  # written just after the call, on the tool's own thread
    records = window.action_log.read()
    assert len(records) == 1
    assert records[0]["route"] == "tool"
    assert records[0]["tool"] == "open_site"
    assert records[0]["heard"] == "open gmail"
    assert records[0]["ok"] is True


def test_a_model_question_is_logged_as_unrouted(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: window._fake_client.queries)
    records = window.action_log.read()
    # The pre-call record is always the first one written for the question (before the
    # model is called); the completion record may already be in the log by now, so the
    # count is not asserted - the route and the untouched tool registry are.
    assert records and records[0]["route"] == "model"
    assert records[0]["heard"] == "what is the capital of France"
    assert records[0]["ok"] is None
    assert registry.calls == []


def test_send_it_calls_send_gmail_at_once(window) -> None:
    registry = FakeRegistry(speech="")
    window.tools = registry
    window.ask_ai("send it")
    assert _settle(window, lambda: registry.calls)
    assert registry.calls == [("send_gmail", {})]
    assert window._fake_client.queries == []
    assert window.speech.spoken == []


def test_a_real_question_still_asks_the_model(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: window._fake_client.queries)
    assert registry.calls == []
    assert window._fake_client.queries == ["what is the capital of France"]


def test_typed_follow_up_keeps_the_previous_turn(window) -> None:
    window.ask_ai("Who was the oldest Roman emperor?")
    assert _settle(window, lambda: len(window._fake_client.messages) == 1)
    assert _settle(window, lambda: window._query.pending_user_generation is None)

    window.ask_ai("How old was he when he died?")
    assert _settle(window, lambda: len(window._fake_client.messages) == 2)

    messages = window._fake_client.messages[1]
    assert messages is not None
    assert [(message["role"], message["content"]) for message in messages[-3:]] == [
        ("user", "Who was the oldest Roman emperor"),
        ("assistant", "Paris."),
        ("user", "How old was he when he died"),
    ]


def test_open_files_launches_an_app(window, monkeypatch) -> None:
    launched: list[str] = []
    monkeypatch.setattr(
        apps,
        "list_apps",
        lambda: [DesktopApp(name="Files", path="/usr/bin/nautilus")],
    )
    monkeypatch.setattr(apps, "launch", lambda app: launched.append(app.name))
    window.ask_ai("open files")
    assert _settle(window, lambda: launched)
    assert launched == ["Files"]


def test_dictation_pastes_into_the_window_without_the_model(window, monkeypatch) -> None:
    typed: list[str] = []
    erased: list[int] = []
    monkeypatch.setattr(typing_mod, "paste_dictation", lambda text, **kwargs: typed.append(text))
    monkeypatch.setattr(typing_mod, "erase", lambda count: erased.append(count))

    window.ask_ai("start dictating")
    assert window._external_dictation
    assert window._fake_client.queries == []

    window.ask_ai("hello comma world period")
    assert _settle(window, lambda: typed)
    assert typed == ["hello, world. "]
    assert window._fake_client.queries == []

    window.ask_ai("scratch that")
    assert _settle(window, lambda: erased)
    assert erased == [14]
    assert window._last_dictated == ""

    window.ask_ai("stop dictating")
    assert not window._external_dictation
    assert window._fake_client.queries == []


def test_targeted_dictation_focuses_libreoffice_writer_without_waiting(window, monkeypatch) -> None:
    focused: list[str] = []
    monkeypatch.setattr(
        windows_mod,
        "switch_to",
        lambda args: focused.append(args["name"]) or ToolResult.success("Focused."),
    )

    window.ask_ai("start dictation in Write")

    assert window._external_dictation
    assert window._fake_client.queries == []
    assert _settle(window, lambda: bool(focused))
    assert focused == ["LibreOffice Writer"]


def test_going_offline_ends_dictation(window) -> None:
    window.ask_ai("dictate")
    assert window._external_dictation
    window.stop_current_work()
    assert not window._external_dictation


def test_unrouted_command_is_planned_and_run_in_order(window, monkeypatch) -> None:
    request = "open gmail and start a new message"
    assert intents.route(request) is None
    registry, calls = _plan_registry()
    window.tools = registry
    client = FakePlanClient(
        '{"steps": [{"tool": "open_site", "args": {"name": "gmail"}}, '
        '{"tool": "compose_gmail", "args": {}}], '
        '"say": "Opening Gmail and starting a message."}'
    )
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai(request)
    assert _settle(window, lambda: len(calls) == 2)
    assert calls == [("open_site", {"name": "gmail"}), ("compose_gmail", {})]
    assert _settle(window, lambda: window.status_label.get_text() == "Opening Gmail and starting a message.")
    records = window.action_log.read()
    plan_records = [record for record in records if record["route"] == "plan"]
    assert len(plan_records) == 2
    assert [record["tool"] for record in plan_records] == ["open_site", "compose_gmail"]
    assert all(record["ok"] is True and record["heard"] == request for record in plan_records)


@pytest.mark.parametrize("stopped", [False, True])
def test_the_window_lives_while_a_plan_runs_and_stop_ends_it(window, monkeypatch, stopped) -> None:
    """The steps ran on the window's thread: nothing was drawn and "stop" was not heard until the last one was done (#242)."""
    registry, calls = _plan_registry()
    window.tools = registry
    in_step, go_on, ran_in = threading.Event(), threading.Event(), []
    call = registry.call

    def slow_call(name, args):
        ran_in.append(threading.current_thread())
        in_step.set()
        go_on.wait(5)
        return call(name, args)

    monkeypatch.setattr(registry, "call", slow_call)
    client = FakePlanClient('{"steps": [{"tool": "open_site", "args": {"name": "gmail"}}, {"tool": "compose_gmail", "args": {}}], "say": "There you go."}')
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai("open gmail and start a new message")
    assert _settle(window, in_step.is_set)
    assert ran_in[0] is not threading.main_thread() and calls == []
    if stopped:
        window.stop_current_work()
    go_on.set()
    if stopped:
        assert _settle(window, lambda: calls)
        assert not _settle(window, lambda: len(calls) > 1, 1.2)
        assert window.status_label.get_text() != "There you go."
    else:
        assert _settle(window, lambda: window.status_label.get_text() == "There you go.")
        assert len(calls) == 2


def test_say_that_again_means_the_answer_that_was_just_spoken(window, monkeypatch) -> None:
    """An answer spoken while the model still wrote it was forgotten: she repeated the one before it (#246)."""
    monkeypatch.setattr(window, "conversation_active", True)
    monkeypatch.setattr(typing_mod, "LAST_REPLY", "It is four o'clock.")
    monkeypatch.setattr(window.speech, "prepare", lambda text, *_args, **_kwargs: text, raising=False)
    monkeypatch.setattr(window.speech, "speak_prepared", lambda *_args, **_kwargs: None, raising=False)
    window._early = None
    window._early_speech_feed("Whales are mammals, not fish. ", 42)
    assert typing_mod.LAST_REPLY == "Whales are mammals, not fish."
    window._early_speech_feed("They breathe air, just like we do. ", 42)
    window._early_speech_finish("Whales are mammals, not fish. They breathe air, just like we do.", 42)
    window._early_speech_part_done(42)  # the first sentence was heard to its end
    assert typing_mod.LAST_REPLY == "Whales are mammals, not fish. They breathe air, just like we do."
    window._early = None


def test_a_spoken_cancel_gives_the_ask_button_back(window) -> None:
    window.ask_button.set_sensitive(False)
    window._on_conversation_exit("cancel")
    assert window.ask_button.get_sensitive()


def test_speak_slower_is_kept_and_the_sentence_before_is_known(window, monkeypatch) -> None:
    monkeypatch.setattr(window.config_store, "save", lambda settings: None)
    monkeypatch.setattr(window.settings, "tts_rate", 220)
    window._last_request = "My car is on level three."
    window.ask_ai("Speak slower")
    assert _settle(window, lambda: window.settings.tts_rate == 190)
    assert talking.before == "My car is on level three."


def test_a_non_json_plan_reply_fails_cleanly(window, monkeypatch) -> None:
    request = "open gmail and start a new message"
    registry, calls = _plan_registry()
    window.tools = registry
    client = FakePlanClient("I am not sure how to do that.")
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai(request)
    assert _settle(window, lambda: window.status_label.get_text() == "I couldn't work out how to do that.")
    assert calls == []
    records = window.action_log.read()
    plan_records = [record for record in records if record["route"] == "plan"]
    assert len(plan_records) == 1
    assert plan_records[0]["ok"] is False
    assert plan_records[0]["heard"] == request


def test_short_model_name_strips_prefix_and_truncates() -> None:
    assert short_model_name("tiny") == "tiny"
    assert short_model_name("vendor/deep/llama-3-8b") == "llama-3-8b"
    assert short_model_name("x" * 40) == "x" * 27 + "…"


def test_a_cold_model_shows_a_loading_caption(window, monkeypatch) -> None:
    gate = threading.Event()
    client = LoadingClient(gate)
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.settings.ai_backend = "ollama"
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: window.status_label.get_text().startswith("Loading "))
    assert "tiny" in window.status_label.get_text()
    assert window._query.loading_model_since is not None


def test_releasing_the_gate_and_a_chunk_clears_the_caption(window, monkeypatch) -> None:
    gate = threading.Event()
    client = LoadingClient(gate)
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: window.status_label.get_text().startswith("Loading "))
    gate.set()
    assert _settle(window, lambda: window._query.loading_model_since is None)


def test_a_loaded_model_never_shows_a_loading_caption(window, monkeypatch) -> None:
    client = LoadedClient()
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: client.queries)
    assert window._query.loading_model_since is None
    assert not window.status_label.get_text().startswith("Loading ")


def test_a_long_way_round_offers_one_coaching_suggestion(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("open brave")
    assert _settle(window, lambda: len(registry.calls) == 1)
    window.ask_ai("open gmail")
    assert _settle(window, lambda: len(registry.calls) == 2)
    assert _settle(window, lambda: any(r["route"] == "suggestion" for r in window.action_log.read()))
    suggestions = [r for r in window.action_log.read() if r["route"] == "suggestion"]
    assert len(suggestions) == 1
    assert suggestions[0]["detail"] == "direct:open_app>open_site"
    assert suggestions[0]["ok"] is None


def test_coaching_is_off_when_suggestions_are_disabled(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.settings.suggestions_enabled = False
    window.ask_ai("open brave")
    assert _settle(window, lambda: len(registry.calls) == 1)
    window.ask_ai("open gmail")
    assert _settle(window, lambda: len(registry.calls) == 2)
    assert _settle(window, lambda: len(window.action_log.read()) >= 2)
    assert not any(r["route"] == "suggestion" for r in window.action_log.read())


def test_a_browser_request_runs_the_page_aware_planner(window, monkeypatch) -> None:
    request = "find the opening hours on the luigis.com website"
    calls: list[tuple[str, dict[str, str]]] = []

    def handler(name: str):
        def run(args: dict[str, str]) -> ToolResult:
            calls.append((name, dict(args)))
            return ToolResult.success("")
        return run

    registry = ToolRegistry()
    registry.register(
        Tool(name="click_on", description="Click an element", parameters={"text": "text"},
             risk=RiskLevel.REVERSIBLE, handler=handler("click_on"), required=("text",))
    )
    window.tools = registry

    class Session:
        def outline(self):
            return [{"n": 1, "kind": "link", "text": "Opening hours", "placeholder": "", "href": "/hours"}]

        def title(self):
            return "Luigi's"

        def url(self):
            return "https://luigis.com/"

    monkeypatch.setattr("voxa.query_controller.get_session", lambda: Session())

    class BrowserClient:
        def __init__(self) -> None:
            self.answers = iter(
                [
                    '{"tool": "click_on", "args": {"text": "Opening hours"}}',
                    '{"done": true, "say": "Opening hours are 9 to 5."}',
                ]
            )

        def is_busy(self) -> bool:
            return False

        def is_model_loaded(self, model: str = "") -> bool:
            return True

        def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
            return next(self.answers)

    client = BrowserClient()
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai(request)
    assert _settle(window, lambda: calls)
    assert calls == [("click_on", {"text": "Opening hours"})]
    assert _settle(window, lambda: window.status_label.get_text() == "Opening hours are 9 to 5.")
    records = window.action_log.read()
    browser_records = [record for record in records if record["route"] == "browser"]
    assert len(browser_records) == 1
    assert browser_records[0]["tool"] == "click_on"
    assert browser_records[0]["ok"] is True
    assert browser_records[0]["heard"] == request


def test_cancelling_stops_the_browser_task_after_the_current_step(window, monkeypatch) -> None:
    request = "find the opening hours on the luigis.com website"
    calls: list[tuple[str, dict[str, str]]] = []

    def handler(name: str):
        def run(args: dict[str, str]) -> ToolResult:
            calls.append((name, dict(args)))
            return ToolResult.success("")
        return run

    registry = ToolRegistry()
    registry.register(
        Tool(name="click_on", description="Click an element", parameters={"text": "text"},
             risk=RiskLevel.REVERSIBLE, handler=handler("click_on"), required=("text",))
    )
    window.tools = registry

    class Session:
        def outline(self):
            return [{"n": 1, "kind": "link", "text": "Opening hours", "placeholder": "", "href": "/hours"}]

        def title(self):
            return "Luigi's"

        def url(self):
            return "https://luigis.com/"

    monkeypatch.setattr("voxa.query_controller.get_session", lambda: Session())

    class CancelClient:
        def __init__(self) -> None:
            self.n = 0

        def is_busy(self) -> bool:
            return False

        def is_model_loaded(self, model: str = "") -> bool:
            return True

        def generate_stream(self, model, prompt, cancel_event, on_chunk, messages=None) -> str:
            self.n += 1
            if self.n == 1:
                # Block until the test sets the cancel event: the current step is then
                # provably in flight when the cancel arrives, so the loop-top should_stop
                # after it always sees the cancel and the task stops after this step -
                # no race against the test thread's next statement.
                cancel_event.wait()
                return '{"tool": "click_on", "args": {"text": "Opening hours"}}'
            cancel_event.wait()
            return '{"done": true, "say": "Never reported."}'

    client = CancelClient()
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai(request)
    window.query_cancel.set()
    assert _settle(window, lambda: calls)
    assert calls == [("click_on", {"text": "Opening hours"})]
    assert _settle(window, lambda: client.n == 1)
    assert window.status_label.get_text() != "Never reported."
    assert _settle(
        window,
        lambda: any(record["route"] == "browser" for record in window.action_log.read()),
    )
    records = window.action_log.read()
    assert len([record for record in records if record["route"] == "browser"]) == 1


def test_a_model_claim_of_an_action_is_replaced(window, monkeypatch) -> None:
    client = LoadedClient("Done. Brutal Chess is closed.")
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: client.queries)
    assert _settle(window, lambda: any(r["route"] == "false_claim" for r in window.action_log.read()))
    assert window._get_text(window.response_view) == (
        "I couldn't do that. Try saying it as a direct command, like “close Brutal Chess”."
    )
    records = window.action_log.read()
    claims = [record for record in records if record["route"] == "false_claim"]
    assert len(claims) == 1
    assert claims[0]["heard"] == "what is the capital of France"
    assert claims[0]["detail"] == "Done."


def test_a_normal_model_answer_passes_through_unchanged(window, monkeypatch) -> None:
    client = LoadedClient("The capital of France is Paris.")
    monkeypatch.setattr(MainWindow, "_ai_client", lambda self: client)
    window.ask_ai("what is the capital of France")
    assert _settle(window, lambda: client.queries)
    assert _settle(window, lambda: window._get_text(window.response_view) != "")
    assert window._get_text(window.response_view) == "The capital of France is Paris."
    records = window.action_log.read()
    assert not [record for record in records if record["route"] == "false_claim"]


def test_reminders_tick_delivers_due_items_as_toasts(window, monkeypatch) -> None:
    from datetime import timedelta

    from voxa.agent.reminders import Reminder

    toasts: list[str] = []
    monkeypatch.setattr(window.shell, "show_notice", lambda text: toasts.append(text))
    window.reminder_store.add(
        Reminder(id="t1", due=datetime.now() - timedelta(seconds=1), text="10 minutes", kind="timer")
    )
    window.reminder_store.add(
        Reminder(id="r1", due=datetime.now() - timedelta(seconds=1), text="stretch", kind="reminder")
    )
    window._reminders_tick()
    assert len(toasts) == 2
    assert window.reminder_store.upcoming() == []


@pytest.mark.parametrize(("state", "late", "rings"), [("ready", 1, True), ("paused", 1, True), ("offline", 1, False), ("ready", 3600, False)])
def test_an_alarm_rings_when_she_is_active_even_paused_and_not_hours_later(window, monkeypatch, state, late, rings) -> None:
    """rhY 2026-12-24 (#136): a fresh alarm rings while paused exactly as when active -
    same sound, volume, limit and Stop button - and she speaks nothing. Offline stays silent."""
    from datetime import timedelta

    from voxa.agent.reminders import ALARM, Reminder

    played, said, notes = [], [], []
    monkeypatch.setattr(window._ringer, "_play", played.append)
    monkeypatch.setattr(window, "_say_notice", said.append)
    monkeypatch.setattr(window.toast_overlay, "add_toast", lambda toast: notes.append(toast.get_title()))
    monkeypatch.setattr(window.assistant.ports, "start_listening", lambda: None)
    if state in ("ready", "paused"):
        assert window.assistant.activate()
    if state == "paused":
        assert window.assistant.pause()
    monkeypatch.setattr(window._ringer, "_allowed", lambda: window.assistant.is_active)
    window.reminder_store.add(Reminder(id="a1", due=datetime.now() - timedelta(seconds=late), text=ALARM, kind="alarm"))
    window._reminders_tick()
    assert (window._ringer.ringing, len(played)) == (rings, int(rings))
    assert len(notes) == 1 and notes[0].startswith("You missed an alarm: " if late > 600 else "Alarm: ")
    if rings:
        window.ask_ai("I'm awake")
        assert not window._ringer.ringing
        if state == "paused":
            # Answering an alarm while paused ends the ring silently and leaves her paused.
            assert window.assistant.is_paused
            assert said == []
        else:
            assert len(said) == 1 and said[0].startswith("Good ")


def _paused_with_ring(window, monkeypatch) -> list:
    """Pause her and let a fresh alarm ring; returns the list of played chimes."""
    from datetime import timedelta

    from voxa.agent.reminders import ALARM, Reminder

    played: list = []
    monkeypatch.setattr(window._ringer, "_play", played.append)
    monkeypatch.setattr(window.toast_overlay, "add_toast", lambda toast: None)
    monkeypatch.setattr(window.assistant.ports, "start_listening", lambda: None)
    assert window.assistant.activate()
    assert window.assistant.pause()
    monkeypatch.setattr(window._ringer, "_allowed", lambda: window.assistant.is_active)
    window.reminder_store.add(
        Reminder(id="a1", due=datetime.now() - timedelta(seconds=1), text=ALARM, kind="alarm")
    )
    window._reminders_tick()
    assert window._ringer.ringing
    return played


def test_an_alarm_while_paused_rings_and_speaks_nothing(window, monkeypatch) -> None:
    """rhY 2026-12-24 (#136): a fresh alarm rings while paused exactly as when active; she speaks nothing."""
    said: list = []
    monkeypatch.setattr(window, "_say_notice", said.append)
    played = _paused_with_ring(window, monkeypatch)
    assert played, "the alarm did not ring while paused"
    assert said == [], "she spoke while paused"
    assert window.assistant.is_paused


def test_a_timer_and_a_reminder_stay_silent_while_paused(window, monkeypatch) -> None:
    """Timers, reminders and focus keep the silent toast while paused (issue 136)."""
    from datetime import timedelta

    from voxa.agent.reminders import Reminder

    toasts: list = []
    spoken: list = []
    monkeypatch.setattr(window.shell, "show_notice", lambda text: toasts.append(text))
    monkeypatch.setattr(window, "_conversation_speak", lambda text: spoken.append(text))
    monkeypatch.setattr(window.assistant.ports, "start_listening", lambda: None)
    assert window.assistant.activate()
    assert window.assistant.pause()
    now = datetime.now()
    window.reminder_store.add(Reminder(id="t1", due=now - timedelta(seconds=1), text="10 minutes", kind="timer"))
    window.reminder_store.add(Reminder(id="r1", due=now - timedelta(seconds=1), text="stretch", kind="reminder"))
    window._reminders_tick()
    assert len(toasts) == 2
    assert spoken == [], "a timed action spoke while paused"


def test_stop_without_her_name_is_ignored_while_the_alarm_rings(window, monkeypatch) -> None:
    """The same words without "Voxa" are background speech: the ring keeps going, she stays paused."""
    _paused_with_ring(window, monkeypatch)
    window._on_conversation_prompt("stop")
    assert window._ringer.ringing, "a bare 'stop' ended the ring while paused"
    assert window.assistant.is_paused


def test_voxa_stop_while_paused_stops_the_ring_and_leaves_her_paused(window, monkeypatch) -> None:
    """'Voxa, stop' ends the ring and leaves her paused (rhY 2026-12-24, #136)."""
    _paused_with_ring(window, monkeypatch)
    window._on_conversation_prompt("Voxa, stop")
    assert not window._ringer.ringing
    assert window.assistant.is_paused


def test_a_question_with_her_name_ends_the_ring_and_is_answered(window, monkeypatch) -> None:
    """"She should not respond unless she hears Voxa" (rhY 2026-12-24): she hears it, so she answers."""
    _paused_with_ring(window, monkeypatch)
    asked: list = []
    monkeypatch.setattr(window, "ask_ai", lambda text, *a, **k: asked.append(text))
    window._on_conversation_prompt("Voxa, what time is it")
    assert not window._ringer.ringing
    assert not window.assistant.is_paused
    assert asked and "what time is it" in asked[0].lower()


def test_voxa_snooze_while_paused_rings_again_later_and_stays_paused(window, monkeypatch) -> None:
    """'Voxa, snooze' re-arms the alarm, ends the ring and leaves her paused."""
    _paused_with_ring(window, monkeypatch)
    window._on_conversation_prompt("Voxa, snooze")
    assert not window._ringer.ringing
    assert window.assistant.is_paused
    assert _settle(window, lambda: len(window.reminder_store.upcoming()) == 1)
    assert window.reminder_store.upcoming()[0].kind == "alarm"


def test_a_two_step_routine_runs_both_steps_in_order(window) -> None:
    registry = FakeRegistry()
    window.tools = registry
    window.ask_ai("when I say coffee time, open gmail and play music")
    assert _settle(window, lambda: window.routine_store.all())
    window.ask_ai("coffee time")
    assert _settle(window, lambda: len(registry.calls) == 2)
    assert registry.calls == [("open_site", {"name": "gmail"}), ("play_music", {"query": "music"})]
    records = window.action_log.read()
    assert any(r["route"] == "routine" for r in records)


class FailingRegistry(FakeRegistry):
    """Runs every tool, except that one of them raises."""

    def __init__(self, broken: str) -> None:
        super().__init__("It is noon.")
        self.broken = broken

    def call(self, name: str, args: dict[str, str]) -> ToolResult:
        result = super().call(name, args)
        if name == self.broken:
            raise RuntimeError("no such thing")
        return result


def test_again_is_about_the_request_just_before(window) -> None:
    window.tools = registry = FakeRegistry()

    def ask(words: str, count: int) -> list[str]:
        window.ask_ai(words)
        _settle(window, lambda: len(registry.calls) >= count, 0.5)
        return [name for name, _args in registry.calls]

    assert ask("volume up", 1) == ["system_volume"]
    assert ask("again", 2) == ["system_volume"] * 2
    assert ask("once more", 3) == ["system_volume"] * 3
    ask("lock the screen", 4)
    assert registry.calls[-1][0] == "lock_screen"
    assert len(ask("again", 5)) == 4  # not the older volume command


def _spoken_notices(window, monkeypatch) -> list[str]:
    said: list[str] = []
    monkeypatch.setattr(window, "_say_notice", said.append)
    return said


def test_a_failing_step_does_not_stop_the_routine_and_is_named(window, monkeypatch) -> None:
    said = _spoken_notices(window, monkeypatch)
    window.tools = registry = FailingRegistry("open_site")
    window._start_routine(("open gmail", "blorp the zindle", "play music"))
    assert _settle(window, lambda: not window._routine_active)
    assert [name for name, _args in registry.calls] == ["open_site", "play_music"]
    assert said == ["I finished the routine, but these steps did not work: open gmail, blorp the zindle."]


def test_a_routine_that_works_just_says_done(window, monkeypatch) -> None:
    said = _spoken_notices(window, monkeypatch)
    window.tools = FakeRegistry()
    window._start_routine(("open gmail", "play music"))
    assert _settle(window, lambda: not window._routine_active)
    assert said == ["Done."]


def test_a_command_during_a_routine_still_gets_its_own_answer(window, monkeypatch) -> None:
    _spoken_notices(window, monkeypatch)
    release = threading.Event()

    class Slow(FakeRegistry):
        def call(self, name: str, args: dict[str, str]) -> ToolResult:
            if name == "open_site":
                release.wait(5)
            return super().call(name, args)

    window.tools = registry = Slow("It is noon.")
    answers: list[str] = []
    real = window._on_tool_finished
    monkeypatch.setattr(window, "_on_tool_finished", lambda result: (answers.append(result.speech), real(result))[1])
    window._start_routine(("open gmail", "play music"))
    window.ask_ai("volume up")
    assert _settle(window, lambda: answers == ["It is noon."])
    assert "play_music" not in [name for name, _args in registry.calls]
    release.set()
    assert _settle(window, lambda: not window._routine_active)
    assert registry.calls[-1][0] == "play_music"


@pytest.mark.parametrize("kind", ["cancel", "stop"])
def test_stop_ends_the_routine(window, monkeypatch, kind) -> None:
    said = _spoken_notices(window, monkeypatch)
    release = threading.Event()

    class Slow(FakeRegistry):
        def call(self, name: str, args: dict[str, str]) -> ToolResult:
            release.wait(5)
            return super().call(name, args)

    window.tools = registry = Slow()
    window._start_routine(("open gmail", "play music"))
    window._on_conversation_exit(kind)
    assert not window._routine_active
    release.set()
    assert _settle(window, lambda: len(registry.calls) == 1)
    assert not _settle(window, lambda: len(registry.calls) > 1, 0.3)
    assert said == []


def test_the_clock_starts_a_routine_once_and_records_the_end(window, monkeypatch) -> None:
    said = _spoken_notices(window, monkeypatch)
    now = datetime(2026, 11, 13, 17, 0)
    window.routine_store.add(
        Routine("weekly spending", ("weekly spending",), ("open gmail",), weekday=4, at=(17, 0))
    )
    window.tools = registry = FakeRegistry()
    window._run_due_routines(now)
    window._run_due_routines(now)
    assert _settle(window, lambda: not window._routine_active)
    window._run_due_routines(now)
    assert len(registry.calls) == 1
    assert said == ["Done."]
    assert window.routine_runs.cut_off() == []


def test_going_offline_ends_the_routine(window, monkeypatch) -> None:
    said = _spoken_notices(window, monkeypatch)
    release = threading.Event()

    class Slow(FakeRegistry):
        def call(self, name: str, args: dict[str, str]) -> ToolResult:
            release.wait(5)
            return super().call(name, args)

    monkeypatch.setattr(window.assistant.ports, "start_listening", lambda: None)
    assert window.assistant.activate()
    window.tools = registry = Slow()
    window._start_routine(("open gmail", "play music"))
    window.assistant.go_offline()
    release.set()
    assert _settle(window, lambda: not window._routine_active)
    assert len(registry.calls) == 1
    assert said == []


def _children(widget):
    if hasattr(widget, "get_child"):
        child = widget.get_child()
        if child is not None:
            return child
    if hasattr(widget, "get_first_child"):
        return widget.get_first_child()
    return None


def _walk(widget):
    child = _children(widget)
    while child is not None:
        nxt = child.get_next_sibling()
        yield child
        yield from _walk(child)
        child = nxt


def _row_titles(widget):
    return [w.get_title() for w in _walk(widget) if isinstance(w, Adw.ActionRow)]


def _has_label(widget, text):
    return any(isinstance(w, Gtk.Label) and w.get_label() == text for w in _walk(widget))


def _find_entry(widget):
    return next(w for w in _walk(widget) if isinstance(w, Adw.EntryRow))


def _find_pull_button(widget):
    return next(w for w in _walk(widget) if isinstance(w, Gtk.Button) and w.get_label() == "Pull")


def _capture_dialogs(monkeypatch):
    dialogs: list[Adw.Dialog] = []
    real_present = Adw.Dialog.present
    monkeypatch.setattr(
        Adw.Dialog,
        "present",
        lambda dialog, opener: (dialogs.append(dialog), real_present(dialog, opener))[1],
    )
    return dialogs


class FlakyClient:
    def __init__(self) -> None:
        self.calls = 0

    def list_models(self):
        self.calls += 1
        if self.calls == 1:
            raise OllamaError("server not up")
        return ["alpha", "beta"]

    def list_models_detailed(self):
        return []

    def pull_model(self, model, *, cancel_event, on_progress):
        on_progress("downloading", 0, 0)

    def delete_model(self, model):
        pass


class PullClient:
    def __init__(self) -> None:
        self.pulled = False

    def list_models(self):
        return ["newmodel"] if self.pulled else []

    def list_models_detailed(self):
        return []

    def pull_model(self, model, *, cancel_event, on_progress):
        self.pulled = True
        on_progress("downloading", 0, 0)
        on_progress("downloading", 50, 100)

    def delete_model(self, model):
        pass


def _fast_model_wait(monkeypatch):
    monkeypatch.setattr("voxa.window.MODEL_WAIT_ATTEMPTS", 2)
    monkeypatch.setattr("voxa.window.MODEL_WAIT_DELAY", 0.01)
    monkeypatch.setattr("voxa.preferences_mixin.MODEL_WAIT_ATTEMPTS", 2)
    monkeypatch.setattr("voxa.preferences_mixin.MODEL_WAIT_DELAY", 0.01)


def test_dialog_shows_starting_then_the_installed_models(window, monkeypatch) -> None:
    _fast_model_wait(monkeypatch)
    # The "Starting Ollama…" placeholder only lives between the first failed attempt and
    # the retry; _fast_model_wait's 10 ms retry delay is shorter than a starved test thread
    # can stay off the CPU, so both idles land in one pump and the placeholder is never
    # observed. Hold the retry longer than any realistic pump gap.
    monkeypatch.setattr("voxa.preferences_mixin.MODEL_WAIT_DELAY", 0.3)
    window.settings.ai_backend = "ollama"
    shared = FlakyClient()
    monkeypatch.setattr("voxa.window.OllamaClient", lambda *a, **k: shared)
    monkeypatch.setattr("voxa.preferences_mixin.OllamaClient", lambda *a, **k: shared)
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    dialog = dialogs[0]
    assert _settle(window, lambda: "Starting Ollama…" in _row_titles(dialog))
    assert "alpha" not in _row_titles(dialog)
    assert _settle(window, lambda: "alpha" in _row_titles(dialog))
    assert "Starting Ollama…" not in _row_titles(dialog)


def test_pull_keeps_the_dialog_open_and_lists_the_model(window, monkeypatch) -> None:
    _fast_model_wait(monkeypatch)
    window.settings.ai_backend = "ollama"
    shared = PullClient()
    monkeypatch.setattr("voxa.window.OllamaClient", lambda *a, **k: shared)
    monkeypatch.setattr("voxa.preferences_mixin.OllamaClient", lambda *a, **k: shared)
    window.settings.ollama_model = ""
    window.ollama_models = []
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    dialog = dialogs[0]
    _find_entry(dialog).set_text("newmodel")
    _find_pull_button(dialog).emit("clicked")
    assert _settle(window, lambda: "newmodel" in _row_titles(dialog))
    assert window.settings.ollama_model == "newmodel"
    assert _find_entry(dialog).get_text() == ""


def test_smallest_chip_present_when_not_installed(window, monkeypatch) -> None:
    smallest = MODEL_CATALOG[0].name
    window.settings.ai_backend = "ollama"
    window._suggested_models = ["gemma3:1b"]
    window.ollama_models = []
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    assert _has_label(dialogs[0], "Smallest — runs anywhere")
    assert any(isinstance(w, Gtk.Button) and w.get_label() == smallest for w in _walk(dialogs[0]))


def test_smallest_chip_absent_when_already_installed(window, monkeypatch) -> None:
    smallest = MODEL_CATALOG[0].name
    window._suggested_models = ["gemma3:1b"]
    window.ollama_models = [smallest]
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    assert not _has_label(dialogs[0], "Smallest — runs anywhere")


def test_suggested_model_chip_absent_when_already_installed(window, monkeypatch) -> None:
    window.settings.ai_backend = "ollama"
    window._suggested_models = ["gemma3:1b"]
    window.ollama_models = ["gemma3:1b"]
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    assert not any(
        isinstance(widget, Gtk.Button) and widget.get_label() == "gemma3:1b"
        for widget in _walk(dialogs[0])
    )


def test_removing_a_model_happens_at_once_without_a_dialog(window, monkeypatch) -> None:
    # No guardrail: the trash button removes the model itself; no Cancel/Remove follow-up appears.
    _fast_model_wait(monkeypatch)
    window.settings.ai_backend = "ollama"

    class DeleteClient:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def list_models(self):
            return ["alpha"]

        def list_models_detailed(self):
            return []

        def delete_model(self, model):
            self.deleted.append(model)

    client = DeleteClient()
    monkeypatch.setattr("voxa.window.OllamaClient", lambda *a, **k: client)
    monkeypatch.setattr("voxa.preferences_mixin.OllamaClient", lambda *a, **k: client)
    dialogs = _capture_dialogs(monkeypatch)
    window._show_model_manager()
    dialog = dialogs[0]
    assert _settle(window, lambda: "alpha" in _row_titles(dialog))
    trash = next(w for w in _walk(dialog) if isinstance(w, Gtk.Button) and w.get_icon_name() == "user-trash-symbolic")
    trash.emit("clicked")
    assert _settle(window, lambda: client.deleted == ["alpha"])
    assert not any(isinstance(d, Adw.AlertDialog) for d in dialogs)


REAL_REFRESH = MainWindow._refresh_ollama_models


class StrataUpClient:
    def server_info(self):
        return {"model": "qwen3.8-flash-next-coder-iq1_m"}


class StrataDownClient:
    def server_info(self):
        return None


def test_window_shows_strata_model_when_server_answers(window, monkeypatch) -> None:
    window.settings.ai_backend = "strata"
    window._ai_client = lambda: StrataUpClient()
    REAL_REFRESH(window)
    assert _settle(window, lambda: window.ollama_models == ["qwen3.8-flash-next-coder-iq1_m"])


def test_window_says_strata_not_running_when_server_down(window, monkeypatch) -> None:
    window.settings.ai_backend = "strata"
    window._ai_client = lambda: StrataDownClient()
    REAL_REFRESH(window)
    # vf04 made the placeholder display-only: what the user SEES is the picker, and
    # the real model list stays empty so nothing can save "Strata not running".
    selector = window.shell.model_selector
    assert _settle(window, lambda: selector.get_selected() == "Strata not running")
    assert [selector._items.get_string(i) for i in range(selector._items.get_n_items())] == ["Strata not running"]
    assert window.ollama_models == []
