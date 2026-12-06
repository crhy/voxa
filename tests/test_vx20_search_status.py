"""vx20: the "Searching the web" caption never outlives the turn that set it."""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.agent.actionlog import ActionLog  # noqa: E402
from voxa.audio import AudioDevice  # noqa: E402
from voxa.ui.state import AssistantState  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class FakeAudio:
    @property
    def is_active(self) -> bool:
        return False

    def stop(self) -> None:
        pass


class FakeSpeech:
    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None,
              on_words=None) -> None:
        pass

    def stop(self) -> None:
        pass


@pytest.fixture(scope="module")
def application():
    app = make_test_application("io.github.crhy.voxa.vx20statustest")
    return app


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                     ("XDG_CACHE_HOME", "cache")):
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
    win = MainWindow(application)
    win.action_log = ActionLog(tmp_path / "actions.jsonl")
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = [AudioDevice(identifier="mic", name="Microphone", device=None)]
    win.assistant.model.set_state(AssistantState.READY)
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def _show_searching_caption(win) -> None:
    """Exactly what the query controller does when a web search starts."""
    win._on_web_search("whether cirrus or cumulus is better", win._query_generation,
                       win.query_cancel)
    assert win.status_label.get_text().startswith("Searching the web")
    assert win.status_spinner.get_visible()
    assert win.assistant.model.state is AssistantState.THINKING
    assert win.assistant.model.detail == "Searching the web…"


def test_next_command_clears_the_searching_caption(window):
    # The logged failure: the caption was still showing "Searching the web" long
    # after its turn was over. A new command retires the turn, so it must go.
    win = window
    _show_searching_caption(win)
    win._begin_query()
    assert not win.status_label.get_text().startswith("Searching the web")
    assert not win.status_spinner.get_visible()
    assert not (win.assistant.model.state is AssistantState.THINKING
                and win.assistant.model.detail == "Searching the web…")


def test_open_the_website_clears_the_searching_caption(window, monkeypatch):
    # actions.jsonl: the user answered the search with "open the website"; that
    # command showed no status of its own, so the old caption would sit forever.
    win = window
    monkeypatch.setattr(win._query, "open_website", lambda *args: None)
    _show_searching_caption(win)
    win._open_the_website("stored", None, "open the website")
    assert not win.status_label.get_text().startswith("Searching the web")
    assert not win.status_spinner.get_visible()


def test_other_status_text_is_untouched(window):
    win = window
    win._set_status("Nothing to do", busy=False)
    win._begin_query()
    assert win.status_label.get_text() == "Nothing to do"
