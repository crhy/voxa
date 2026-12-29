from __future__ import annotations

from types import SimpleNamespace

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

Adw.init()

from voxa.model_status_mixin import ModelStatusMixin  # noqa: E402
from voxa.server import SERVER_FAILED, SERVER_IDLE, SERVER_READY, SERVER_STARTING, SERVER_UNAVAILABLE  # noqa: E402
from voxa.ui.model_selector import AI_STATUS, ModelSelector, ai_status_for, ai_status_for_backend  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def test_status_from_model_list():
    assert ai_status_for(["qwen2.5:0.5b"]) == "online"
    assert ai_status_for([]) == "offline"
    assert ai_status_for(["Strata is not running"]) == "offline"
    assert ai_status_for(["No models available - Ollama"]) == "offline"


def test_ollama_dot_follows_the_server_not_the_disk_list():
    # Installed models are now listed from disk, so a non-empty Ollama list no
    # longer proves the server is answering: its health decides, as for llama.cpp.
    disk = ["qwen2.5:0.5b", "llama3:latest"]
    assert ai_status_for_backend("ollama", disk, SERVER_READY) == "online"
    assert ai_status_for_backend("ollama", disk, SERVER_STARTING) == "starting"
    for down in (SERVER_FAILED, SERVER_UNAVAILABLE, SERVER_IDLE, ""):
        assert ai_status_for_backend("ollama", disk, down) == "offline"


def test_llamacpp_dot_still_follows_the_engine_health():
    gguf = "/home/rhy/.local/share/voxa/models/voxa-small.gguf"
    assert ai_status_for_backend("llamacpp", [gguf], SERVER_READY) == "online"
    assert ai_status_for_backend("llamacpp", [gguf], SERVER_STARTING) == "starting"
    assert ai_status_for_backend("llamacpp", [gguf], SERVER_FAILED) == "offline"


def test_a_backend_voxa_does_not_manage_keeps_the_list_rule():
    assert ai_status_for_backend("strata", ["qwen3.8"], SERVER_READY) == "online"
    assert ai_status_for_backend("strata", ["Strata is not running"], SERVER_READY) == "offline"


def test_indicator_shows_and_hides():
    selector = ModelSelector()
    assert selector.get_status() == ""
    for state in ("starting", "online", "offline"):
        selector.set_status(state)
        assert selector.get_status() == state
        assert selector._status.get_visible() and selector._status.get_label() == AI_STATUS[state]
        assert selector._status.has_css_class(f"voxa-ai-{state}")
    selector.set_status("online")
    assert not selector._status.has_css_class("voxa-ai-offline")
    selector.set_status("nonsense")
    assert not selector._status.get_visible()


class _Selector:
    """The shell's picker as the window tests see it: records the dot state."""

    def __init__(self) -> None:
        self.status = ""
        self.detail = ""

    def set_status(self, state: str, detail: str = "") -> None:
        self.status = state
        self.detail = detail


_LABELS = {"ollama": "Ollama", "llamacpp": "llama.cpp", "strata": "Strata"}


class _FakeWindow(ModelStatusMixin):
    """A window stand-in for the status-button tests: the real mixin methods,
    with the server, the picker and the async ports recorded as attributes."""


def _toggle_window(monkeypatch, *, backend: str, owned: bool, status: str, disk: list[str], unused: bool = False):
    selector = _Selector()
    stopped: list[str] = []
    started: list[str] = []
    refreshed: list[int] = []
    statuses: list[str] = []
    monkeypatch.setattr("voxa.model_status_mixin.disk_models", lambda: disk)
    win = _FakeWindow()
    win.settings = SimpleNamespace(
        ai_backend=backend, ollama_model="qwen2.5:0.5b", llamacpp_model="", gpu_choice="auto"
    )
    win._models_generation = 0
    win._backend_unused = unused
    win._models_unreachable = False
    win._welcome_followup = False
    win.ollama_models = []
    win.ai_server = SimpleNamespace(health=lambda: SimpleNamespace(status=status, owned=owned))
    win.shell = SimpleNamespace(model_selector=selector)
    win._detected_gpus = ()
    win._stop_ai_server_async = lambda: stopped.append("stop")
    win._start_ai_server_async = lambda: started.append("start")
    win._refresh_ollama_models = lambda: refreshed.append(1)
    win._set_status = lambda text, busy=False: statuses.append(text)
    win._apply_model_combo = lambda models, *, reachable=True: None
    win._refresh_conversation_system_prompt = lambda: None
    win._warm_up_brain_after_hearing = lambda: None
    win._ai_client = lambda: SimpleNamespace(small_brain_on_gpu=lambda model: True)
    win.config_store = SimpleNamespace(save=lambda s: None)
    win._backend_label = lambda: _LABELS[backend]
    win._apply_ollama_models = MainWindow._apply_ollama_models.__get__(win)
    win._show_no_models = MainWindow._show_no_models.__get__(win)
    win._show_backend_offline = MainWindow._show_backend_offline.__get__(win)
    return win, selector, stopped, started, refreshed, statuses


def test_click_stops_voxas_own_ollama_and_keeps_the_installed_models(monkeypatch):
    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="ollama", owned=True, status=SERVER_READY, disk=["qwen2.5:0.5b", "llama3:latest"]
    )
    MainWindow._on_status_button_clicked(win)
    assert stopped == ["stop"]
    assert started == []
    assert win._backend_unused is False
    assert win.ollama_models == ["qwen2.5:0.5b", "llama3:latest"]
    assert selector.status == "offline"
    assert "offline" in statuses[-1]


def test_click_starts_voxas_own_ollama_when_it_is_off(monkeypatch):
    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="ollama", owned=True, status=SERVER_IDLE, disk=["qwen2.5:0.5b"]
    )
    MainWindow._on_status_button_clicked(win)
    assert started == ["start"]
    assert stopped == []
    assert refreshed == [1]


def test_click_on_a_system_ollama_marks_it_unused_and_stops_never(monkeypatch):
    # A server Voxa does not own is never stopped: the click only makes Voxa
    # stop using it, and the installed models stay listed.
    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="ollama", owned=False, status=SERVER_READY, disk=["qwen2.5:0.5b", "llama3:latest"]
    )
    MainWindow._on_status_button_clicked(win)
    assert stopped == []
    assert started == []
    assert win._backend_unused is True
    assert win.ollama_models == ["qwen2.5:0.5b", "llama3:latest"]
    assert selector.status == "offline"
    assert "not using" in statuses[-1]


def test_click_again_uses_the_backend_again(monkeypatch):
    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="ollama", owned=False, status=SERVER_READY, disk=["qwen2.5:0.5b"], unused=True
    )
    MainWindow._on_status_button_clicked(win)
    assert win._backend_unused is False
    assert refreshed == [1]
    assert started == ["start"]


def test_strata_is_never_stopped_only_marked_unused(monkeypatch):
    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="strata", owned=False, status=SERVER_IDLE, disk=[]
    )
    MainWindow._on_status_button_clicked(win)
    assert stopped == []
    assert win._backend_unused is True
    assert selector.status == "offline"


def test_installed_models_stay_in_the_picker_when_ollama_is_stopped(monkeypatch):
    # crhy/voxa#27: with the server down the worker must keep the disk list in
    # the picker instead of clearing it to "No models available".
    import voxa.window as window_module

    win, selector, stopped, started, refreshed, statuses = _toggle_window(monkeypatch,
        backend="ollama", owned=False, status=SERVER_IDLE, disk=["qwen2.5:0.5b", "llama3:latest"]
    )

    class _SyncThread:
        def __init__(self, target=None, name=None, daemon=None):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(window_module.threading, "Thread", _SyncThread)
    monkeypatch.setattr(window_module, "wait_for_models", lambda *args, **kwargs: None)
    monkeypatch.setattr(window_module, "disk_models", lambda: ["qwen2.5:0.5b", "llama3:latest"])
    monkeypatch.setattr(window_module, "idle", lambda callback, *args: callback(*args))

    MainWindow._refresh_ollama_models(win)

    assert win.ollama_models == ["qwen2.5:0.5b", "llama3:latest"]
    assert selector.status == "offline"
