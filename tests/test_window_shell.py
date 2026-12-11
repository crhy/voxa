"""The production MainWindow must be the new assistant shell, with the old UI reachable but not primary.

Regression tests for issue #7 section 1: a second full main-window implementation must not
quietly come back. They build the real MainWindow on a virtual display with throwaway config
and stub the slow or networked start-up work (Whisper, hardware probe, model list).
"""

from __future__ import annotations

import sys

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa import preferences_mixin  # noqa: E402
from voxa import window as window_module  # noqa: E402
from voxa.hardware import GpuDevice  # noqa: E402
from voxa.ollama import OllamaError  # noqa: E402
from voxa.server import SERVER_IDLE, SERVER_READY, BackendHealth  # noqa: E402
from voxa.ui.character_picker import PortraitPicker  # noqa: E402
from voxa.ui.shell import AssistantShell  # noqa: E402
from voxa.ui.state import AssistantState  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

_REAL_REFRESH = MainWindow._refresh_ollama_models  # the fixture stubs the class attribute


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


@pytest.fixture(scope="module")
def application():
    """One registered Adw.Application for the module (an application id can register once per process)."""
    app = make_test_application("io.github.crhy.voxa.windowtest")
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
    win = MainWindow(application)
    win.present()
    _pump()
    yield win
    win._closing = True
    win.destroy()
    _pump(20)


def _is_descendant(widget: Gtk.Widget, ancestor: Gtk.Widget) -> bool:
    node = widget
    while node is not None:
        if node is ancestor:
            return True
        node = node.get_parent()
    return False


def test_production_window_is_the_assistant_shell(window) -> None:
    assert isinstance(window.shell, AssistantShell)
    assert _is_descendant(window.shell, window)
    assert window.shell.get_mapped()
    assert window.assistant_model.state is AssistantState.OFFLINE


def test_assistant_is_centered_in_the_real_window(window) -> None:
    ok, rect = window.shell.assistant_view.compute_bounds(window)
    assert ok
    assert abs((rect.get_x() + rect.get_width() / 2) - window.get_width() / 2) <= 2


def test_no_transcript_editor_or_chat_box_in_the_main_view(window) -> None:
    for old in (window.transcript_view, window.response_view, window.record_button, window.ask_button):
        assert not _is_descendant(old, window.shell)
        assert not old.get_mapped()
    assert not _is_descendant(window.transcript_view, window)


def test_legacy_dictation_view_is_reachable_from_the_menu_and_shortcuts(window) -> None:
    assert window.lookup_action("transcript") is not None
    for shortcut_action in ("record", "conversation", "ask", "copy", "clear", "preferences"):
        assert window.lookup_action(shortcut_action) is not None

    window.show_transcript_window()
    _pump()
    secondary = window._legacy_window
    assert secondary is not None and secondary.get_visible()
    assert _is_descendant(window.transcript_view, secondary)
    secondary.close()  # hide-on-close: it can be shown again
    _pump()
    assert not secondary.get_visible()
    window.show_transcript_window()
    _pump()
    assert secondary.get_visible()
    secondary.destroy()


def test_late_hardware_callback_after_close_is_harmless(window) -> None:
    # MainWindow used to call the nonexistent Gtk.Window.is_destroyed() here and raise.
    window._closing = True
    window._apply_hardware_summary(8.0, "GPU VRAM", [])
    assert "is_destroyed" not in open(MainWindow.__module__.replace(".", "/") + ".py", encoding="utf-8").read()


def test_shell_controls_drive_the_assistant_model(window) -> None:
    window.shell.on_offline()
    assert window.assistant_model.state is AssistantState.OFFLINE


def test_shell_active_and_offline_manage_the_local_ai_server(window, monkeypatch) -> None:
    actions: list[str] = []
    monkeypatch.setattr(window, "_start_ai_server_async", lambda: actions.append("start"))
    monkeypatch.setattr(window, "_stop_ai_server_async", lambda: actions.append("stop"))

    window._on_shell_active()
    window._on_shell_offline()

    # vx13: OFFLINE shows at once and the slow stops run off the GTK thread, within 1 s.
    import time

    deadline = time.monotonic() + 1.0
    while actions != ["start", "stop"] and time.monotonic() < deadline:
        _pump(10)
        time.sleep(0.01)
    assert actions == ["start", "stop"]


def test_switching_backend_restarts_the_managed_server(window, monkeypatch) -> None:
    actions: list[str] = []
    monkeypatch.setattr(window, "_restart_ai_server_async", lambda: actions.append("restart"))

    replacement = "llamacpp" if window.settings.ai_backend != "llamacpp" else "ollama"
    window._on_shell_backend_selected(replacement)

    assert actions == ["restart"]


def test_stale_server_health_callback_cannot_surface_an_error(window, monkeypatch) -> None:
    toasts: list[str] = []
    monkeypatch.setattr(window, "_toast", toasts.append)
    window._server_generation = 4

    assert window._report_ai_server_health(3) is False

    assert toasts == []


def test_server_stop_worker_is_not_daemonized(window, monkeypatch) -> None:
    workers: list[object] = []

    class FakeThread:
        def __init__(self, **kwargs):
            self.daemon = kwargs["daemon"]
            workers.append(self)

        def start(self) -> None:
            pass

    monkeypatch.setattr(window_module.threading, "Thread", FakeThread)

    window._queue_ai_server_action("stop")

    assert len(workers) == 1
    assert workers[0].daemon is False


def test_paperclip_is_honest_until_attachments_exist(window) -> None:
    button = window.shell.attachment_button
    assert not button.get_sensitive()
    assert "later" in button.get_tooltip_text()


def test_user_is_told_once_when_the_speech_model_is_ready(window, monkeypatch) -> None:
    toasts: list[str] = []
    monkeypatch.setattr(window, "_toast", toasts.append)
    window._on_whisper_ready("base", "CPU")
    window._on_whisper_ready("small", "CPU")  # switching models later must not repeat the hint
    assert [t for t in toasts if "Active" in t] == ["Voxa is ready. Press Active to start listening."]


def test_an_offline_ai_server_is_explained_in_the_model_picker(window, monkeypatch) -> None:
    class Offline:
        def list_models(self):
            raise OllamaError("Could not connect")

    monkeypatch.setattr(window, "_ai_client", lambda: Offline())
    monkeypatch.setattr(sys.modules[type(window).__module__], "MODEL_WAIT_ATTEMPTS", 1)
    window.settings.ollama_model = "keep-me"
    _REAL_REFRESH(window)

    selector = window.shell.model_selector
    deadline_ok = False
    for _ in range(200):
        _pump(5)
        if selector._items.get_n_items() == 1 and selector._items.get_item(0).get_string() == "No models available":
            deadline_ok = True
            break
    assert deadline_ok
    assert window.settings.ollama_model == "keep-me"  # an outage must not erase the saved choice


def test_speak_wires_word_boundaries_and_clock_to_the_shell(window, monkeypatch) -> None:
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(window.shell, "set_word_timeline", lambda words: calls.append(("words", words)))
    monkeypatch.setattr(window.shell, "set_speech_clock", lambda clock: calls.append(("clock", clock)))
    monkeypatch.setattr(window_module, "idle", lambda callback, *args: callback(*args))

    def _fake_speak(text, rate, voice, *, on_started, on_done, on_error, on_words):
        on_words([("hello", 0.0, 0.5)])

    monkeypatch.setattr(window.speech, "speak", _fake_speak)

    window._conversation_speak("hello")
    assert calls[0][0] == "clock"
    assert calls[1] == ("words", [("hello", 0.0, 0.5)])


def test_whole_reply_sends_audio_to_high_face_before_playback(window, monkeypatch) -> None:
    """Thinking-model replies must not bypass High's neural renderer."""
    sent: list[object] = []
    live_client = object()
    window._live_client = live_client
    window.settings.face_mode = "live"
    monkeypatch.setattr(window, "_live_before_play", lambda path: sent.append(path))

    def _fake_speak(text, rate, voice, *, before_play=None, **callbacks):
        assert before_play is not None
        before_play("/tmp/high-reply.mp3")

    monkeypatch.setattr(window.speech, "speak", _fake_speak)

    window._conversation_speak("hello from High")

    assert sent == ["/tmp/high-reply.mp3"]


def test_qwen_reply_can_start_speaking_while_it_is_still_streaming(window, monkeypatch) -> None:
    """Reasoning-capable model names must not disable streaming when Ollama has thinking off."""
    pumped: list[bool] = []
    window.conversation_active = True
    window.settings.ollama_model = "hf.co/unsloth/Qwen3.5-0.8B-GGUF:BF16"
    window._early = None
    monkeypatch.setattr(window, "_early_speech_pump", lambda: pumped.append(True))

    window._early_speech_feed("Here is the first complete sentence. ", 42)

    assert window._early["disabled"] is False
    assert window._early["queue"] == ["Here is the first complete sentence."]
    assert pumped == [True]


def test_portrait_picker_is_in_the_header_not_the_bottom_controls(window) -> None:
    picker = window.shell.character_picker
    assert isinstance(picker, PortraitPicker)
    assert _is_descendant(picker, window)
    assert not _is_descendant(picker, window.shell._bottom_controls)


class PickedCard3050:
    """The Preferences "Graphics card" row with the second card selected."""

    def get_selected(self) -> int:
        return 3


def _two_cards() -> list[GpuDevice]:
    return [
        GpuDevice(
            index=0, vendor="nvidia", name="NVIDIA GeForce RTX 4070", total_vram_gb=16.0,
            used_vram_gb=15.8, utilization_percent=97.0, device_id="nvidia:0",
        ),
        GpuDevice(
            index=1, vendor="nvidia", name="NVIDIA GeForce RTX 3050 OEM", total_vram_gb=8.0,
            used_vram_gb=0.0, utilization_percent=0.0, device_id="nvidia:1",
        ),
    ]


def test_changing_the_graphics_card_restarts_the_brain_voxa_owns(window, monkeypatch) -> None:
    """Task vxr2 (crhy/voxa#9): the choice only reaches an engine Voxa starts herself."""
    actions: list[str] = []
    monkeypatch.setattr(preferences_mixin, "detect_gpu_devices", lambda *args, **kwargs: _two_cards())
    monkeypatch.setattr(window, "_restart_ai_server_async", lambda: actions.append("restart"))
    monkeypatch.setattr(window, "_toast", actions.append)
    monkeypatch.setattr(window, "_set_status", lambda text, busy=False: None)
    monkeypatch.setattr(window.ai_server, "health", lambda: BackendHealth(status=SERVER_READY, owned=True))
    window.settings.ai_backend = "ollama"
    window.settings.gpu_device = "auto"

    window._remember_gpu_choice(PickedCard3050())

    assert window.settings.gpu_device == "nvidia:1"
    assert actions == ["Moving my brain to the RTX 3050 OEM…", "restart"]


def test_a_card_change_with_no_engine_of_hers_running_says_nothing(window, monkeypatch) -> None:
    """Nothing of hers is loaded: the next start picks the card up, so there is nothing to say."""
    actions: list[str] = []
    monkeypatch.setattr(preferences_mixin, "detect_gpu_devices", lambda *args, **kwargs: _two_cards())
    monkeypatch.setattr(window, "_restart_ai_server_async", lambda: actions.append("restart"))
    monkeypatch.setattr(window, "_toast", actions.append)
    monkeypatch.setattr(window.ai_server, "health", lambda: BackendHealth(status=SERVER_IDLE, owned=False))
    window.settings.ai_backend = "ollama"
    window.settings.gpu_device = "auto"

    window._remember_gpu_choice(PickedCard3050())

    assert window.settings.gpu_device == "nvidia:1"
    assert actions == []


def test_switching_to_the_strata_backend_stops_the_engine_voxa_owns(window, monkeypatch) -> None:
    """Task vxr2 step 5: the user's own server must not have Voxa's engine beside it."""
    actions: list[str] = []
    monkeypatch.setattr(window, "_stop_ai_server_async", lambda: actions.append("stop"))
    monkeypatch.setattr(window, "_restart_ai_server_async", lambda: actions.append("restart"))
    replacement = "strata" if window.settings.ai_backend != "strata" else "ollama"

    window._on_shell_backend_selected(replacement)

    assert actions == ["stop"]
