"""vx13: pressing OFFLINE takes effect at once.

rhY 2026-12-04: "Pressing offline also took a long time." These drive the real
MainWindow's OFFLINE button while she is SPEAKING and a reply is still streaming,
with audio teardown slow the way it is on a real machine (thread joins, GStreamer,
server stop). The press must flip the interface to OFFLINE in under 100 ms, and
the slow stops must complete (mic and speech actually off) within a second, off
the GTK main thread.
"""

from __future__ import annotations

import threading
import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.audio import AudioDevice  # noqa: E402
from voxa.ui.state import AssistantState  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def _pump(iterations: int = 60) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


def _wait_for(condition, timeout: float = 1.0) -> bool:
    ctx = GLib.MainContext.default()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        if condition():
            return True
        time.sleep(0.005)
    return False


class FakeAudio:
    """A microphone whose release is slow, like the real audio teardown."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._active = False
        self.stop_seconds = 0.0  # how long stop() blocks, e.g. 0.4 s of thread joins
        self.pulse_source = None
        self.reference_source = None
        self.reference_decision = None
        self.canceller = None
        self.hearing_needs_calibration = False
        self.hearing_profile_stale = False
        self.delay_samples = 0
        self.epoch = 0

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def recovering(self) -> bool:
        return False

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        self.calls.append("start")
        self._active = True

    def stop(self) -> None:
        self.calls.append("stop")
        if self.stop_seconds:
            time.sleep(self.stop_seconds)
        self._active = False

    def set_echo_mode(self, mode: str, source: str | None = None) -> None:
        self.calls.append(f"echo:{mode}")

    def note_echo_mode(self, mode: str) -> None:
        self._echo_mode = mode

    def reference_via(self) -> str:
        return "none"

    @property
    def timeline(self):
        return None

    @property
    def delay_frac(self):
        return 0.0

    @property
    def delay_confident(self):
        return False

    @property
    def delay_degraded(self):
        return False

    @property
    def pilot_prominence(self):
        return None

    def echo_travel_ms(self):
        return None

    def note_pilot_playback(self) -> None:
        return None

    def set_sink_identifier(self, source: str) -> None:
        self.sink_identifier = source

    def use_own_reference(self, timeline=None) -> None:
        return None

    def apply_clock_drift(self) -> None:
        return None

    def apply_hearing_profile(self, reference_source: str | None, microphone: str | None, level=None) -> bool:
        return False

    def echo_path_qualified(self) -> bool:
        return True

    def drain_joint_frames(self) -> list:
        return []

    def echo_measurements(self) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def reference_level(self) -> float:
        return 0.0

    def list_devices(self) -> list:
        return []

    def start_device_watch(self) -> None:
        return None


class FakeSpeech:
    """Speaks forever: ``done`` never fires, like a reply the user never let finish."""

    def __init__(self) -> None:
        self.stops = 0
        self.callbacks: dict[str, object] = {}

    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None) -> None:
        self.callbacks = {"started": on_started, "done": on_done, "error": on_error}

    def prepare(self, text, rate, voice, on_ready=None):
        return {"text": text}

    def speak_prepared(self, item, on_started=None, on_done=None, on_error=None, on_words=None,
                       before_play=None) -> None:
        self.callbacks = {"started": on_started, "done": on_done, "error": on_error}

    def position(self) -> float:
        return 0.0

    def stop(self) -> None:
        self.stops += 1


class SlowStreamingClient:
    """The reply is still being streamed while she starts speaking the first sentence."""

    sentences = (
        # First speakable piece needs 20+ characters at a sentence end (speakstream).
        "It is exactly noon right now, friend.",
        " The hour hand points at twelve and this one keeps",
        " playing while the user gives up and presses OFFLINE.",
    )

    def __init__(self, delay: float = 0.25) -> None:
        self.delay = delay

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None, **_kwargs) -> str:
        answer: list[str] = []
        for sentence in self.sentences:
            if cancel_event.is_set():
                return "".join(answer)
            answer.append(sentence)
            on_chunk(sentence)
            time.sleep(self.delay)
        return "".join(answer)


@pytest.fixture(scope="module")
def application():
    app = make_test_application("io.github.crhy.voxa.vx13offlinetest")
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
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = [AudioDevice(id="mic", name="Microphone")] if "id" in AudioDevice.__dataclass_fields__ else [object()]
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def _state(win) -> AssistantState:
    return win.assistant_model.state


def test_pressing_offline_switches_at_once_and_stops_everything_within_one_second(window, monkeypatch):
    """The main thread must not sit inside the button press while slow stops finish."""
    monkeypatch.setattr(window, "_ai_client", lambda: SlowStreamingClient())
    monkeypatch.setattr(window.settings, "big_brain_enabled", False)  # the small brain answers here
    window.settings.ollama_model = "test-model"
    window.assistant.activate()
    assert window.start_conversation_mode()
    window._on_conversation_woken()
    window._on_conversation_prompt("hello")

    # She starts speaking the first sentence while generate_stream is still running.
    assert _wait_for(lambda: _state(window) is AssistantState.SPEAKING, timeout=4.0)
    assert window.audio.is_active and window.conversation_active

    # A real machine: releasing the microphone takes ~0.4 s of joins and teardown.
    window.audio.stop_seconds = 0.4

    pressed = time.monotonic()
    window.shell.status_controls.offline_button.emit("clicked")
    blocked_ms = (time.monotonic() - pressed) * 1000.0
    # What step 1 measures: the time from the press to the state showing OFFLINE,
    # which is how long the GTK main thread was blocked inside the click.
    print(f"vx13: the OFFLINE press blocked the main thread for {blocked_ms:.0f} ms")

    assert blocked_ms < 100.0, f"the GTK main thread was blocked for {blocked_ms:.0f} ms inside the press"
    assert _state(window) is AssistantState.OFFLINE

    # Nothing keeps listening or speaking after OFFLINE shows: the slow stops ran
    # off the main thread, and the microphone confirmation arrives late behind them.
    # The worker stops speech just after the microphone. Observe both within the same deadline.
    assert _wait_for(
        lambda: not window.audio.is_active and window.speech.stops >= 1,
        timeout=pressed + 1.0 - time.monotonic(),
    ), "the microphone or speech is still active 1 s after OFFLINE"
    assert _wait_for(lambda: "microphone off" in window.assistant_model.detail, timeout=1.0)
    assert window.conversation is None and not window.conversation_active

    # And the abandoned reply never keeps streaming into the interface.
    shown = window.shell.exchange_panel.answer.get_text()
    _pump(20)
    assert window.shell.exchange_panel.answer.get_text() == shown


def test_the_main_loop_keeps_running_while_the_slow_stops_finish(window, monkeypatch):
    """While the teardown thread is still stopping audio, the window itself is live:
    a pressed Offline must not freeze the interface behind a join."""
    monkeypatch.setattr(window, "_ai_client", lambda: SlowStreamingClient())
    monkeypatch.setattr(window.settings, "big_brain_enabled", False)  # the small brain answers here
    window.settings.ollama_model = "test-model"
    window.assistant.activate()
    assert window.start_conversation_mode()
    window._on_conversation_woken()
    window._on_conversation_prompt("hello")
    assert _wait_for(lambda: _state(window) is AssistantState.SPEAKING, timeout=4.0)
    window.audio.stop_seconds = 0.4

    window.shell.status_controls.offline_button.emit("clicked")

    ran = threading.Event()
    GLib.timeout_add(30, ran.set)
    assert _wait_for(lambda: ran.is_set(), timeout=0.5), "the GTK main loop stopped running after the press"
    assert _wait_for(lambda: not window.audio.is_active, timeout=1.0)
