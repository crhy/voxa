"""vx32: one graphics-card setting for all of Voxa's GPU work, owned by the Preferences row.

rhY 2026-12-07: "Can Strata still run on the 4070 while I use Voxa on the 3050 ...
with the local speech model AND High faces?" With a fake two-card hardware report
(card 0 full, card 1 free), every launcher - the face server, Whisper, the voice
server and the small brain - gets card 1; when the card is too small the overflow
goes to the processor and the status line says why. The Preferences row and the
voice command (gpu_choose) write the same config value: settings.gpu_device.
No real card is touched: every probe is fed canned nvidia-smi output or fake cards.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import types
from unittest.mock import patch

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

import voxa.agent.tools.system as system_module  # noqa: E402
import voxa.hardware as hardware  # noqa: E402
import voxa.preferences_mixin as mixin_module  # noqa: E402
import voxa.window as window_module  # noqa: E402
from voxa.config import ConfigStore  # noqa: E402
from voxa.transcription import WhisperService  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

BRAIN_BYTES = 684 * 1024 * 1024  # what `ollama list` reports for the default small brain


def _card(index: int, name: str, total_gb: float, used_gb: float, util: float = 0.0) -> hardware.GpuDevice:
    return hardware.GpuDevice(
        index=index,
        vendor="nvidia",
        name=name,
        total_vram_gb=total_gb,
        used_vram_gb=used_gb,
        utilization_percent=util,
        device_id=f"nvidia:{index}",
    )


# rhY's machine: card 0 is the 4070 Ti SUPER Strata fills; card 1 is the free 3050.
FULL_CARD = _card(0, "NVIDIA GeForce RTX 4070 Ti SUPER", 16.0, 15.7, 100.0)
FREE_CARD = _card(1, "NVIDIA GeForce RTX 3050 OEM", 8.0, 0.0)
# Task vx33: the 3050 with 2 GB already used - 6 GB free, the card size where
# the voice and the small brain fall back to the processor (the measured budget
# puts all four on a fuller card; see tests/test_vx33_budget.py).
ROOMY_CARD = _card(1, "NVIDIA GeForce RTX 3050 OEM", 8.0, 2.0)
BIG_CARD = _card(1, "NVIDIA GeForce RTX 4090", 24.0, 0.0)
TINY_CARD = _card(1, "NVIDIA GeForce RTX 3050 OEM", 3.0, 0.0)
# Task vx33: the measured small brain needs 0.8 GB (737 MiB peak + headroom);
# a card below that cannot hold it with room to spare.
ROOMLESS_CARD = _card(1, "NVIDIA GeForce RTX 3050 OEM", 0.7, 0.0)

# card 0 nearly full, card 1 with ~3.5 GB free: the card with room (task vx06's fixture).
ROOMY = (
    "0, NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 15630, 10\n"
    "1, NVIDIA GeForce RTX 3050 OEM, 8192, 4625, 5\n"
)


def _run(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


# --- the one card choice: resolve and plan --------------------------------------


def test_auto_takes_the_card_with_the_most_room() -> None:
    card, reason = hardware.resolve_voxa_card("auto", [FULL_CARD, FREE_CARD])
    assert card is not None and card.index == 1
    assert "most room free" in reason


def test_processor_only_names_no_card() -> None:
    card, reason = hardware.resolve_voxa_card("cpu", [FULL_CARD, FREE_CARD])
    assert card is None
    assert "processor" in reason


def test_every_launcher_gets_the_free_card_when_it_fits() -> None:
    plan = hardware.plan_gpu_work("auto", [FULL_CARD, BIG_CARD], face_mode="live", brain_bytes=BRAIN_BYTES)
    assert plan.card is not None and plan.card.index == 1
    for part in (plan.face, plan.whisper, plan.voice, plan.brain):
        assert part is not None and part.index == 1
    assert plan.notes == ()


def test_a_card_too_small_for_the_voice_moves_it_to_the_processor_and_says_so() -> None:
    plan = hardware.plan_gpu_work("auto", [FULL_CARD, ROOMY_CARD], face_mode="live", brain_bytes=BRAIN_BYTES)
    assert plan.face is not None and plan.face.index == 1
    assert plan.whisper is not None and plan.whisper.index == 1
    assert plan.voice is None and plan.brain is None
    assert plan.notes
    status = hardware.gpu_plan_status(plan, face_running=True, voice_running=True)
    assert "High face and speech recognition on RTX 3050 OEM" in status
    assert "voice and the small brain on the processor" in status


def test_a_card_too_small_for_the_face_keeps_it_off_the_card() -> None:
    plan = hardware.plan_gpu_work("auto", [FULL_CARD, TINY_CARD], face_mode="live", brain_bytes=BRAIN_BYTES)
    assert plan.face is None
    assert any("stays off the card" in note for note in plan.notes)
    status = hardware.gpu_plan_status(plan, face_running=True, voice_running=True)
    assert "stays off the card" in status
    # Task vx33: the measured voice (628 MiB) still fits on the 3 GB card; only
    # the small brain (0.8 GB) no longer does.
    assert plan.voice is not None
    assert plan.brain is None
    assert "the small brain on the processor" in status


# --- the brain keeps a chosen card only when it has room -------------------------


def test_the_brain_keeps_a_chosen_card_with_room() -> None:
    picked, reason = hardware.resolve_brain_device("nvidia:1", [FULL_CARD, FREE_CARD], reserved_gb=0.0)
    assert picked == "nvidia:1"
    assert "you chose GPU 1" in reason


def test_the_brain_stays_on_the_processor_when_the_chosen_card_cannot_hold_it() -> None:
    picked, reason = hardware.resolve_brain_device("nvidia:1", [FULL_CARD, ROOMLESS_CARD], reserved_gb=0.0)
    assert picked == "cpu"
    assert "cannot fit with room to spare" in reason


# --- Whisper tries the chosen card, by index -------------------------------------


class _WorkingWhisper:
    def transcribe(self, _audio, **_kwargs):
        return [], None


class _RecordingWhisper:
    def __init__(self, calls: list) -> None:
        self._calls = calls

    def __call__(self, model_name: str, **kwargs) -> _WorkingWhisper:
        self._calls.append(kwargs)
        return _WorkingWhisper()


def test_whisper_tries_the_chosen_card_first(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    calls: list = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_RecordingWhisper(calls))
    )
    service = WhisperService()
    ready = threading.Event()
    with patch("subprocess.run", return_value=_run(ROOMY)):
        service.load_async(
            "base.en",
            on_ready=lambda *_args: ready.set(),
            on_error=lambda _error: ready.set(),
            gpu_device="nvidia:1",
        )
        assert ready.wait(5)
    assert calls[0]["device"] == "cuda"
    assert calls[0]["device_index"] == 1


def test_whisper_on_processor_only_uses_no_card(monkeypatch) -> None:
    monkeypatch.delenv("VOXA_FORCE_CUDA", raising=False)
    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    calls: list = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_RecordingWhisper(calls))
    )
    service = WhisperService()
    ready = threading.Event()
    with patch("subprocess.run", return_value=_run(ROOMY)):
        service.load_async(
            "base.en",
            on_ready=lambda *_args: ready.set(),
            on_error=lambda _error: ready.set(),
            gpu_device="cpu",
        )
        assert ready.wait(5)
    assert calls[0]["device"] == "cpu"
    assert "device_index" not in calls[0]


# --- the Preferences page under xvfb --------------------------------------------


def _pump(iterations: int = 60) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class FakeAudio:
    def __init__(self) -> None:
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        self._active = True

    def stop(self) -> None:
        self._active = False

    def set_echo_mode(self, mode, source=None) -> None:
        return None


class FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None) -> None:
        self.spoken.append(text)

    def position(self) -> float:
        return 0.0

    def stop(self) -> None:
        pass


@pytest.fixture(scope="module")
def application():
    return make_test_application("io.github.crhy.voxa.vx32gpushoice")


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "state" / "actions.jsonl"))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
        "_warm_up_model",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    # Task vx33: the 3050 with 6 GB free, so the voice and the brain fall back
    # and the status line says why (the measured budget test lives in
    # tests/test_vx33_budget.py). The graphics row reads detect_gpu_devices
    # through the preferences mixin, so both references get the fake cards -
    # patching only the window module left the row on the real machine's cards.
    monkeypatch.setattr(window_module, "detect_gpu_devices", lambda: [FULL_CARD, ROOMY_CARD])
    monkeypatch.setattr(mixin_module, "detect_gpu_devices", lambda: [FULL_CARD, ROOMY_CARD])
    win = MainWindow(application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = []
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def _open_preferences(window, monkeypatch) -> Adw.PreferencesDialog:
    captured: list[Adw.PreferencesDialog] = []
    original_present = Adw.PreferencesDialog.present

    def spy_present(self, parent=None):
        captured.append(self)
        return original_present(self, parent)

    monkeypatch.setattr(Adw.PreferencesDialog, "present", spy_present)
    window.show_preferences()
    _pump()
    assert captured, "the Preferences dialog did not open"
    return captured[0]


def test_the_row_lists_both_cards_plus_the_two_fixed_choices(window, monkeypatch) -> None:
    _open_preferences(window, monkeypatch)
    model = window._gpu_row.get_model()
    labels = [model.get_string(i) for i in range(model.get_n_items())]
    assert labels[:2] == ["Automatic", "Processor only"]
    assert any("RTX 4070 Ti SUPER" in label and "free" in label for label in labels[2:])
    assert any("RTX 3050 OEM" in label and "6.0 of 8 GB free" in label for label in labels[2:])


def test_the_row_writes_the_key_the_voice_command_writes(window, monkeypatch) -> None:
    monkeypatch.setattr(system_module, "_brain_devices", lambda: [FULL_CARD, FREE_CARD])
    dialog = _open_preferences(window, monkeypatch)
    row = window._gpu_row
    _entries, positions, _vendors = window._gpu_choice_entries()
    row.set_selected(positions[1])
    _pump()
    assert window.settings.gpu_device == "nvidia:1"
    dialog.close()
    _pump()
    assert ConfigStore().load().gpu_device == "nvidia:1"
    result = system_module.gpu_choose({"move": "cpu"})
    assert result.ok
    assert ConfigStore().load().gpu_device == "cpu"


def test_the_status_line_says_what_runs_where(window, monkeypatch) -> None:
    window.settings.face_mode = "live"
    window.settings.tts_voice = "local:maggie"
    _open_preferences(window, monkeypatch)
    text = window._gpu_status_label.get_text()
    assert "High face and speech recognition on RTX 3050 OEM" in text
    assert "voice and the small brain on the processor" in text


def test_the_voice_env_pins_the_card_or_asks_for_the_processor(window, monkeypatch) -> None:
    window.settings.face_mode = "live"
    assert window._voice_gpu_env() == {"VOXA_VOICE_DEVICE": "cpu"}
    monkeypatch.setattr(window_module, "detect_gpu_devices", lambda: [FULL_CARD, BIG_CARD])
    assert window._voice_gpu_env() == {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}