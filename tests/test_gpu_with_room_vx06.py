"""vx06: "Automatic" puts Whisper and the small brain on the card that has room.

rhY's machine, measured (2026-12-03): Strata leaves the RTX 3050 (card 1) with
~3.5 GB free while the RTX 4070 Ti SUPER (card 0) has ~0.7 GB free. Whisper and
spaced:0.8b both fit on card 1 together, but the old single-card sample looked
at the busiest card (card 0), said "no room", and pushed Whisper onto the
processor where it fell behind the microphone (barge.log hearing-drop
dropped=187, replies cut off). With gpu_choice "auto" Ollama got no card at all
and tried to fit its layers across CUDA0+CUDA1 at once. There is no trustworthy
GPU on the machine these tests run on: every probe is fed canned nvidia-smi
output and the assertions are about the device index, the request body and the
command line - no real card is touched.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import types
from unittest.mock import patch

from voxa import engine, hardware
from voxa.config import Settings
from voxa.server import AiServerManager
from voxa.transcription import WhisperService


MIB = 1024 * 1024
# card 0 ~0.7 GB free, card 1 ~3.5 GB free: card 1 is the card with room.
ROOMY = (
    "0, NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 15630, 10\n"
    "1, NVIDIA GeForce RTX 3050 OEM, 8192, 4625, 5\n"
)
# both cards held by other workloads: only a few hundred MiB left on either.
FULL = (
    "0, NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 15630, 10\n"
    "1, NVIDIA GeForce RTX 3050 OEM, 8192, 7900, 5\n"
)


def _run(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def _card(index: int, total_mib: int, used_mib: int) -> hardware.GpuDevice:
    return hardware.GpuDevice(
        index=index,
        vendor="nvidia",
        name=f"card {index}",
        total_vram_gb=total_mib / 1024.0,
        used_vram_gb=used_mib / 1024.0,
        utilization_percent=0.0,
        device_id=f"nvidia:{index}",
    )


def _manager(settings: Settings, *, flatpak: bool = False) -> AiServerManager:
    return AiServerManager(
        settings,
        popen=lambda *args, **kwargs: None,
        is_reachable=lambda _url: False,
        flatpak=lambda: flatpak,
    )


# --- task step 1: the card with the most free VRAM --------------------------------

def test_card_with_most_free_vram_picks_the_card_with_room() -> None:
    cards = [_card(0, 16376, 15630), _card(1, 8192, 4625)]
    assert hardware.card_with_most_free_vram(cards) == 1


def test_card_with_most_free_vram_reads_the_machine() -> None:
    with patch("subprocess.run", return_value=_run(ROOMY)):
        assert hardware.card_with_most_free_vram() == 1


def test_card_with_most_free_vram_is_none_when_unknown() -> None:
    # No card at all, or a card that reports no memory figures, is not a choice.
    assert hardware.card_with_most_free_vram([]) is None
    unreadable = hardware.GpuDevice(0, "nvidia", "card 0", None, None, None, "nvidia:0")
    assert hardware.card_with_most_free_vram([unreadable]) is None


# --- task step 2: Whisper tries the card with room, by index ----------------------

class _WorkingWhisper:
    def transcribe(self, _audio, **_kwargs):
        return [], None


class _RecordingWhisper:
    def __init__(self, calls: list) -> None:
        self._calls = calls

    def __call__(self, model_name: str, **kwargs) -> _WorkingWhisper:
        self._calls.append(kwargs)
        return _WorkingWhisper()


def _load_attempts(monkeypatch, stdout: str) -> tuple[list, str]:
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    calls: list = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_RecordingWhisper(calls))
    )
    service = WhisperService()
    backend: dict = {}
    ready = threading.Event()
    with patch("subprocess.run", return_value=_run(stdout)):
        service.load_async(
            "base.en",
            on_ready=lambda _name, report: (backend.update(backend=report), ready.set()),
            on_error=lambda _error: ready.set(),
        )
        assert ready.wait(5)
    return calls, backend.get("backend", "")


def test_whisper_attempts_the_card_with_room_by_index(monkeypatch) -> None:
    calls, backend = _load_attempts(monkeypatch, ROOMY)
    assert calls[0]["device"] == "cuda"
    assert calls[0]["device_index"] == 1
    assert backend == "cuda/default:1"


def test_whisper_falls_to_cpu_when_no_card_has_room(monkeypatch) -> None:
    calls, backend = _load_attempts(monkeypatch, FULL)
    assert calls[0]["device"] == "cpu"
    assert "device_index" not in calls[0]
    assert backend == "cpu/int8"


# --- task step 3: Ollama is handed the card with room, or told CPU ----------------

def test_ollama_auto_steers_onto_the_card_with_room() -> None:
    with patch("subprocess.run", return_value=_run(ROOMY)):
        _command, env = _manager(Settings(ai_backend="ollama"))._command("127.0.0.1", 11434)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "OLLAMA_NUM_GPU" not in env


def test_ollama_auto_keeps_the_cpu_path_when_no_card_fits() -> None:
    with patch("subprocess.run", return_value=_run(FULL)):
        _command, env = _manager(Settings(ai_backend="ollama"))._command("127.0.0.1", 11434)
    assert env["OLLAMA_NUM_GPU"] == "0"
    assert "CUDA_VISIBLE_DEVICES" not in env


# --- task step 3: llama.cpp with a measured size, same decision -------------------

def test_llamacpp_auto_steers_onto_the_card_with_room(monkeypatch) -> None:
    monkeypatch.setattr(engine, "bundled_server", lambda: "/app/bin/llama-server")
    monkeypatch.setattr(AiServerManager, "_small_brain_size", staticmethod(lambda model: 300 * MIB))
    with patch("subprocess.run", return_value=_run(ROOMY)):
        command, env = _manager(Settings(ai_backend="llamacpp", llamacpp_model="m.gguf"))._command(
            "127.0.0.1", 8781
        )
    assert env == {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert command[command.index("-ngl") + 1] == "99"
    assert "--device" not in command


def test_llamacpp_auto_keeps_the_cpu_path_when_no_card_fits(monkeypatch) -> None:
    monkeypatch.setattr(engine, "bundled_server", lambda: None)
    monkeypatch.setattr(AiServerManager, "_small_brain_size", staticmethod(lambda model: 300 * MIB))
    with patch("subprocess.run", return_value=_run(FULL)):
        command, env = _manager(Settings(ai_backend="llamacpp", llamacpp_model="m.gguf"))._command(
            "127.0.0.1", 8781
        )
    assert command[command.index("-ngl") + 1] == "0"
    assert env is None
    assert "--device" not in command
