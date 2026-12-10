"""Task vxr2 (crhy/voxa#9): Voxa owns her engines and keeps them on the chosen card.

An Ollama started by something else lands on CUDA0 - the first card - whatever
was chosen in Preferences, and a full card then answers "out of memory" instead
of a plain sentence naming the card. These tests drive the real AiServerManager
with a fake for every probe that reads the machine: no GPU, no real server, and
no process is ever killed.
"""

from __future__ import annotations

import os
import subprocess
from unittest.mock import patch

from voxa import hardware
from voxa.config import Settings
from voxa.hardware import GpuDevice
from voxa.server import SERVER_READY, SERVER_STARTING, SERVER_UNAVAILABLE, AiServerManager

# The machine rhY means: a big card another workload holds, and a small free one.
CARDS = [
    GpuDevice(
        index=0,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 4070",
        total_vram_gb=16.0,
        used_vram_gb=15.8,
        utilization_percent=97.0,
        device_id="nvidia:0",
    ),
    GpuDevice(
        index=1,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 3050 OEM",
        total_vram_gb=8.0,
        used_vram_gb=0.0,
        utilization_percent=0.0,
        device_id="nvidia:1",
    ),
]


class FakeProcess:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.running = True
        self.terminate_called = False

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.running = False
        self.terminate_called = True

    def kill(self) -> None:
        self.running = False

    def wait(self, timeout: float | None = None) -> int:
        return 0


class FakePopen:
    def __init__(self, process: FakeProcess | None = None) -> None:
        self.process = process or FakeProcess()
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __call__(self, command: list[str], *, env: dict[str, str] | None = None, stdout: object = None, stderr: object = None) -> FakeProcess:
        self.calls.append((command, env))
        return self.process


def _manager(settings: Settings, *, reachable: bool = False, port_pid=None, uid=None, env=None,
             command=None, gpu_index=None, stoppable: bool = True):
    """The real manager with every machine probe replaced: nothing is read, killed or started for real."""
    fake = FakePopen()
    state = {"reachable": reachable, "killed": []}

    def _stop(pid: int) -> bool:
        if not stoppable:
            return False
        state["killed"].append(pid)
        state["reachable"] = False  # the port is free again for the engine she starts
        return True

    manager = AiServerManager(
        settings,
        popen=fake,
        is_reachable=lambda _url: state["reachable"],
        flatpak=lambda: False,
        ollama_lookup=lambda: "ollama",
        port_pid=port_pid or (lambda _port: None),
        process_uid=uid or (lambda _pid: os.geteuid()),
        process_env=env or (lambda _pid: {}),
        process_command=command or (lambda _pid: []),
        gpu_index_of_pid=gpu_index or (lambda _pid: None),
        stop_foreign=_stop,
    )
    return manager, fake, state


def _two_cards(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: CARDS)


def test_an_engine_on_another_card_is_stopped_and_started_on_the_chosen_one(monkeypatch) -> None:
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},  # started by nothing of Voxa's
    )

    assert manager.start() is True
    assert state["killed"] == [99]
    _command, env = fake.calls[0]
    assert env is not None
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert manager.health().status == SERVER_STARTING


def test_an_engine_already_on_the_chosen_card_is_left_alone(monkeypatch) -> None:
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "1"},
    )

    assert manager.start() is False
    assert state["killed"] == []
    assert fake.calls == []
    assert manager.health().status == SERVER_READY


def test_an_engine_started_with_no_card_is_placed_by_the_machine_and_moved(monkeypatch) -> None:
    """rhY's case: an autostarted Ollama with no CUDA_VISIBLE_DEVICES took CUDA0."""
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {},
        gpu_index=lambda _pid: 0,  # nvidia-smi says it holds the 4070
    )

    assert manager.start() is True
    assert state["killed"] == [99]


def test_a_listener_of_another_user_is_never_touched(monkeypatch) -> None:
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        uid=lambda pid: 2000 if pid == 99 else os.geteuid(),
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
    )

    assert manager.start() is False
    assert state["killed"] == []
    assert fake.calls == []
    assert manager.health().status == SERVER_READY


def test_the_strata_backend_never_moves_anything(monkeypatch) -> None:
    """Strata's own engine is the user's server: adopted, never stopped or moved."""
    _two_cards(monkeypatch)
    settings = Settings(
        ai_backend="strata",
        strata_url="http://127.0.0.1:8080",
        llamacpp_url="http://127.0.0.1:8080",  # the port the probe would land on
        gpu_device="nvidia:1",
    )
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
    )

    assert manager.start() is False
    assert state["killed"] == []
    assert fake.calls == []
    assert manager.health().status == SERVER_READY


def test_an_engine_that_cannot_be_stopped_is_reported_plainly(monkeypatch) -> None:
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
        stoppable=False,
    )

    assert manager.start() is False
    assert fake.calls == []
    assert manager.health().status == SERVER_UNAVAILABLE
    assert "could not move" in manager.health().last_error


def test_llamacpp_is_moved_to_the_chosen_card_too(monkeypatch, tmp_path) -> None:
    _two_cards(monkeypatch)
    model = tmp_path / "brain.gguf"
    model.write_bytes(b"0" * (1024 * 1024))
    settings = Settings(
        ai_backend="llamacpp",
        llamacpp_model=str(model),
        gpu_device="nvidia:1",
        gpu_choice="gpu:1",
    )
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        command=lambda _pid: [
            "llama-server", "--model", str(model), "--host", "127.0.0.1", "--port", "8781",
            "--device", "cuda", "--main-gpu", "0",
        ],
    )

    assert manager.start() is True
    assert state["killed"] == [99]
    command, _env = fake.calls[0]
    assert command[command.index("--main-gpu") + 1] == "1"


def test_an_out_of_memory_answer_names_the_full_card_and_moves(monkeypatch) -> None:
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
    )

    note = manager.recover_from_memory_error(timeout=0.1)

    assert "RTX 4070" in note
    assert "RTX 3050 OEM" in note
    assert state["killed"] == [99]
    _command, env = fake.calls[0]
    assert env is not None
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_an_out_of_memory_on_the_chosen_card_moves_nothing(monkeypatch) -> None:
    """A card that is full because of another workload cannot be moved off itself."""
    _two_cards(monkeypatch)
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", gpu_device="nvidia:1")
    manager, fake, state = _manager(
        settings,
        reachable=True,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "1"},
    )

    assert manager.recover_from_memory_error(timeout=0.1) == ""
    assert state["killed"] == []
    assert fake.calls == []


def test_quitting_unloads_the_engine_she_started_after_a_backend_switch(monkeypatch) -> None:
    """A backend switched under a running engine must not leave two brains loaded."""
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434", ollama_model="qwen2.5:0.5b")
    manager, fake, _state = _manager(settings)
    unloads: list[str] = []
    monkeypatch.setattr(manager, "_unload_ollama_model", lambda backend="": unloads.append(backend))

    assert manager.start() is True
    settings.ai_backend = "llamacpp"  # switched while her Ollama is still running

    assert manager.stop() is True
    assert fake.process.terminate_called is True
    assert unloads == ["ollama"]


def test_compute_app_gpu_index_joins_the_compute_apps_and_the_card_listings() -> None:
    apps = subprocess.CompletedProcess(args=[], returncode=0, stdout="4242, 00000000:08:00.0\n", stderr="")
    cards = subprocess.CompletedProcess(args=[], returncode=0, stdout="0, 00000000:01:00.0\n1, 00000000:08:00.0\n", stderr="")
    with patch("subprocess.run", side_effect=[apps, cards]) as run:
        assert hardware.compute_app_gpu_index(4242) == 1
    assert "--query-compute-apps=pid,gpu_bus_id" in run.call_args_list[0].args[0]
    assert "--query-gpu=index,gpu_bus_id" in run.call_args_list[1].args[0]


def test_compute_app_gpu_index_reads_a_bus_written_without_its_domain() -> None:
    apps = subprocess.CompletedProcess(args=[], returncode=0, stdout="4242, 01:00.0\n", stderr="")
    cards = subprocess.CompletedProcess(args=[], returncode=0, stdout="0, 00000000:01:00.0\n1, 00000000:08:00.0\n", stderr="")
    with patch("subprocess.run", side_effect=[apps, cards]):
        assert hardware.compute_app_gpu_index(4242) == 0


def test_compute_app_gpu_index_ignores_another_process_and_a_missing_tool() -> None:
    apps = subprocess.CompletedProcess(args=[], returncode=0, stdout="7, 00000000:08:00.0\n", stderr="")
    cards = subprocess.CompletedProcess(args=[], returncode=0, stdout="0, 00000000:01:00.0\n1, 00000000:08:00.0\n", stderr="")
    with patch("subprocess.run", side_effect=[apps, cards]):
        assert hardware.compute_app_gpu_index(4242) is None
    with patch("subprocess.run", side_effect=OSError):
        assert hardware.compute_app_gpu_index(4242) is None