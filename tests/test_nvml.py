"""NVIDIA readings come from the installed driver, and nvidia-smi is asked only when it cannot answer (#225)."""

from __future__ import annotations

import subprocess

import pytest

from voxa import hardware, nvml
from voxa.agent.tools import system

GIB = 1024**3


class FakeDriver:
    """libnvidia-ml.so.1 with two cards. ``error`` maps a call's name to the code it returns."""

    def __init__(self, *, processes: str = "_v3", count: int = 2, pids: dict[int, list[int]] | None = None) -> None:
        self.error: dict[str, int] = {}
        self.count, self.pids = count, pids or {}
        self.opened = self.closed = 0
        setattr(self, "nvmlDeviceGetComputeRunningProcesses" + processes, self._processes)

    def nvmlInit_v2(self) -> int:
        self.opened += 1
        return self.error.get("init", 0)

    def nvmlShutdown(self) -> int:
        self.closed += 1
        return 0

    def nvmlDeviceGetCount_v2(self, out) -> int:
        out._obj.value = self.count
        return self.error.get("count", 0)

    def nvmlDeviceGetHandleByIndex_v2(self, index, out) -> int:
        out._obj.value = 100 + index
        return self.error.get("handle", 0)

    def nvmlDeviceGetName(self, handle, out, _size) -> int:
        out.value = [b"NVIDIA GeForce RTX 4070", b"NVIDIA GeForce RTX 3050"][handle.value - 100]
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, out) -> int:
        code = self.error.get("memory", 0)
        if code == 0:
            out._obj.total, out._obj.used = [(16 * GIB, 15 * GIB), (8 * GIB, 1 * GIB)][handle.value - 100]
        return code

    def nvmlDeviceGetUtilizationRates(self, handle, out) -> int:
        out._obj.gpu = [97, 5][handle.value - 100]
        return self.error.get("utilization", 0)

    def nvmlDeviceGetTemperature(self, _handle, sensor, out) -> int:
        assert sensor == 0
        out._obj.value = 61
        return 0

    def _processes(self, handle, count, found) -> int:
        pids = self.pids.get(handle.value - 100, [])
        room, count._obj.value = count._obj.value, len(pids)
        if len(pids) > room:
            return 7
        for slot, pid in enumerate(pids):
            found[slot].pid = pid
        return 0


@pytest.fixture
def driver(monkeypatch):
    """Install a fake driver; starting any program is an error while it answers."""

    def install(**options) -> FakeDriver:
        fake = FakeDriver(**options)
        monkeypatch.setattr(nvml, "_load", lambda: fake)
        monkeypatch.setattr(subprocess, "run", lambda command, **_: pytest.fail(f"started {command}"))
        return fake

    yield install
    nvml._close()


def test_every_reading_comes_from_the_driver_without_starting_a_program(driver) -> None:
    fake = driver(pids={1: [4242]})
    cards = hardware.detect_gpu_devices()
    assert [(c.device_id, c.name, c.total_vram_gb, c.used_vram_gb, c.utilization_percent) for c in cards] == [
        ("nvidia:0", "NVIDIA GeForce RTX 4070", 16.0, 15.0, 97.0),
        ("nvidia:1", "NVIDIA GeForce RTX 3050", 8.0, 1.0, 5.0),
    ]
    assert hardware.detect_gpus()[1] == hardware.Gpu(1, "GPU 1: NVIDIA GeForce RTX 3050", 8.0)
    assert hardware.sample_gpu_usage() == hardware.GpuUsage(97.0, 15.0, 16.0)
    assert hardware.detect_gpu_vram_gb() == 16.0
    assert hardware._nvidia_vram_gb() == 16.0
    assert hardware.compute_app_gpu_index(4242) == 1
    assert hardware.compute_app_gpu_index(7) is None
    assert system._gpu_figures() == (61, 97, 15 * 1024, 16 * 1024)
    assert (fake.opened, fake.closed) == (1, 0)  # opened once and kept open


@pytest.mark.parametrize("version", ["_v3", "_v2", ""])
def test_old_drivers_name_their_processes_too(driver, version) -> None:
    driver(processes=version, pids={0: [11, 12], 1: [13]})
    assert nvml.compute_processes() == {11: 0, 12: 0, 13: 1}


def test_a_long_process_list_is_asked_again_with_more_room(driver) -> None:
    driver(pids={0: list(range(1, 101))})
    assert len(nvml.compute_processes()) == 100


def test_a_figure_the_card_does_not_give_is_unknown_not_zero(driver) -> None:
    fake = driver()
    fake.error = {"memory": 3, "utilization": 3}
    card = hardware.detect_gpu_devices()[0]
    assert (card.total_vram_gb, card.used_vram_gb, card.utilization_percent) == (None, None, None)
    assert system._gpu_figures() is None


@pytest.mark.parametrize("broken", [{"init": 18}, {"count": 15}, {"handle": 15}, {"handle": 4}, {"memory": 999}])
def test_a_driver_that_fails_hands_over_to_nvidia_smi_and_is_tried_again(driver, monkeypatch, broken) -> None:
    fake = driver()
    fake.error = broken  # 18: the driver was updated while Voxa ran; 15: the card is gone
    started: list[str] = []

    def nvidia_smi(command, **_):
        started.append(command[0])
        return subprocess.CompletedProcess(command, 0, "0, From nvidia-smi, 4096, 900, 12\n", "")

    monkeypatch.setattr(subprocess, "run", nvidia_smi)
    assert hardware.detect_gpu_devices()[0].name == "From nvidia-smi"
    assert started == ["nvidia-smi"]
    fake.error = {}
    assert hardware.detect_gpu_devices()[0].name == "NVIDIA GeForce RTX 4070"
    assert started == ["nvidia-smi"]


def test_without_a_driver_in_the_sandbox_every_reading_asks_the_computer(monkeypatch) -> None:
    """The gauge, the card list and the process check used to try only the bundled copy."""
    monkeypatch.setattr(hardware, "IN_FLATPAK", True)
    answers = {
        "--query-gpu=index,name,memory.total,memory.used,utilization.gpu": "0, RTX, 4096, 1024, 12\n",
        "--query-gpu=index,name,memory.total": "0, RTX, 4096\n",
        "--query-gpu=index,gpu_bus_id": "0, 00000000:01:00.0\n",
        "--query-compute-apps=pid,gpu_bus_id": "4242, 00000000:01:00.0\n",
    }

    def host(command, **_):
        assert command[:4] == ["flatpak-spawn", "--host", "--directory=/", "nvidia-smi"]
        return subprocess.CompletedProcess(command, 0, answers[command[4]], "")

    monkeypatch.setattr(subprocess, "run", host)
    assert hardware.sample_gpu_usage() == hardware.GpuUsage(12.0, 1.0, 4.0)
    assert hardware.detect_gpus() == (hardware.Gpu(0, "GPU 0: RTX", 4.0),)
    assert hardware.compute_app_gpu_index(4242) == 0


def test_the_package_ships_no_nvidia_driver_files() -> None:
    root = hardware.Path(__file__).resolve().parents[1]
    assert not (root / "packaging/flatpak/nvml").exists()
    for name in ("io.github.crhy.voxa.yml", "io.github.crhy.voxatest.yml", "packaging/flatpak/voxa",
                 "packaging/flatpak/voxatest", "tools/run-local-flatpak.sh"):
        assert "nvml" not in (root / name).read_text(encoding="utf-8"), name
