"""vdict6 (crhy/voxa#188): Whisper's "auto" must never hand CTranslate2 the
mixed listing's index, and the NVIDIA card must survive an unreadable memory
read.

The field machine these tests are built on (IdeaPad, 2026-12-19): an AMD Cezanne
iGPU plus an RTX 3050 Ti 4 GB, Voxa 0.1.13-rc1 under Flatpak. The sysfs probe
listed the NVIDIA card at position 1 with no memory figures (the bundled NVML
did not match the host driver) while the AMD iGPU read 4 GB of shared memory, so
the old pick handed CTranslate2 "cuda:1" - a device CUDA does not have - the
load failed and Whisper dropped onto the processor in silence.

No real card, no real subprocess and no real model is touched: the device
lists are fake, nvidia-smi is a fake whose first try fails inside Flatpak, and
the sysfs fixture is a throwaway directory.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import types

import pytest

from voxa import hardware
from voxa.config import Settings
from voxa.hardware import GpuDevice
from voxa.server import AiServerManager
from voxa.transcription import WhisperService


def _card(index: int, vendor: str, total: float | None = None, used: float | None = None,
          bus_id: str | None = None) -> GpuDevice:
    return GpuDevice(
        index=index,
        vendor=vendor,
        name=f"{vendor} card {index}",
        total_vram_gb=total,
        used_vram_gb=used,
        utilization_percent=0.0,
        device_id=f"{vendor}:{index}",
        pci_bus_id=bus_id,
    )


# The field laptop's listing: the NVIDIA card first with no memory figures at
# all, the AMD iGPU second with shared memory that reads fine.
FIELD_CARDS = [_card(0, "nvidia"), _card(1, "amd", 4.0, 0.9)]
# The same two cards in the other listing order.
AMD_FIRST_CARDS = [_card(0, "amd", 4.0, 0.0), _card(1, "nvidia")]


# --- hardware.py: the ordinals the backends actually use -------------------


def test_backend_ordinals_number_one_vendor_by_pci_bus_order() -> None:
    # The backends number a vendor's cards by PCI bus order; the mixed listing
    # is ordered by card number, and the two are not the same order.
    reversed_buses = [_card(0, "nvidia", bus_id="0000:06:00.0"), _card(1, "nvidia", bus_id="0000:01:00.0")]
    assert hardware.backend_ordinals(reversed_buses, "nvidia") == {0: 1, 1: 0}

    # The tool probes already list in PCI order and carry no bus id: the
    # listing position is the ordinal.
    plain = [_card(0, "nvidia"), _card(1, "nvidia")]
    assert hardware.backend_ordinals(plain, "nvidia") == {0: 0, 1: 1}

    # The mapping is vendor-scoped: an AMD-only machine has no CUDA ordinals.
    amd_only = [_card(0, "amd", 4.0)]
    assert hardware.backend_ordinals(amd_only, "nvidia") == {}
    assert hardware.backend_ordinals(amd_only, "amd") == {0: 0}


def test_the_field_laptop_cuda_pick_is_ordinal_zero() -> None:
    # Task step 5, case 1: [nvidia (vram unknown), amd 4 GB] -> cuda:0. The
    # old pick returned the AMD card's listing position (1), which CUDA does
    # not have; the NVIDIA card is the only CUDA device here and its ordinal
    # is 0 whatever its memory figures say.
    picked = hardware.cuda_card_with_most_free_vram(FIELD_CARDS)
    assert picked is not None
    ordinal, card = picked
    assert ordinal == 0
    assert card.vendor == "nvidia"
    assert card.index == 0


def test_an_amd_first_listing_still_yields_cuda_zero() -> None:
    # Task step 5, case 2: [amd, nvidia] -> cuda:0. The NVIDIA card sits at
    # listing position 1; the number handed to the backend must still be its
    # CUDA ordinal, 0 - never the listing position.
    picked = hardware.cuda_card_with_most_free_vram(AMD_FIRST_CARDS)
    assert picked is not None
    ordinal, card = picked
    assert ordinal == 0
    assert card.vendor == "nvidia"
    assert card.index == 1  # the listing position is NOT the number sent


def test_two_nvidia_cards_go_to_the_roomier_one_by_ordinal() -> None:
    # Task step 5, case 3: [nvidia, nvidia] -> the one with most free memory.
    cards = [_card(0, "nvidia", 4.0, 0.0), _card(1, "nvidia", 8.0, 1.0)]
    picked = hardware.cuda_card_with_most_free_vram(cards)
    assert picked is not None
    assert picked[0] == 1  # 7.0 GB free beats 4.0 GB, by CUDA ordinal
    assert picked[1].total_vram_gb == 8.0

    # A tie falls to the lower ordinal.
    tied = [_card(0, "nvidia", 4.0, 0.0), _card(1, "nvidia", 4.0, 0.0)]
    assert hardware.cuda_card_with_most_free_vram(tied)[0] == 0


def test_a_readable_card_outranks_an_unreadable_one() -> None:
    # Task step 2: an unreadable NVIDIA card is "unknown, try it" - but a
    # readable one with room to spare is the better answer, and when nothing
    # reads, the first NVIDIA card is still tried rather than losing the
    # machine to a card that reads nothing.
    mixed_readers = [_card(0, "nvidia"), _card(1, "nvidia", 8.0, 1.0)]
    assert hardware.cuda_card_with_most_free_vram(mixed_readers)[0] == 1

    all_unknown = [_card(0, "nvidia"), _card(1, "nvidia")]
    assert hardware.cuda_card_with_most_free_vram(all_unknown)[0] == 0


def test_no_nvidia_card_means_no_cuda_choice() -> None:
    assert hardware.cuda_card_with_most_free_vram([_card(0, "amd", 4.0)]) is None
    assert hardware.cuda_card_with_most_free_vram([]) is None


def test_find_card_reads_a_backend_facing_id() -> None:
    # resolve_brain_device answers in "<vendor>:<backend ordinal>", which on a
    # mixed listing is not the card's device_id: the vendor scopes the search
    # and the ordinal picks that vendor's card in backend order.
    cards = [_card(0, "amd", 4.0), _card(1, "nvidia")]
    assert hardware.find_card(cards, "nvidia:0").index == 1
    assert hardware.find_card(cards, "amd:0").index == 0
    assert hardware.find_card(cards, "nvidia:1") is None  # no second CUDA card
    # A bare ordinal (what CUDA_VISIBLE_DEVICES and --main-gpu carry) is read
    # as an NVIDIA one first, and falls back to the listing position without.
    assert hardware.find_card(cards, "0").index == 1
    assert hardware.find_card([_card(0, "amd", 4.0), _card(1, "amd", 4.0)], "1").index == 1


def test_resolve_brain_device_renumbers_a_mixed_listing_choice() -> None:
    # The saved "nvidia:1" names the NVIDIA card at mixed listing position 1;
    # the launch-facing id must be its CUDA ordinal, "nvidia:0".
    launch, reason = hardware.resolve_brain_device(
        "nvidia:1", [_card(0, "amd", 4.0, 0.9), _card(1, "nvidia")], reserved_gb=0.0
    )
    assert launch == "nvidia:0"
    assert "you chose GPU 1" in reason

    # On a single-vendor machine the saved id is already the ordinal and
    # comes back unchanged.
    single_vendor = [_card(0, "nvidia"), _card(1, "nvidia")]
    launch, _reason = hardware.resolve_brain_device("nvidia:1", single_vendor, reserved_gb=0.0)
    assert launch == "nvidia:1"


# --- hardware.py: the Flatpak nvidia-smi fallback --------------------------


def test_inside_flatpak_the_host_nvidia_smi_is_the_second_try(monkeypatch) -> None:
    # Task step 2: the bundled NVML (610.57.04) does not match every host
    # driver - on the field laptop it failed and the NVIDIA card came back
    # with no memory figures at all. Inside the Flatpak the host's own
    # nvidia-smi always matches the host driver, so it is the second try.
    monkeypatch.setattr(hardware, "IN_FLATPAK", True)
    query = ("--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(list(command))
        if len(calls) == 1:
            raise FileNotFoundError("the bundled NVML does not match this host driver")
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="0, NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096, 900, 12\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = hardware._run_nvidia_smi(query)
    assert result is not None
    assert calls[1][:4] == ["flatpak-spawn", "--host", "--directory=/", "nvidia-smi"]
    assert calls[1][4:] == list(query)

    # The host's answer parses into a card with its memory figures, which is
    # what was missing on the field laptop.
    devices = hardware._nvidia_devices()
    assert len(devices) == 1
    assert devices[0].vendor == "nvidia"
    assert devices[0].total_vram_gb == pytest.approx(4.0)
    assert devices[0].used_vram_gb == pytest.approx(900 / 1024.0)
    assert devices[0].utilization_percent == pytest.approx(12.0)


def test_outside_flatpak_there_is_one_nvidia_smi_try(monkeypatch) -> None:
    # A machine without the Flatpak has no host to reach: the single try
    # stands and a failure reads as "nothing could be run", not as a card.
    monkeypatch.setattr(hardware, "IN_FLATPAK", False)
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(list(command))
        raise FileNotFoundError("no nvidia-smi here")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert hardware._run_nvidia_smi(("--query-gpu=memory.total", "--format=csv,noheader,nounits")) is None
    assert len(calls) == 1


def test_the_sysfs_probe_reads_the_pci_bus_id_from_the_device_link(tmp_path) -> None:
    # /sys/class/drm/cardN/device is a symlink to the card's PCI address;
    # backend_ordinals needs it because the listing's card-number order is
    # not the backends' PCI order. A plain directory (the throwaway fixture
    # style) reads as None.
    card = tmp_path / "card0"
    card.mkdir()
    pci = tmp_path / "0000:01:00.0"
    pci.mkdir()
    (card / "device").symlink_to(pci)
    (pci / "vendor").write_text("0x1002\n", encoding="utf-8")
    (pci / "mem_info_vram_total").write_text(str(4 * 1024**3), encoding="utf-8")
    plain = tmp_path / "card1"
    (plain / "device").mkdir(parents=True)
    (plain / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")

    devices = hardware._sysfs_amdgpu_devices(tmp_path)

    assert [device.index for device in devices] == [0, 1]
    assert devices[0].vendor == "amd"
    assert devices[0].pci_bus_id == "0000:01:00.0"
    assert devices[1].pci_bus_id is None


# --- transcription.py: what Whisper is handed ------------------------------


def _install_recording_whisper(monkeypatch) -> list[dict]:
    """A fake faster_whisper whose every load records the kwargs it got."""
    recorded: list[dict] = []

    class RecordingModel:
        def __init__(self, model_name: str, **kwargs) -> None:
            self.model_name = model_name
            self.kwargs = kwargs
            recorded.append(kwargs)

        def transcribe(self, _audio, **_kwargs):
            return [], None

    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=RecordingModel))
    return recorded


def _load_and_wait(monkeypatch, cards, gpu_device: str = "auto") -> WhisperService:
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: cards)
    _install_recording_whisper(monkeypatch)
    service = WhisperService()
    ready = threading.Event()
    service.load_async("turbo", lambda *_args: ready.set(), lambda _error: None, gpu_device)
    assert ready.wait(5)
    return service


def test_whisper_auto_loads_the_field_laptop_nvidia_card_as_cuda_zero(monkeypatch) -> None:
    # Task step 5, case 1 end to end: on the field laptop's listing the load
    # must reach CTranslate2 as cuda:0. The old code said cuda:1 (the AMD
    # card's listing position), the load failed, and Whisper fell onto the
    # processor in silence.
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: FIELD_CARDS)
    recorded = _install_recording_whisper(monkeypatch)
    service = WhisperService()
    ready = threading.Event()
    service.load_async("turbo", lambda *_args: ready.set(), lambda _error: None)
    assert ready.wait(5)
    assert service.backend == "cuda/int8_float16:0"
    assert service.fell_back_to_cpu is False
    assert recorded and recorded[0]["device"] == "cuda"
    assert recorded[0]["device_index"] == 0


def test_whisper_auto_on_an_amd_first_listing_still_uses_cuda_zero(monkeypatch) -> None:
    # Task step 5, case 2 end to end: the AMD card is first in the listing,
    # the NVIDIA card second - the number handed over is still the NVIDIA
    # card's CUDA ordinal, 0.
    _install_recording_whisper(monkeypatch)
    service = _load_and_wait(monkeypatch, AMD_FIRST_CARDS)
    assert service.backend == "cuda/int8_float16:0"
    assert service._cuda_index == 0


def test_a_saved_mixed_listing_choice_reaches_whisper_as_its_ordinal(monkeypatch) -> None:
    # Task step 3: the saved "nvidia:1" (the NVIDIA card's position in the
    # mixed listing) must reach CTranslate2 as cuda:0, its CUDA ordinal.
    _install_recording_whisper(monkeypatch)
    service = _load_and_wait(monkeypatch, AMD_FIRST_CARDS, gpu_device="nvidia:1")
    assert service.backend == "cuda/int8_float16:0"
    assert service._cuda_index == 0


def test_an_amd_only_machine_runs_whisper_on_the_processor(monkeypatch) -> None:
    # Task step 5, case 4: an AMD or Intel card is never a CUDA device, so
    # there is no card to try and the load runs on the processor - without
    # the silent-fallback flag, because no card was ever tried.
    recorded = _install_recording_whisper(monkeypatch)
    service = _load_and_wait(monkeypatch, [_card(0, "amd", 4.0, 0.9)])
    assert service.backend == "cpu/int8"
    assert service.fell_back_to_cpu is False
    assert all(kwargs["device"] == "cpu" for kwargs in recorded)


def test_a_failed_cuda_attempt_logs_a_warning_and_reports_the_processor(monkeypatch, caplog) -> None:
    # Task step 5, case 5 + step 4: a CUDA load that fails used to end in a
    # silent CPU run. The log now names the card tried and the exception, and
    # what the service reports as its backend is the processor that really ran.
    class CudaFailsModel:
        def __init__(self, model_name: str, **kwargs) -> None:
            if kwargs.get("device") == "cuda":
                raise RuntimeError("CUDA failure: no device is number 1 on this machine")
            self.model_name = model_name

        def transcribe(self, _audio, **_kwargs):
            return [], None

    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=CudaFailsModel))
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: FIELD_CARDS)
    caplog.set_level(logging.WARNING, logger="voxa.transcription")

    service = WhisperService()
    ready = threading.Event()
    service.load_async("turbo", lambda *_args: ready.set(), lambda _error: None)
    assert ready.wait(5)
    assert service.backend == "cpu/int8"
    assert service.fell_back_to_cpu is True
    messages = [record.getMessage() for record in caplog.records]
    assert any("cuda:0 failed to load" in message and "no device is number 1" in message for message in messages)


# --- server.py: the brain's auto steering ----------------------------------


class FakeProcess:
    def __init__(self) -> None:
        self.pid = 4242
        self.running = True

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.running = False

    def kill(self) -> None:
        self.running = False

    def wait(self, timeout: float | None = None) -> int:
        return 0


class FakePopen:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __call__(self, command, *, env=None, stdout=None, stderr=None):
        self.calls.append((command, env))
        return FakeProcess()


def test_ollama_auto_steers_the_cuda_ordinal_on_a_mixed_machine(monkeypatch) -> None:
    # Task step 3: the brain's "auto" steering hands Ollama the NVIDIA card's
    # CUDA ordinal, not the mixed listing's position - on the field laptop the
    # old code pointed Ollama at the AMD iGPU's place in the list.
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: FIELD_CARDS)
    fake = FakePopen()
    manager = AiServerManager(
        Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434"),
        popen=fake,
        is_reachable=lambda _url: False,
        flatpak=lambda: False,
        ollama_lookup=lambda: "ollama",
        port_pid=lambda _port: None,
        process_uid=lambda _pid: os.geteuid(),
        process_env=lambda _pid: {},
        process_command=lambda _pid: [],
        gpu_index_of_pid=lambda _pid: None,
        stop_foreign=lambda _pid: False,
    )

    _command, env = manager._command("127.0.0.1", 11434)

    assert env is not None
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"