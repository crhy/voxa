"""vdict10 (crhy/voxa#188): the brain is placed on the NVIDIA cards only, with a
partial offload, and an unknown card's memory never forces the whole model onto
the CPU.

The field run these tests are built on (IdeaPad, 2026-12-19): an AMD Cezanne iGPU
plus an RTX 3050 Ti 4 GB under Flatpak. ``free_gpu_vram_bytes`` returned
``(None, 3.3 GB)`` - the NVIDIA card unreadable, the iGPU's shared memory counted
as free - and the all-or-nothing ``small_brain_on_gpu`` then sent ``num_gpu 0`` for
every brain over ~2.5 GB: the whole Qwen3-4B on the CPU at 590 % with ``size_vram
0`` while the 4 GB card sat idle. No real card, subprocess or model is touched.
"""

from __future__ import annotations

import io
import json
import threading
from unittest.mock import patch

import pytest

from voxa import hardware, ollama
from voxa.hardware import GpuDevice

QWEN4B = int(3.64 * 1024**3)
SPACED = 777 * 1024**2


@pytest.fixture(autouse=True)
def _fresh_state():
    ollama.set_hearing_on_gpu(False)
    ollama._HEARING_NUM_GPU.clear()
    ollama._SMALL_BRAIN_SIZES.clear()
    ollama._SMALL_BRAIN_STREAMED.clear()
    yield
    ollama.set_hearing_on_gpu(False)
    ollama._HEARING_NUM_GPU.clear()
    ollama._SMALL_BRAIN_SIZES.clear()
    ollama._SMALL_BRAIN_STREAMED.clear()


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


def _seed_size(model: str, size: int) -> None:
    # The size Ollama's own list would report, so both the old and the new
    # placement read the same figure without a live /api/tags call.
    ollama._SMALL_BRAIN_SIZES[ollama._small_brain_model_key(model)] = size


class FakeResponse(io.BytesIO):
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _request_body(mocked: object) -> dict:
    return json.loads(mocked.call_args[0][0].data)


# --- step 1: brain placement on the NVIDIA cards, partial offload -----------------


def test_a_readable_nvidia_card_gets_a_partial_offload_never_zero(monkeypatch) -> None:
    # The field's mixed probe still reads the NVIDIA card as None and the iGPU as
    # 3.3 GB of "free" - the new code must ignore that tuple and look at the card
    # listing, where a 4 GB NVIDIA card with 1.8 GB free is readable.
    monkeypatch.setattr(hardware, "free_gpu_vram_bytes", lambda devices=None: (None, int(3.3 * 1024**3)))
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *a, **k: [
        _card(0, "amd", 4.0, 0.7),                              # the iGPU: 3.3 GB shared "free"
        _card(1, "nvidia", 4.0, 2.2, bus_id="0000:01:00.0"),   # 1.8 GB free
    ])
    _seed_size("qwen3-4b", QWEN4B)
    client = ollama.OllamaClient()
    monkeypatch.setattr(client, "_model_block_count", lambda _model: 36)
    reply = FakeResponse(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        client.generate_stream(
            model="qwen3-4b", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda _c: None
        )
    layers = _request_body(mocked)["options"]["num_gpu"]
    # 1.8 GB free minus the 300 MB margin buys part of a 36-layer / 3.64 GB model.
    assert layers != 0, "a readable card must never force the whole brain onto the CPU"
    assert 0 < layers < 36, "the offload is partial, not all-or-nothing"


def test_an_unreadable_nvidia_card_omits_num_gpu(monkeypatch) -> None:
    # The field tuple: the NVIDIA card is listed but its memory does not read, and
    # only the AMD iGPU's shared memory does. Unknown VRAM is left to Ollama, never
    # answered with num_gpu 0.
    monkeypatch.setattr(hardware, "free_gpu_vram_bytes", lambda devices=None: (None, int(3.3 * 1024**3)))
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *a, **k: [
        _card(0, "nvidia"),                                    # listed, no memory figures
        _card(1, "amd", 4.0, 0.7),
    ])
    _seed_size("qwen3-4b", QWEN4B)
    reply = FakeResponse(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        ollama.OllamaClient().generate_stream(
            model="qwen3-4b", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda _c: None
        )
    assert "num_gpu" not in _request_body(mocked)["options"]


def test_an_amd_only_machine_leaves_the_fit_to_ollama(monkeypatch) -> None:
    # No CUDA card at all: there is no NVIDIA VRAM to size against, so the request
    # carries no num_gpu and Ollama fits the model itself (ROCm, Vulkan or CPU).
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *a, **k: [_card(0, "amd", 4.0, 0.7)])
    _seed_size("qwen3-4b", QWEN4B)
    reply = FakeResponse(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        ollama.OllamaClient().generate_stream(
            model="qwen3-4b", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda _c: None
        )
    assert "num_gpu" not in _request_body(mocked)["options"]


def test_a_known_full_nvidia_card_still_says_cpu(monkeypatch) -> None:
    # vx04's measured machine is preserved: two NVIDIA cards both nearly full, the
    # brain's size known but its layer count not. With no room on any card the
    # request still says num_gpu 0 rather than making Ollama thrash a load.
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *a, **k: [
        _card(0, "nvidia", 24.0, 24.0 - 288 / 1024, bus_id="0000:01:00.0"),
        _card(1, "nvidia", 8.0, 8.0 - 192 / 1024, bus_id="0000:02:00.0"),
    ])
    _seed_size("spaced:0.8b-facts", SPACED)
    client = ollama.OllamaClient()
    monkeypatch.setattr(client, "_model_block_count", lambda _model: None)
    reply = FakeResponse(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        client.generate_stream(
            model="spaced:0.8b-facts", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda _c: None
        )
    assert _request_body(mocked)["options"]["num_gpu"] == 0