"""vx04: the small brain runs on the CPU when the GPUs are full, and Ollama
never reloads it per turn.

rhY's machine, measured (2026-12-03): with Strata loaded GPU 0 holds 287 MiB
free and GPU 1 261 MiB, while Ollama's small brain needs 777 MiB on the GPU.
Ollama tries to fit layers, Voxa's request gives up, Ollama aborts the load,
and the NEXT turn starts loading again. So when no card can hold the brain,
every request says {"num_gpu": 0} and keep_alive keeps the model resident;
llama.cpp starts with -ngl 0 in the same case. There is no GPU on the machine
these tests run on that they may trust: the probes are fed canned nvidia-smi
output and the assertions are about the request body and the command line.
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import threading
import urllib.request
from unittest.mock import patch

import pytest

from voxa import hardware, ollama
from voxa.engine import server_command
from voxa.ollama import (
    SMALL_BRAIN_COLD_LOAD_SECONDS,
    SMALL_BRAIN_KEEP_ALIVE,
    SMALL_BRAIN_STREAM_SECONDS,
    OllamaClient,
)

MIB = 1024 * 1024
# The exact figures rhY measured: two cards, both nearly held by other workloads.
FULL_CARDS = (
    "0, NVIDIA GeForce RTX 4090, 24576, 24288, 80\n"
    "1, NVIDIA GeForce RTX 3060, 8192, 8000, 0\n"
)
# spaced:0.8b-facts, 777 MiB, as Ollama's own /api/tags reports it.
MODEL_BYTES = 777 * MIB


@pytest.fixture(autouse=True)
def _fresh_choices() -> None:
    """The per-model caches are process-wide like the real ones must be; a test
    must not inherit the choices or sizes of the test before it."""
    ollama._SMALL_BRAIN_SIZES.clear()
    ollama._SMALL_BRAIN_STREAMED.clear()
    yield
    ollama._SMALL_BRAIN_SIZES.clear()
    ollama._SMALL_BRAIN_STREAMED.clear()


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _run(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def _chat_lines() -> bytes:
    return b'{"message":{"role":"assistant","content":"ok"},"done":true}\n'


def _body_of(mocked: object, index: int = -1) -> dict:
    request = mocked.call_args_list[index].args[0]
    return json.loads(request.data)


# --- the helper (task step 1) -----------------------------------------------------

@pytest.mark.parametrize(
    ("model_bytes", "free_per_card", "expected"),
    [
        # Measured machine: 777 MiB needs 777*1.3 + 768 = 1778 MiB on one card.
        (777 * MIB, (287 * MIB, 261 * MIB), False),
        # A card that could hold it: the decision is True for the machine.
        (777 * MIB, (287 * MIB, 2 * 1024 * MIB), True),
        # Exactly the needed figure is room enough...
        (777 * MIB, (math.ceil(777 * MIB * 1.3) + 768 * MIB,), True),
        # ...one byte short is not.
        (777 * MIB, (math.ceil(777 * MIB * 1.3) + 768 * MIB - 1,), False),
        # A card that reports nothing is not a card with room.
        (777 * MIB, (None, 287 * MIB), False),
        # No cards at all: the CPU is the only place.
        (777 * MIB, (), False),
        # A bigger model needs more: 2 GiB wants 2*1.3 GiB + 768 MiB = 3430.4 MiB.
        (2048 * MIB, (3430 * MIB,), False),
        (2048 * MIB, (3431 * MIB,), True),
    ],
)
def test_small_brain_on_gpu_table(model_bytes: int, free_per_card: tuple, expected: bool) -> None:
    assert hardware.small_brain_on_gpu(model_bytes, free_per_card) is expected


def test_small_brain_on_gpu_margin_is_a_tunable() -> None:
    # The default margin is 768 MiB; a caller asking for none fits more models.
    just_the_weights = (math.ceil(777 * MIB * 1.3),)
    assert hardware.small_brain_on_gpu(777 * MIB, just_the_weights) is False
    assert hardware.small_brain_on_gpu(777 * MIB, just_the_weights, margin_bytes=0) is True


def test_free_gpu_vram_bytes_reads_each_card() -> None:
    with patch("subprocess.run", return_value=_run(FULL_CARDS)):
        free = hardware.free_gpu_vram_bytes()
    assert free == (288 * MIB, 192 * MIB)
    assert hardware.small_brain_on_gpu(MODEL_BYTES, free) is False


# --- Ollama: told CPU, the request says so (task steps 2 and 3) --------------------

def test_told_cpu_sends_num_gpu_zero_and_keep_alive() -> None:
    with patch("voxa.ollama.open_url", return_value=FakeResponse(_chat_lines())) as opened:
        answer = OllamaClient(small_brain_on_gpu=False).generate_stream(
            model="spaced:0.8b-facts",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )
    assert answer == "ok"
    body = _body_of(opened)
    assert body["options"]["num_gpu"] == 0
    assert body["keep_alive"] == SMALL_BRAIN_KEEP_ALIVE


def test_told_gpu_still_keeps_the_model_resident() -> None:
    with patch("voxa.ollama.open_url", return_value=FakeResponse(_chat_lines())) as opened:
        OllamaClient(small_brain_on_gpu=True).generate_stream(
            model="spaced:0.8b-facts",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )
    body = _body_of(opened)
    assert "num_gpu" not in body["options"]
    assert body["keep_alive"] == SMALL_BRAIN_KEEP_ALIVE == "30m"


def _tags_and_chat(model: str, size: int):
    def open_url(request: urllib.request.Request, timeout: float) -> FakeResponse:
        if request.full_url.endswith("/api/tags"):
            payload = {"models": [{"name": model, "size": size}]}
            return FakeResponse(json.dumps(payload).encode())
        return FakeResponse(_chat_lines())

    return open_url


def test_measured_machine_decides_cpu_per_request() -> None:
    # No flag is passed: the size comes from Ollama's own list (the picker
    # measures it once per model) and the free VRAM from the canned nvidia-smi,
    # exactly rhY's numbers.
    client = OllamaClient()
    with (
        patch("subprocess.run", return_value=_run(FULL_CARDS)),
        patch("voxa.ollama.open_url", side_effect=_tags_and_chat("spaced:0.8b-facts", MODEL_BYTES)),
    ):
        assert client.small_brain_on_gpu("spaced:0.8b-facts") is False
    with (
        patch("subprocess.run", return_value=_run(FULL_CARDS)),
        patch("voxa.ollama.open_url", side_effect=_tags_and_chat("spaced:0.8b-facts", MODEL_BYTES)) as opened,
    ):
        client.generate_stream(
            model="spaced:0.8b-facts",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )
    body = _body_of(opened, -1)
    assert body["options"]["num_gpu"] == 0
    assert body["keep_alive"] == SMALL_BRAIN_KEEP_ALIVE


def test_roomy_machine_keeps_today_behaviour() -> None:
    roomy = "0, NVIDIA GeForce RTX 3060, 8192, 0, 0\n"
    client = OllamaClient()
    with (
        patch("subprocess.run", return_value=_run(roomy)),
        patch("voxa.ollama.open_url", side_effect=_tags_and_chat("gemma3:1b", 800 * MIB)),
    ):
        assert client.small_brain_on_gpu("gemma3:1b") is True
    with (
        patch("subprocess.run", return_value=_run(roomy)),
        patch("voxa.ollama.open_url", side_effect=_tags_and_chat("gemma3:1b", 800 * MIB)) as opened,
    ):
        client.generate_stream(
            model="gemma3:1b",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )
    body = _body_of(opened, -1)
    assert "num_gpu" not in body["options"]
    assert body["keep_alive"] == SMALL_BRAIN_KEEP_ALIVE


def test_unknown_size_keeps_today_behaviour() -> None:
    # /api/tags answers but does not know the size: do not change the request.
    def open_url(request: urllib.request.Request, timeout: float) -> FakeResponse:
        if request.full_url.endswith("/api/tags"):
            return FakeResponse(b'{"models":[{"name":"spaced:0.8b-facts"}]}')
        return FakeResponse(_chat_lines())

    client = OllamaClient()
    with (
        patch("subprocess.run", return_value=_run(FULL_CARDS)),
        patch("voxa.ollama.open_url", side_effect=open_url) as opened,
    ):
        assert client.small_brain_on_gpu("spaced:0.8b-facts") is True
        client.generate_stream(
            model="spaced:0.8b-facts",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )
    assert "num_gpu" not in _body_of(opened, -1)["options"]


# --- the first request must not abort the cold load (task step 3) ------------------

def test_first_request_timeout_covers_a_cold_load() -> None:
    def fresh(request: urllib.request.Request, timeout: float) -> FakeResponse:
        return FakeResponse(_chat_lines())

    with patch("voxa.ollama.open_url", side_effect=fresh) as opened:
        client = OllamaClient(small_brain_on_gpu=True)
        client.generate_stream(
            model="first:model", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda chunk: None
        )
        first = opened.call_args.kwargs["timeout"]
        client.generate_stream(
            model="first:model", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda chunk: None
        )
        second = opened.call_args.kwargs["timeout"]
    assert first >= SMALL_BRAIN_COLD_LOAD_SECONDS
    assert second == SMALL_BRAIN_STREAM_SECONDS


def test_model_change_streams_long_again() -> None:
    def fresh(request: urllib.request.Request, timeout: float) -> FakeResponse:
        return FakeResponse(_chat_lines())

    with patch("voxa.ollama.open_url", side_effect=fresh) as opened:
        client = OllamaClient(small_brain_on_gpu=True)
        client.generate_stream(
            model="one:model", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda chunk: None
        )
        client.generate_stream(
            model="two:model", prompt="hi", cancel_event=threading.Event(), on_chunk=lambda chunk: None
        )
        timeout = opened.call_args.kwargs["timeout"]
    assert timeout >= SMALL_BRAIN_COLD_LOAD_SECONDS


# --- llama.cpp: -ngl 0 in the same case (task step 2) ------------------------------

def test_engine_command_keeps_layers_off_a_full_gpu() -> None:
    command = server_command(
        "m.gguf", "127.0.0.1", 8781, server="/app/bin/llama-server", offload=False
    )
    assert command[command.index("-ngl") + 1] == "0"


def test_engine_command_offloads_when_a_card_has_room() -> None:
    command = server_command("m.gguf", "127.0.0.1", 8781, server="/app/bin/llama-server")
    assert command[command.index("-ngl") + 1] == "99"


# --- the picker says where the brain runs (task step 4) -----------------------------

def test_picker_detail_says_cpu_when_gpus_are_full() -> None:
    pytest.importorskip("gi")
    from voxa.ui.model_selector import gpu_status_detail

    assert gpu_status_detail("auto", (0, 1), gpus_full=True) == "CPU (GPUs full)"
    # The choice is shown once: nothing changes when the cards have room, and a
    # saved card still names itself.
    assert gpu_status_detail("auto", (0, 1)) == ""
    assert gpu_status_detail("auto", (0, 1), gpus_full=False) == ""
    assert gpu_status_detail("gpu:1", (0, 1), gpus_full=True) == "card 1"
    assert gpu_status_detail("cpu", (0, 1), gpus_full=True) == "processor"
