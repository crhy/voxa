"""vx28: the first chunk must be a clause, not the whole reply (crhy/voxa#69).

kokoro_onnx packs a reply into batches of up to 510 phonemes, so a chat-length
reply was ONE batch and the first streamed chunk waited for the entire reply's
inference (text -> first audio p50 765 ms on CPU). The voice server now caps the
batch at a clause and ties the ONNX provider to the device it picked; both are
proved here with fakes only - no weights, no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import types
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_voice_server():
    path = ROOT / "voice-server" / "voice_server.py"
    spec = importlib.util.spec_from_file_location("voice_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def voices_tree(tmp_path):
    """voices/maggie.json choosing the kokoro engine + a tiny merged voices npz."""
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "maggie.json").write_text(
        json.dumps({"voice": "maggie", "engine": "kokoro", "blend": {"af_heart": 1.0}})
    )
    kokoro = tmp_path / "models" / "kokoro"
    kokoro.mkdir(parents=True)
    (kokoro / "model.onnx").write_bytes(b"fake onnx")
    with open(kokoro / "voices.bin", "wb") as handle:
        np.savez(handle, af_heart=np.zeros((510, 1, 256), np.float32))
    return tmp_path


def _fake_kokoro_module(monkeypatch, limits: list[int]) -> types.ModuleType:
    """A stand-in for kokoro_onnx: records the batch limit split_phonemes is
    called with and hands back one batch per call."""
    fake = types.ModuleType("kokoro_onnx")

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            self.model_path, self.voices_path = model_path, voices_path

    def split_phonemes(phonemes: str, max_length: int = 510) -> list[str]:
        limits.append(max_length)
        return [phonemes]

    fake.Kokoro = FakeKokoro
    fake.split_phonemes = split_phonemes
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake)
    return fake


def test_the_stream_batch_is_capped_at_a_clause(monkeypatch) -> None:
    """The engine's kokoro class splits at STREAM_BATCH_PHONEMES, not the
    library's 510: the first chunk is a clause, the rest streams behind it."""
    module = _load_voice_server()
    assert module.STREAM_BATCH_PHONEMES == 48
    limits: list[int] = []
    _fake_kokoro_module(monkeypatch, limits)

    engine = module.KokoroEngine._kokoro_class()("/fake.onnx", "/fake.bin")
    engine._split_phonemes("word " * 200)

    assert limits == [48], "the batch cap must reach the splitter"


def test_the_batch_cap_follows_the_env_override(monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setenv("VOXA_STREAM_BATCH_PHONEMES", "16")
    module = _load_voice_server()  # the knob is read at import
    assert module.STREAM_BATCH_PHONEMES == 16
    limits: list[int] = []
    _fake_kokoro_module(monkeypatch, limits)

    engine = module.KokoroEngine._kokoro_class()("/fake.onnx", "/fake.bin")
    engine._split_phonemes("word " * 200)

    assert limits == [16]


class _ProviderCapturingKokoro:
    """Records the ONNX_PROVIDER in force while the session is built."""

    seen: list[str | None] = []

    def __init__(self, model_path: str, voices_path: str) -> None:
        _ProviderCapturingKokoro.seen.append(os.environ.get("ONNX_PROVIDER"))


@pytest.mark.parametrize(
    ("device", "available", "expected"),
    [
        ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDAExecutionProvider"),
        ("cuda", ["CPUExecutionProvider"], "CPUExecutionProvider"),  # no CUDA build: stay off the GPU
        ("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"], "CPUExecutionProvider"),
    ],
)
def test_the_provider_follows_the_device_and_the_env_is_restored(
    voices_tree, monkeypatch, device, available, expected
) -> None:
    module = _load_voice_server()
    monkeypatch.setattr(module, "cuda_providers", lambda: available)
    monkeypatch.delenv("ONNX_PROVIDER", raising=False)
    _ProviderCapturingKokoro.seen = []
    monkeypatch.setattr(
        module.KokoroEngine, "_kokoro_class", staticmethod(lambda: _ProviderCapturingKokoro)
    )
    meta = json.loads((voices_tree / "voices" / "maggie.json").read_text())

    engine = module.KokoroEngine(voices_tree / "voices", "maggie", meta, device=device)

    assert _ProviderCapturingKokoro.seen == [expected]
    assert engine.device == device
    # the variable is only read while the session is built: never leak it
    assert "ONNX_PROVIDER" not in os.environ


def test_a_preexisting_provider_setting_is_put_back(voices_tree, monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setattr(module, "cuda_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setenv("ONNX_PROVIDER", "SomeOtherProvider")
    _ProviderCapturingKokoro.seen = []
    monkeypatch.setattr(
        module.KokoroEngine, "_kokoro_class", staticmethod(lambda: _ProviderCapturingKokoro)
    )
    meta = json.loads((voices_tree / "voices" / "maggie.json").read_text())

    module.KokoroEngine(voices_tree / "voices", "maggie", meta, device="cuda")

    assert _ProviderCapturingKokoro.seen == ["CUDAExecutionProvider"]
    assert os.environ["ONNX_PROVIDER"] == "SomeOtherProvider"


class _FakeStreamingKokoro:
    """Two chunks, so the stream contract and the first-chunk log can be seen."""

    def __init__(self, model_path: str, voices_path: str) -> None:
        pass

    async def create_stream(self, text, voice, speed=1.0, lang="en-us", **kwargs):
        for _ in range(2):
            yield np.zeros(480, dtype=np.float32), 24_000


def test_the_stream_endpoint_logs_the_first_chunk_delay(
    voices_tree, monkeypatch, caplog
) -> None:
    """vx28: where the words-to-sound time goes needs numbers - the server logs
    the first chunk's delay per request, and the stream still replies meta+PCM."""
    module = _load_voice_server()
    monkeypatch.setattr(
        module.KokoroEngine, "_kokoro_class", staticmethod(lambda: _FakeStreamingKokoro)
    )
    module.Handler.engine = module.Engines("cpu", voices_tree / "voices", watermark=False)
    server = module.ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with caplog.at_level(logging.INFO, logger="voxa-voice-server"):
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/synthesize_stream",
                data=json.dumps({"text": "Morning", "voice": "maggie"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=10) as resp:
                body = resp.read()
        meta_line, _, pcm = body.partition(b"\n")
        assert json.loads(meta_line) == {"rate": 24_000, "channels": 1, "bits": 16}
        assert len(pcm) == 2 * 480 * 2  # two s16le chunks
        assert any(
            record.getMessage().startswith("stream-tts first chunk")
            and "device cpu" in record.getMessage()
            for record in caplog.records
        ), "the first chunk's delay must be logged"
    finally:
        server.shutdown()
        server.server_close()
        module.Handler.engine = None