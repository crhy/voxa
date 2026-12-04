"""vx16b: the voice server serves a Kokoro-BLEND Maggie without Chatterbox.

Fake models only: a fake Kokoro stand-in and a tiny merged voices npz prove the
contract (blend math, env paths, WAV bytes, /health) without any weights.
"""

from __future__ import annotations

import importlib.util
import json
import threading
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
    """voices/maggie.wav (sample render) + maggie.json choosing the kokoro engine,
    plus models/kokoro/model.onnx + voices.bin (two 510x1x256 embeddings)."""
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "maggie.wav").write_bytes(b"RIFF fake render")
    blend = {"af_heart": 0.75, "bf_emma": 0.25}
    (voices / "maggie.json").write_text(
        json.dumps(
            {
                "voice": "maggie",
                "engine": "kokoro",
                "blend": blend,
                "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
                "speed": 1.0,
                "lang": "en-us",
                "designed_not_cloned": True,
            },
            indent=2,
        )
    )
    kokoro = tmp_path / "models" / "kokoro"
    kokoro.mkdir(parents=True)
    (kokoro / "model.onnx").write_bytes(b"fake onnx")
    with open(kokoro / "voices.bin", "wb") as handle:
        np.savez(
            handle,
            af_heart=np.full((510, 1, 256), 0.8, dtype=np.float32),
            bf_emma=np.full((510, 1, 256), -0.4, dtype=np.float32),
        )
    return tmp_path


class FakeKokoro:
    calls: list[dict] = []

    def __init__(self, model_path: str, voices_path: str) -> None:
        self.model_path, self.voices_path = model_path, voices_path

    def create(self, text, voice, speed=1.0, lang="en-us"):
        FakeKokoro.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        return np.zeros(480, dtype=np.float32), 24000


def test_kokoro_blend_engine_blend_math_and_serving(tmp_path, voices_tree, monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setenv("VOXA_KOKORO_MODEL", str(voices_tree / "models" / "kokoro" / "model.onnx"))
    monkeypatch.setenv("VOXA_KOKORO_VOICES", str(voices_tree / "models" / "kokoro" / "voices.bin"))
    FakeKokoro.calls = []
    monkeypatch.setattr(module.KokoroEngine, "_kokoro_class", staticmethod(lambda: FakeKokoro))

    engines = module.Engines("cpu", voices_tree / "voices", watermark=False)
    assert engines.voices() == ["maggie"]
    wav = engines.synthesize("Hello Maggie", "maggie")
    assert wav[:4] == b"RIFF"

    call = FakeKokoro.calls[-1]
    # 0.75 af_heart (0.8) + 0.25 bf_emma (-0.4) = 0.5 blended style, shape kept
    assert np.allclose(call["voice"], 0.5, atol=1e-6)
    assert call["voice"].shape == (510, 1, 256)
    assert call["text"] == "Hello Maggie" and call["lang"] == "en-us" and call["speed"] == 1.0

    # no Chatterbox anywhere: the blend engine never loads it
    assert "chatterbox" not in engines._cache and "kokoro:maggie" in engines._cache


def test_kokoro_paths_come_from_env_and_default_bundle(monkeypatch, tmp_path) -> None:
    module = _load_voice_server()
    monkeypatch.delenv("VOXA_KOKORO_MODEL", raising=False)
    monkeypatch.delenv("VOXA_KOKORO_VOICES", raising=False)
    monkeypatch.setattr(module.KokoroEngine, "_kokoro_class", staticmethod(lambda: FakeKokoro))
    (tmp_path / "voices").mkdir()
    (tmp_path / "voices" / "maggie.json").write_text(json.dumps({"engine": "kokoro", "blend": {"af_heart": 1.0}}))
    (tmp_path / "models" / "kokoro").mkdir(parents=True, exist_ok=True)
    with open(tmp_path / "models" / "kokoro" / "voices.bin", "wb") as handle:
        np.savez(handle, af_heart=np.zeros((510, 1, 256), np.float32))
    engines = module.Engines("cpu", tmp_path / "voices", watermark=False)
    engines.synthesize("hi", "maggie")
    call = FakeKokoro.calls[-1]
    assert call["voice"].shape == (510, 1, 256)


def test_missing_embedding_is_a_voice_error(tmp_path, monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setattr(module.KokoroEngine, "_kokoro_class", staticmethod(lambda: FakeKokoro))
    engines = module.Engines("cpu", tmp_path, watermark=False)
    (tmp_path / "ghost.json").write_text(json.dumps({"engine": "kokoro", "blend": {"nope": 1.0}}))
    with open(tmp_path / "voices.bin", "wb") as handle:
        np.savez(handle, af_heart=np.zeros((510, 1, 256), np.float32))
    monkeypatch.setenv("VOXA_KOKORO_VOICES", str(tmp_path / "voices.bin"))
    with pytest.raises(module.VoiceError):
        engines.synthesize("hi", "ghost")


def test_unknown_voice_without_a_clip_still_404s(tmp_path) -> None:
    module = _load_voice_server()
    engines = module.Engines("cpu", tmp_path, watermark=False)
    with pytest.raises(module.VoiceError):
        engines.synthesize("hi", "nobody")


def test_http_contract_with_a_fake_kokoro_engine(tmp_path, voices_tree, monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setenv("VOXA_KOKORO_MODEL", str(voices_tree / "models" / "kokoro" / "model.onnx"))
    monkeypatch.setenv("VOXA_KOKORO_VOICES", str(voices_tree / "models" / "kokoro" / "voices.bin"))
    FakeKokoro.calls = []
    monkeypatch.setattr(module.KokoroEngine, "_kokoro_class", staticmethod(lambda: FakeKokoro))
    module.Handler.engine = module.Engines("cpu", voices_tree / "voices", watermark=False)
    server = module.ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read())
        assert health["ok"] is True and health["voices"] == ["maggie"]
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/synthesize",
            data=json.dumps({"text": "Morning", "voice": "maggie"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as resp:
            audio = resp.read()
        assert audio[:4] == b"RIFF" and FakeKokoro.calls[-1]["text"] == "Morning"
    finally:
        server.shutdown()
        server.server_close()
        module.Handler.engine = None
