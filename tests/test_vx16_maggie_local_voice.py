"""vx16: Maggie — the designed, fully local voice, wired through Voxa's speech chain.

Runs WITHOUT any model: a fake HTTP voice server on 127.0.0.1 stands in for
voice-server/, exactly the contract voice_server.py speaks (POST /synthesize
{"text","voice"} -> WAV, GET /health -> {"ok": true}).
"""

from __future__ import annotations

import importlib.util
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from voxa import speech as speech_mod
from voxa.config import Settings
from voxa.speech import SpeechService, espeak_voice, is_local_voice, local_voice_name
from voxa.ui.preferences_constants import TTS_VOICES

ROOT = Path(__file__).resolve().parents[1]


def _pcm16_wav(seconds: float = 0.5, amplitude: int = 12000, rate: int = 24000) -> bytes:
    import io
    import math

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(
            b"".join(
                int(amplitude * math.sin(2 * math.pi * 40 * i / rate)).to_bytes(2, "little", signed=True)
                for i in range(int(rate * seconds))
            )
        )
    return buf.getvalue()


class _FakeVoiceServer:
    """A minimal stand-in for voice-server/voice_server.py on a free localhost port."""

    def __init__(self, audio: bytes = b"", healthy: bool = True) -> None:
        self.requests: list[dict] = []
        self.audio = audio or _pcm16_wav()
        self.healthy = healthy
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def do_GET(self) -> None:
                if self.path != "/health":
                    self.send_error(404)
                    return
                body = b'{"ok": true}' if outer.healthy else b'{"ok": false}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path != "/synthesize":
                    self.send_error(404)
                    return
                length = int(self.headers["Content-Length"])
                outer.requests.append(json.loads(self.rfile.read(length)))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(outer.audio)))
                self.end_headers()
                self.wfile.write(outer.audio)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _FakeVoiceServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _closed_port() -> int:
    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = probe.server_address[1]
    probe.server_close()
    return port


def _wait_until(cond, timeout: float = 10.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def test_maggie_is_a_preferences_voice_option() -> None:
    assert ("Maggie — Ireland female (local)", "local:maggie") in TTS_VOICES
    ids = [voice_id for _label, voice_id in TTS_VOICES]
    assert ids.count("local:maggie") == 1


def test_default_voice_unchanged_by_maggie() -> None:
    assert Settings().tts_voice == "en-US-AriaNeural"


def test_voice_id_helpers() -> None:
    assert is_local_voice("local:maggie") and not is_local_voice("en-IE-EmilyNeural")
    assert local_voice_name("local:maggie") == "maggie"
    assert local_voice_name("local:") == "maggie"
    assert espeak_voice("local:maggie") == "en-gb+f3"


def test_prepare_fetches_the_local_voice_from_the_server(monkeypatch, tmp_path) -> None:
    with _FakeVoiceServer() as fake:
        monkeypatch.setenv("VOXA_VOICE_SERVER", fake.url)
        service = SpeechService()
        item = service.prepare("Hello Maggie", 180, "local:maggie")
        assert item.ready.wait(10)
        assert item.error == ""
        assert item.path.endswith(".wav")
        assert Path(item.path).read_bytes()[:4] == b"RIFF"
        assert fake.requests == [{"text": "Hello Maggie", "voice": "maggie"}]
        on_ready_seen = []

        item2 = service.prepare("again", 180, "local:maggie", on_ready=on_ready_seen.append)
        assert item2.ready.wait(10)
        assert on_ready_seen and on_ready_seen[0] is item2


def test_prepare_falls_back_to_edge_tts_when_the_server_is_down(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VOXA_VOICE_SERVER", f"http://127.0.0.1:{_closed_port()}")
    voices_used: list[str] = []

    async def fake_fetch(self, text, rate, voice, should_stop):
        voices_used.append(voice)
        path = tmp_path / "edge.mp3"
        path.write_bytes(b"mp3-ish")
        return str(path), []

    monkeypatch.setattr(SpeechService, "_fetch_to_file", fake_fetch)
    service = SpeechService()
    item = service.prepare("hello", 180, "local:maggie")
    assert item.ready.wait(10)
    assert item.error == ""
    assert voices_used == [speech_mod.LOCAL_VOICE_EDGE_FALLBACK]
    assert item.voice == speech_mod.LOCAL_VOICE_EDGE_FALLBACK


def test_speak_uses_the_server_then_falls_back_when_it_is_down(monkeypatch) -> None:
    with _FakeVoiceServer() as fake:
        monkeypatch.setenv("VOXA_VOICE_SERVER", fake.url)
        played: list[str] = []
        monkeypatch.setattr(speech_mod, "_ui_once", lambda cb, *args: played.append((cb, args)))
        service = SpeechService()
        service.speak("hi", 180, "local:maggie", on_started=lambda: None, on_done=lambda: None, on_error=lambda e: None)
        assert _wait_until(lambda: bool(played))
        play_cb, play_args = played[0]
        assert play_cb == service._play_file
        assert Path(play_args[0]).read_bytes()[:4] == b"RIFF"
        assert fake.requests[-1] == {"text": "hi", "voice": "maggie"}

    # Server down: the Edge TTS chain takes over with the fallback voice (then eSpeak NG inside it).
    monkeypatch.setenv("VOXA_VOICE_SERVER", f"http://127.0.0.1:{_closed_port()}")
    streamed: list[tuple[str, str]] = []
    service2 = SpeechService()
    monkeypatch.setattr(
        service2,
        "_start_natural_stream",
        lambda text, rate, voice, cancel_event: streamed.append((text, voice)),
    )
    service2.speak("hi", 180, "local:maggie", on_started=lambda: None, on_done=lambda: None, on_error=lambda e: None)
    assert _wait_until(lambda: bool(streamed))
    assert streamed == [("hi", speech_mod.LOCAL_VOICE_EDGE_FALLBACK)]

    # Edge TTS unavailable too: the offline ladder (eSpeak NG) is entered.
    fallbacks: list[str] = []
    service3 = SpeechService()
    monkeypatch.setattr(
        service3,
        "_start_fallback_worker",
        lambda text, rate, cancel_event, natural_error: fallbacks.append(natural_error),
    )
    monkeypatch.setattr(speech_mod, "edge_tts", None)
    service3.speak("hi", 180, "local:maggie", on_started=lambda: None, on_done=lambda: None, on_error=lambda e: None)
    assert _wait_until(lambda: bool(fallbacks))
    assert fallbacks == ["the local voice server is down"]


def test_voice_server_healthy_tracks_health_endpoint() -> None:
    with _FakeVoiceServer() as fake:
        speech_mod.voice_server_url.cache_clear() if hasattr(speech_mod.voice_server_url, "cache_clear") else None
        import os

        old = os.environ.get("VOXA_VOICE_SERVER")
        os.environ["VOXA_VOICE_SERVER"] = fake.url
        try:
            assert speech_mod.voice_server_healthy(timeout=1.0)
            fake.healthy = False
            assert not speech_mod.voice_server_healthy(timeout=1.0)
        finally:
            if old is None:
                del os.environ["VOXA_VOICE_SERVER"]
            else:
                os.environ["VOXA_VOICE_SERVER"] = old


def _load_voice_server():
    path = ROOT / "voice-server" / "voice_server.py"
    spec = importlib.util.spec_from_file_location("voice_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_voice_server_contract_without_a_model(tmp_path) -> None:
    module = _load_voice_server()

    class FakeEngine:
        device = "cpu"
        # The real Engines always carries these (task vspeed2r): /health reports them.
        model_ready = False
        last_load_ms = None
        last_first_chunk_ms = None

        def voices(self):
            return ["maggie"]

        def synthesize(self, text, voice):
            assert voice == "maggie"
            return _pcm16_wav(seconds=0.2)

    module.Handler.engine = FakeEngine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        import urllib.request

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read())
        assert health["ok"] is True and health["voices"] == ["maggie"] and health["device"] == "cpu"
        # task vspeed2r: the model's own state travels with the health answer.
        assert health["model_ready"] is False and health["model_load_ms"] is None
        assert health["first_inference_ms"] is None

        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/synthesize",
            data=json.dumps({"text": "Morning", "voice": "maggie"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as resp:
            audio = resp.read()
        assert audio[:4] == b"RIFF"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/synthesize",
                    data=json.dumps({"text": "", "voice": "maggie"}).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=5,
            )
    finally:
        server.shutdown()
        server.server_close()
        module.Handler.engine = None


def test_voice_server_device_choice(monkeypatch) -> None:
    module = _load_voice_server()
    monkeypatch.setattr(module, "cuda_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(module, "cuda_free_gb", lambda: 11.2)
    assert module.pick_device("auto") == "cuda"
    monkeypatch.setattr(module, "cuda_free_gb", lambda: 3.9)
    # vx19: the floor is 2 GB, not 4 - a CUDA build that boots is worth using even
    # when the cards are tight (the server only ever takes what it can).
    assert module.pick_device("auto") == "cuda"
    monkeypatch.setattr(module, "cuda_free_gb", lambda: 1.5)
    assert module.pick_device("auto") == "cpu"
    monkeypatch.setattr(module, "cuda_free_gb", lambda: None)
    assert module.pick_device("auto") == "cpu"
    # vx19: the provider lie - an onnxruntime build without CUDA support never
    # gets a cuda device, however much VRAM is free.
    monkeypatch.setattr(module, "cuda_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(module, "cuda_free_gb", lambda: 11.2)
    assert module.pick_device("auto") == "cpu"
    assert module.pick_device("cpu") == "cpu"
    assert module.pick_device("cuda") == "cuda"


def test_window_starts_the_installed_voice_server(monkeypatch, tmp_path) -> None:
    from voxa import speech

    launcher = tmp_path / "run-voice-server.sh"
    launcher.write_text("#!/bin/sh\nexit 0\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("VOXA_VOICE_SERVER_BIN", str(launcher))
    assert speech.voice_server_command() == [str(launcher)]

    monkeypatch.delenv("VOXA_VOICE_SERVER_BIN", raising=False)
    monkeypatch.setattr(speech, "voice_server_healthy", lambda timeout=0.5: False)
    monkeypatch.setattr(speech, "voice_server_command", lambda: None)
    # Nothing installed under this HOME: no launcher to supervise, and speech stays
    # on its fallbacks. vx19: the one-attempt _VOICE_SERVER_ATTEMPTED flag is gone -
    # the supervisor simply has nothing to start, so it is not active.
    assert speech.ensure_local_voice_server("local:maggie") == "local:maggie"
    assert not speech.default_supervisor().active()


def test_design_maggie_writes_provenance_json(tmp_path) -> None:
    import numpy as np

    import tools.design_maggie as dm

    assert len(dm.CANDIDATES) >= 6
    for description, _seed in dm.CANDIDATES:
        assert "adult" in description and "sexy" in description and "warm" in description.lower()
        assert 21 <= min(int(n) for n in __import__("re").findall(r"\d{2}", description)[:1]) <= 26

    segments = [
        {"audio": np.zeros(dm.TARGET_SR // 2, dtype=np.float32), "text": "one", "seed": 11},
        {"audio": np.linspace(-0.5, 0.5, dm.TARGET_SR // 2).astype(np.float32), "text": "two", "seed": 12},
    ]
    wav_path = dm.write_candidate(tmp_path, 1, segments, dm.CANDIDATES[0][0], dm.CANDIDATES[0][1])
    assert wav_path.name == "maggie-1.wav"
    with wave.open(str(wav_path)) as handle:
        assert handle.getframerate() == 24000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert 0.9 <= handle.getnframes() / 24000 <= 1.1
    meta = json.loads((tmp_path / "maggie-1.json").read_text())
    assert meta["model"] == dm.MODEL_ID
    assert meta["seed"] == dm.CANDIDATES[0][1]
    assert meta["description"] == dm.CANDIDATES[0][0]
    assert meta["prompt_text"] == dm.MONOLOGUE
    assert "Apache" in meta["licences"] and "MIT" in meta["licences"]
    assert meta["designed_not_cloned"] is True
    assert [s["seed"] for s in meta["segments"]] == [11, 12]


def test_maggie_clip_provenance_ships_with_the_voice_server() -> None:
    meta_path = ROOT / "voice-server" / "voices" / "maggie.json"
    clip_path = ROOT / "voice-server" / "voices" / "maggie.wav"
    meta = json.loads(meta_path.read_text())
    assert clip_path.is_file()
    with wave.open(str(clip_path)) as handle:
        seconds = handle.getnframes() / handle.getframerate()
        assert handle.getframerate() == 24000 and handle.getnchannels() == 1
        assert 10.0 <= seconds <= 20.0
    assert meta["engine"] == "kokoro"
    assert meta["model"] == "onnx-community/Kokoro-82M-v1.0-ONNX"
    assert meta["blend"] == {"bf_emma": 0.34, "bf_isabella": 0.33, "bf_lily": 0.33}  # rhY picked it by ear, 2026-12-04
    assert "adult" in meta["description"] and meta["designed_not_cloned"] is True
    assert meta["screen"]["pass"] is True


def test_descriptions_file_follows_rhys_rules() -> None:
    text = (ROOT / "voice-server" / "voices" / "DESCRIPTIONS.md").read_text()
    rows = [line for line in text.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) >= 23  # the whole roster plus Maggie
    import re

    for row in rows[1:]:
        assert "adult" in row and "sexy" in row and "friendly" in row or "warm" in row
        assert re.search(r"\b(2[1-6])\s*-\s*(2[1-6])\b", row), row
