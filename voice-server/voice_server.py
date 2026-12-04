#!/usr/bin/env python3
"""Voxa Maggie voice server: a fully local, designed voice over HTTP.

Two runtimes, chosen by the voice's provenance JSON (voices/<name>.json):
  * Chatterbox (MIT code and weights) zero-shot from a DESIGNED reference clip
    (voices/<name>.wav, made by tools/design_maggie.py or tools/maggie_parler_large.py
    — never a real person's recording);
  * Kokoro-82M (vx16b): "engine": "kokoro" + "blend" weights speak as a new female
    voice made of weighted female style embeddings — no reference clip, no
    Chatterbox, real-time on CPU (VOXA_KOKORO_MODEL / VOXA_KOKORO_VOICES point at
    the model graph and the merged voices npz).
Either way Voxa can speak as Maggie without Microsoft, the network or Strata.

HTTP on 127.0.0.1 only:
  GET  /health      -> {"ok": true, "device": "cpu|cuda", "voices": ["maggie", ...]}
  POST /synthesize  -> request JSON {"text": str, "voice": "maggie"}; replies WAV bytes.

Device: --device auto|cuda|cpu; auto picks cuda when any card has at least
4 GB free (rhY's floor for the target setup), otherwise cpu.
Watermark: Chatterbox stamps its inaudible Perth watermark by default; pass
--no-watermark so Voxa's speech chain hears exactly what it plays.

Never stop or restart Strata to get the GPU: this server only ever *takes* what
it can, and runs on the CPU when the cards are busy.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGGER = logging.getLogger("voxa-voice-server")

MIN_CUDA_FREE_GB = 4.0
MAX_BODY_BYTES = 64 * 1024


class VoiceError(RuntimeError):
    pass


def cuda_free_gb() -> float | None:
    """The most free VRAM on any NVIDIA card (GB); None without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        frees = [float(line) / 1024.0 for line in out.stdout.split() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return max(frees) if frees else None


def pick_device(requested: str) -> str:
    if requested in ("cuda", "cpu"):
        return requested
    free = cuda_free_gb()
    return "cuda" if free is not None and free >= MIN_CUDA_FREE_GB else "cpu"


class ChatterboxEngine:
    """vx16 runtime: Chatterbox zero-shot clones a DESIGNED reference clip."""

    def __init__(self, device: str, voices_dir: Path, watermark: bool) -> None:
        import torch
        from chatterbox.tts import ChatterboxTTS

        self.torch = torch
        self.device = device
        self.watermark = watermark
        self.voices_dir = voices_dir
        self.model = ChatterboxTTS.from_pretrained(device=device)
        self.lock = threading.Lock()
        self.sr = int(self.model.sr)

    def synthesize(self, text: str, voice: str) -> bytes:
        ref = self.voices_dir / f"{voice}.wav"
        if not ref.is_file():
            raise VoiceError(f"no designed clip for voice {voice!r}")
        kwargs = {"audio_prompt_path": str(ref)}
        if self.watermark:
            try:
                import inspect

                if "watermarked" in inspect.signature(self.model.generate).parameters:
                    kwargs["watermarked"] = True
            except (TypeError, ValueError):  # pragma: no cover - old chatterbox
                pass
        with self.lock:
            wav = self.model.generate(text, **kwargs)
        out = BytesIO()
        import wave

        data = wav.squeeze().cpu()
        with wave.open(out, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self.sr)
            handle.writeframes((data.clamp(-1, 1) * 32767).to(self.torch.int16).numpy().tobytes())
        return out.getvalue()


class KokoroEngine:
    """vx16b runtime: Kokoro-82M (Apache-2.0) speaks as a VOICE BLEND — a weighted
    mean of female style embeddings (no reference clip, no Chatterbox). The blend
    lives in the voice's provenance JSON; the embedding file is the merged
    voices npz (VOXA_KOKORO_VOICES), the model graph VOXA_KOKORO_MODEL. Stays
    real-time on CPU (vx16b measured RTF ~0.2), which is why the server serves a
    Kokoro-blend Maggie without Chatterbox at all."""

    def __init__(self, voices_dir: Path, voice: str, meta: dict) -> None:
        import os

        import numpy as np

        weights = dict(meta.get("blend") or {})
        if not weights:
            raise VoiceError(f"kokoro voice {voice!r} names no blend")
        self.model_path = os.environ.get("VOXA_KOKORO_MODEL") or str(
            voices_dir.parent / "models" / "kokoro" / "model.onnx"
        )
        voices_bin = os.environ.get("VOXA_KOKORO_VOICES") or str(
            voices_dir.parent / "models" / "kokoro" / "voices.bin"
        )
        embeddings = np.load(voices_bin)
        try:
            parts = [np.asarray(embeddings[name], dtype=np.float32) for name in weights]
        except KeyError as exc:
            raise VoiceError(f"no Kokoro embedding for {exc}") from None
        total = float(sum(weights.values())) or 1.0
        style = parts[0] * (next(iter(weights.values())) / total)
        for (name, part) in zip(list(weights)[1:], parts[1:], strict=True):
            style = style + part * (weights[name] / total)
        self.style = style
        self.kokoro = self._kokoro_class()(self.model_path, voices_bin)
        self.speed = float(meta.get("speed", 1.0))
        self.lang = str(meta.get("lang", "en-us"))
        self.device = "cpu"
        self.sr = 24_000

    @staticmethod
    def _kokoro_class():
        import kokoro_onnx

        return kokoro_onnx.Kokoro

    def synthesize(self, text: str, voice: str) -> bytes:
        audio, sr = self.kokoro.create(text, voice=self.style, speed=self.speed, lang=self.lang)
        import wave
        from io import BytesIO

        out = BytesIO()
        with wave.open(out, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes((audio * 32767).astype("int16").tobytes())
        return out.getvalue()


class Engines:
    """The server's voice registry (the face the Handler talks to): each voice's
    provenance JSON picks the runtime — "engine": "kokoro" for a blend, otherwise
    Chatterbox zero-shot from voices/<voice>.wav. Engines load on first use."""

    def __init__(self, device: str, voices_dir: Path, watermark: bool) -> None:
        self.device = device
        self.voices_dir = voices_dir
        self.watermark = watermark
        self._cache: dict[str, object] = {}
        self._lock = threading.Lock()

    def voices(self) -> list[str]:
        if not self.voices_dir.is_dir():
            return []
        return sorted(p.stem for p in self.voices_dir.glob("*.wav"))

    def meta(self, voice: str) -> dict:
        meta_path = self.voices_dir / f"{voice}.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text())
                return loaded if isinstance(loaded, dict) else {}
            except (ValueError, OSError):
                return {}
        return {}

    def synthesize(self, text: str, voice: str) -> bytes:
        meta = self.meta(voice)
        if meta.get("engine") == "kokoro":
            key = f"kokoro:{voice}"
            with self._lock:
                engine = self._cache.get(key)
                if engine is None:
                    engine = self._kokoro_engine(voice, meta)
                    self._cache[key] = engine
        elif (self.voices_dir / f"{voice}.wav").is_file():
            with self._lock:
                engine = self._cache.get("chatterbox")
                if engine is None:
                    engine = ChatterboxEngine(self.device, self.voices_dir, self.watermark)
                    self._cache["chatterbox"] = engine
        else:
            raise VoiceError(f"no designed clip for voice {voice!r}")
        return engine.synthesize(text, voice)

    def _kokoro_engine(self, voice: str, meta: dict):
        return KokoroEngine(self.voices_dir, voice, meta)


class Handler(BaseHTTPRequestHandler):
    engine: Engines = None  # set on the class before serve_forever

    def log_message(self, fmt: str, *args) -> None:
        LOGGER.info("%s %s", self.address_string(), fmt % args)

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path.split("?")[0] != "/health":
            self._send(404, b'{"error": "not found"}', "application/json")
            return
        body = json.dumps(
            {"ok": True, "device": self.engine.device, "voices": self.engine.voices()}
        ).encode()
        self._send(200, body, "application/json")

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if self.path.split("?")[0] != "/synthesize":
            self._send(404, b'{"error": "not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("body too large or missing")
            request = json.loads(self.rfile.read(length))
            text = str(request["text"])
            voice = str(request.get("voice", "maggie"))
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        if not text.strip() or "/" in voice or voice != Path(voice).stem:
            self._send(400, b'{"error": "bad text or voice"}', "application/json")
            return
        try:
            wav = self.engine.synthesize(text, voice)
        except VoiceError as exc:
            self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        except Exception as exc:  # noqa: BLE001 - synthesis boundary
            LOGGER.exception("synthesis failed")
            self._send(500, json.dumps({"error": f"synthesis failed: {exc}"}).encode(), "application/json")
            return
        self._send(200, wav, "audio/wav")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Voxa local voice server (Chatterbox, designed clips)")
    parser.add_argument("--host", default="127.0.0.1", help="only 127.0.0.1 is supported")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--voices", default=str(HERE / "voices"), help="folder of designed <name>.wav clips")
    parser.add_argument("--no-watermark", action="store_true", help="skip Chatterbox's Perth watermark")
    args = parser.parse_args(argv)

    if args.host != "127.0.0.1":
        parser.error("the voice server only binds 127.0.0.1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s voice-server %(levelname)s: %(message)s")

    device = pick_device(args.device)
    os.environ.setdefault("HF_HOME", str(HERE / "models"))
    started = time.monotonic()
    Handler.engine = Engines(device, Path(args.voices), watermark=not args.no_watermark)
    LOGGER.info(
        "engines ready in %.1f s (Chatterbox on %s or Kokoro blends on cpu; both load on first use)",
        time.monotonic() - started,
        device,
    )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    LOGGER.info("voice server on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
