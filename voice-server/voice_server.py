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
  POST /synthesize_stream -> same request; replies one JSON meta line ({"rate":
    24000, "channels": 1, "bits": 16}) then raw s16le PCM, FLUSHED AS EACH CLAUSE
    IS SYNTHESIZED - the client hears the first words before the sentence ends.

Device: --device auto|cuda|cpu; auto picks cuda only when onnxruntime really has
a CUDAExecutionProvider AND any card has at least 2 GB free (vx19: a CUDA build
that cannot start is worse than CPU; the old 4 GB floor only existed because
"cuda" was assumed to be there), otherwise cpu.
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

MIN_CUDA_FREE_GB = 2.0
MAX_BODY_BYTES = 64 * 1024
# vx28: phonemes per synthesis batch on the streamed path. kokoro_onnx packs a
# reply into batches of up to 510 phonemes, so a chat-length reply is ONE batch
# and the first chunk waits for the whole reply's inference (measured: text ->
# first audio p50 765 ms on CPU). Capping the batch at a clause keeps the first
# chunk's inference inside the latency budget on both devices; the library's
# balanced splitting still cuts at punctuation and re-adds the pauses, so the
# voice blend and the sound are unchanged.
STREAM_BATCH_PHONEMES = int(os.environ.get("VOXA_STREAM_BATCH_PHONEMES", "48"))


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


def cuda_providers() -> list[str]:
    """What onnxruntime can actually run (vx19: the installed build may be CPU-only)."""
    try:
        import onnxruntime
    except ImportError:
        return []
    return list(onnxruntime.get_available_providers())


def pick_device(requested: str) -> str:
    if requested in ("cuda", "cpu"):
        return requested
    if "CUDAExecutionProvider" not in cuda_providers():
        return "cpu"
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

    def synthesize_stream(self, text: str, voice: str, emit) -> None:
        # vx19: Chatterbox renders the whole sentence at once; still hand it over
        # the stream channel as one raw PCM chunk so the client path is uniform.
        import wave
        from io import BytesIO

        with wave.open(BytesIO(self.synthesize(text, voice))) as handle:
            emit(handle.readframes(handle.getnframes()), handle.getframerate())


class KokoroEngine:
    """vx16b runtime: Kokoro-82M (Apache-2.0) speaks as a VOICE BLEND — a weighted
    mean of female style embeddings (no reference clip, no Chatterbox). The blend
    lives in the voice's provenance JSON; the embedding file is the merged
    voices npz (VOXA_KOKORO_VOICES), the model graph VOXA_KOKORO_MODEL. Stays
    real-time on CPU (vx16b measured RTF ~0.2), which is why the server serves a
    Kokoro-blend Maggie without Chatterbox at all."""

    def __init__(self, voices_dir: Path, voice: str, meta: dict, device: str = "cpu") -> None:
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
        # kokoro_onnx picks its execution provider from ONNX_PROVIDER (or, when
        # that is unset, from whatever accelerated runtime happens to be
        # installed). Tie it to the device THIS server picked: --device cpu must
        # never ride a busy GPU, and --device cuda must not fall into the
        # TensorRT plugin search when only the CUDA runtime is installed. The
        # variable is only read while the session is built, so it is restored.
        old_provider = os.environ.get("ONNX_PROVIDER")
        if device == "cuda" and "CUDAExecutionProvider" in cuda_providers():
            os.environ["ONNX_PROVIDER"] = "CUDAExecutionProvider"
        else:
            os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
        try:
            self.kokoro = self._kokoro_class()(self.model_path, voices_bin)
        finally:
            if old_provider is None:
                os.environ.pop("ONNX_PROVIDER", None)
            else:
                os.environ["ONNX_PROVIDER"] = old_provider
        self.speed = float(meta.get("speed", 1.0))
        self.lang = str(meta.get("lang", "en-us"))
        self.device = device
        self.sr = 24_000

    @staticmethod
    def _kokoro_class():
        import kokoro_onnx
        from kokoro_onnx import split_phonemes

        class _ClauseBatchKokoro(kokoro_onnx.Kokoro):
            """vx28: the library packs a whole reply into one batch of up to 510
            phonemes, so the first streamed chunk waits for the entire reply's
            inference. Cap the batch at a clause (STREAM_BATCH_PHONEMES): the
            first chunk is a few words, the rest streams behind it while it
            plays. Balanced splitting still cuts at punctuation and the pauses
            are re-added, so the voice blend and the sound are unchanged."""

            def _split_phonemes(self, phonemes: str) -> list[str]:
                return split_phonemes(phonemes, STREAM_BATCH_PHONEMES)

        return _ClauseBatchKokoro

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

    def synthesize_stream(self, text: str, voice: str, emit) -> None:
        """vx19: kokoro_onnx renders clause by clause; hand each one over the moment
        it exists (the async generator runs here, in the request's own thread)."""
        import asyncio

        async def _drive() -> None:
            async for audio, sr in self.kokoro.create_stream(
                text, voice=self.style, speed=self.speed, lang=self.lang
            ):
                emit((audio * 32767).astype("int16").tobytes(), sr)

        asyncio.run(_drive())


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
        # Task vspeed2r: model ready / first inference, measured here where the model
        # actually loads and speaks - not merely the process up/down the supervisor sees.
        self.model_ready = False
        self.last_load_ms: float | None = None
        self.last_first_chunk_ms: float | None = None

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
        return self._engine_for(voice).synthesize(text, voice)

    def synthesize_stream(self, text: str, voice: str, emit) -> None:
        """vx19: speak into ``emit(pcm_bytes, rate)`` as the sentence renders, so the
        first clause is audible while the rest is still being synthesized. Chatterbox
        has no clause stream: its whole WAV is decoded and emitted as one chunk."""
        self._engine_for(voice).synthesize_stream(text, voice, emit)

    def _engine_for(self, voice: str):
        meta = self.meta(voice)
        if meta.get("engine") == "kokoro":
            key = f"kokoro:{voice}"
            with self._lock:
                engine = self._cache.get(key)
                if engine is None:
                    load_started = time.monotonic()
                    engine = self._kokoro_engine(voice, meta)
                    self._cache[key] = engine
                    self._record_load(load_started)
        elif (self.voices_dir / f"{voice}.wav").is_file():
            with self._lock:
                engine = self._cache.get("chatterbox")
                if engine is None:
                    load_started = time.monotonic()
                    engine = ChatterboxEngine(self.device, self.voices_dir, self.watermark)
                    self._cache["chatterbox"] = engine
                    self._record_load(load_started)
        else:
            raise VoiceError(f"no designed clip for voice {voice!r}")
        return engine

    def _record_load(self, started: float) -> None:
        """The model is ready and the cold load took this long (task vspeed2r, /health)."""
        self.last_load_ms = (time.monotonic() - started) * 1000.0
        self.model_ready = True

    def _kokoro_engine(self, voice: str, meta: dict):
        return KokoroEngine(self.voices_dir, voice, meta, self.device)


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
        # Task vspeed2r: the model's own ready/load/first-inference state travels with
        # the health answer, so the client's stage journal can record it per turn.
        body = json.dumps({
            "ok": True,
            "device": self.engine.device,
            "voices": self.engine.voices(),
            "model_ready": bool(self.engine.model_ready),
            "model_load_ms": (int(self.engine.last_load_ms)
                              if self.engine.last_load_ms is not None else None),
            "first_inference_ms": (int(self.engine.last_first_chunk_ms)
                                   if self.engine.last_first_chunk_ms is not None else None),
        }).encode()
        self._send(200, body, "application/json")

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?")[0]
        if path not in ("/synthesize", "/synthesize_stream"):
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
        if path == "/synthesize_stream":  # vx19: streamed, clause by clause
            self._stream_speech(text, voice)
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

    def _stream_speech(self, text: str, voice: str) -> None:
        """vx19: one JSON meta line ({"rate","channels","bits":16}) then raw s16le PCM,
        flushed per clause; the connection closing frames the end (HTTP/1.0)."""
        started = threading.Event()
        # vx28: where the words-to-sound time goes is only arguable with numbers;
        # the first chunk's delay (phonemising + the first model pass) is logged.
        requested_at = time.monotonic()

        def emit(pcm: bytes, rate: int) -> None:
            if not started.is_set():
                started.set()
                # Task vspeed2r: the first inference - request to the model's first
                # audio - measured where the model runs, reported by /health.
                self.engine.last_first_chunk_ms = (time.monotonic() - requested_at) * 1000.0
                LOGGER.info(
                    "stream-tts first chunk %.0f ms after the request (%d chars, device %s)",
                    self.engine.last_first_chunk_ms, len(text), self.engine.device,
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(json.dumps({"rate": rate, "channels": 1, "bits": 16}).encode() + b"\n")
            self.wfile.write(pcm)
            self.wfile.flush()

        self.close_connection = True
        try:
            self.engine.synthesize_stream(text, voice, emit)
        except (VoiceError, OSError) as exc:
            if not started.is_set():
                code = 404 if isinstance(exc, VoiceError) else 500
                self._send(code, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            LOGGER.info("streamed speech ended early: %s", exc)
        except Exception as exc:  # noqa: BLE001 - synthesis boundary
            LOGGER.exception("streaming synthesis failed")
            if not started.is_set():
                self._send(500, json.dumps({"error": f"synthesis failed: {exc}"}).encode(), "application/json")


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
    LOGGER.info(
        "device=%s (onnxruntime providers: %s; free VRAM %s GB)",
        device,
        ", ".join(cuda_providers()) or "none",
        cuda_free_gb(),
    )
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
