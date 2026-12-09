#!/usr/bin/env python3
"""Voxa Maggie voice server: a fully local, designed voice over HTTP.

Runs Chatterbox (MIT code and weights) zero-shot from a DESIGNED reference clip
(voices/<name>.wav, made by tools/design_maggie.py — never a real person's
recording), so Voxa can speak as Maggie without Microsoft, the network or Strata.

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


class Engine:
    """Chatterbox plus one cached reference clip per voice name."""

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

    def voices(self) -> list[str]:
        if not self.voices_dir.is_dir():
            return []
        return sorted(p.stem for p in self.voices_dir.glob("*.wav"))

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


class Handler(BaseHTTPRequestHandler):
    engine: Engine = None  # set on the class before serve_forever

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
    LOGGER.info("loading Chatterbox on %s (free VRAM: %s GB)", device, cuda_free_gb())
    started = time.monotonic()
    Handler.engine = Engine(device, Path(args.voices), watermark=not args.no_watermark)
    LOGGER.info("Chatterbox ready in %.1f s on %s", time.monotonic() - started, device)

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
