#!/usr/bin/env python3
"""End-of-speech -> first spoken word, per stage (crhy/voxa#69, task vs01).

Feeds the ten fixed synthetic utterances in tests/fixtures/latency through the
production stages an utterance really walks through, with no microphone, no
speakers and no network for the audio legs:

  endpoint        the live pause rules (voxa/dictation.py SpeechSegmenter with
                  the settings defaults) decide when the turn ends; we replay
                  the clip chunk-by-chunk at live pace and measure from the
                  last voiced sample to the segment being released
  transcription   the configured prompt model (WhisperService, whisper_model
                  default "base") over the released segment
  reply           intents.route -> read-only local tool handler, or the
                  small brain (OllamaClient, spaced:0.8b, the shipped default
                  brain) streamed through SentenceFeeder until the first
                  complete clause can be spoken
  first TTS audio the SpeechService offline fallback engine (espeak-ng)
                  produces the first audio bytes for that clause

Prints the median of every stage and `first_audio_median_ms: N` (end of the
last voiced sample to the first byte of TTS audio). Run it from the checkout
with the app venv, e.g.

    /Voxa/.venv/bin/python tools/latency_breakdown.py

Machine notes: the whisper models load through the production device probe
(auto: CUDA when the card has room, cpu/int8 otherwise - cpu/int8 here), so
the pass timings match what the app actually pays. The reply brain is the
shipped default brain served by a local Ollama. Nothing here touches the
microphone or the speakers.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "tests" / "fixtures" / "latency"

SR = 16000
FRAME_S = 0.02

# The reply system prompt is the one window.py puts in front of a free reply
# (CONVERSATION_SYSTEM_PROMPT there; kept as a constant here so the tool never
# imports the GTK window).
CONVERSATION_SYSTEM_PROMPT = (
    "You are Voxa, a hands-free voice assistant on the user's desktop. Keep "
    "answers short and conversational — one or two sentences — since they are spoken aloud. "
    "Answer only from what you actually know; if you are not sure, say so plainly rather than "
    "guessing or inventing a confident-sounding fact. "
    "You cannot perform actions in this reply: never say you opened, closed, sent, played, "
    "saved, deleted, booked or changed anything. If the user asked for an action you cannot "
    "perform, say you could not do it and suggest how to phrase it as a direct command. "
    "Never use emoji or Markdown in a spoken reply."
)

# The shipped default brain, served by the local Ollama (same endpoint and
# options as the app's ollama backend: think:false, temperature 0.2).
DEFAULT_OLLAMA_MODEL = "spaced:0.8b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def load_fixture(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        assert wav.getnchannels() == 1 and wav.getframerate() == SR and wav.getsampwidth() == 2, (
            f"{path.name}: expected 16 kHz mono s16le"
        )
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return frames.astype(np.float64) / 32768.0


def rms_level(chunk: np.ndarray) -> float:
    """The level SpeechSegmenter sees: int16 RMS, the units voice_threshold uses."""
    return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)) * 32768.0)


class Timings:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self.first_audio_ms: float | None = None


def run_pipeline(samples: np.ndarray, text: str, services: dict, settings,
                 pause_transcribe: bool = True) -> Timings:
    """One utterance through endpoint -> transcription -> reply -> first TTS audio.

    ``pause_transcribe`` mirrors the fixed production ConversationController, which
    hands the pending segment to the prompt model while the pause waits (issue #69);
    ``False`` reproduces the pre-fix flow for the baseline run.
    """
    from voxa.dictation import SpeechSegmenter
    from voxa.endpoint import EndpointPolicy, is_complete
    from voxa.speakstream import SentenceFeeder

    tiny = services["wake_whisper"]
    base = services["whisper"]

    frame_n = int(SR * FRAME_S)
    frames = [samples[i:i + frame_n] for i in range(0, len(samples), frame_n)]

    early_text: dict[str, str] = {}

    def early_check(segment: bytes) -> bool:
        heard = tiny.transcribe(segment, settings.language, "Voxa.")
        if is_complete(heard, settings.wake_word):
            early_text["text"] = heard
            return True
        return False

    # The fixed production path: one prompt-model pass over the pending audio per
    # pause, keyed by the exact bytes, reused only when the turn ends on them
    # (conversation.py _pause_transcribe / _take_pause_transcription).
    pause_entries: dict[bytes, dict] = {}

    def pause_hook(segment: bytes) -> None:
        entry = {"event": threading.Event(), "text": None}
        pause_entries[segment] = entry

        def run() -> None:
            try:
                txt = base.transcribe(segment, settings.language)
            except Exception:
                txt = ""
            entry["text"] = txt
            entry["event"].set()

        threading.Thread(target=run, name="pause-transcription", daemon=True).start()

    segmenter = SpeechSegmenter(
        threshold=settings.voice_threshold,
        silence_seconds=settings.silence_ms / 1000.0,
        max_segment_seconds=settings.max_segment_seconds,
        early_silence_seconds=settings.early_silence_ms / 1000.0,
        early_check=early_check,
        endpoint_probe=None,
        endpoint_policy=EndpointPolicy(settings.endpoint_patience),
        pause_transcribe=pause_hook if pause_transcribe else None,
    )

    timings = Timings()
    t0 = time.monotonic()
    segment: bytes | None = None
    last_voiced_pos = 0.0

    def feed(chunk: np.ndarray, at: float) -> bytes | None:
        nonlocal last_voiced_pos
        level = rms_level(chunk)
        pcm = (chunk * 32768.0).astype("<i2").tobytes()
        return segmenter.step(pcm, level, at)

    i = 0
    deadline = len(frames) + int(5.0 / FRAME_S)
    while i < deadline:
        at = t0 + i * FRAME_S
        now = time.monotonic()
        if now < at:
            time.sleep(at - now)
        if i < len(frames):
            chunk = frames[i]
            if rms_level(chunk) >= settings.voice_threshold:
                last_voiced_pos = (i + 1) * FRAME_S
            segment = feed(chunk, at)
        else:
            segment = feed(np.zeros(frame_n), at)
        if segment is not None:
            break
        i += 1
    if segment is None:
        raise RuntimeError(f"no segment released for {text!r}")
    speech_end = t0 + last_voiced_pos
    timings.stages["endpoint_ms"] = (time.monotonic() - speech_end) * 1000.0

    # -- transcription: the production text flow over the released segment. A
    # routed command ends at the early pause on the tiny-model text, which _run
    # reuses (early_final_pass False) - no post-endpoint pass at all. A free-form
    # turn reuses the pause pass over the exact bytes if one finished (fixed
    # flow), and only otherwise runs the prompt model after the endpoint.
    t1 = time.monotonic()
    heard = None
    if not settings.early_final_pass and early_text.get("text") is not None:
        heard = early_text["text"]
    else:
        from voxa.dictation import TRAILING_PAD_SECONDS
        cap = int((settings.silence_ms / 1000.0
                   - max(settings.early_silence_ms / 1000.0, TRAILING_PAD_SECONDS) + 0.1) * 32000)
        best: bytes | None = None
        for key in pause_entries:
            if segment.startswith(key) and 0 <= len(segment) - len(key) <= cap \
                    and (best is None or len(key) > len(best)):
                best = key
        if best is not None:
            entry = pause_entries.pop(best)
            entry["event"].wait()
            heard = entry["text"] or None
        pause_entries.clear()
        if heard is None:
            heard = base.transcribe(segment, settings.language)
    timings.stages["transcribe_ms"] = (time.monotonic() - t1) * 1000.0

    # -- reply: route, or the small brain streamed until the first clause
    from voxa.agent.intents import route

    t2 = time.monotonic()
    call = route(heard)
    if call is not None:
        from voxa.agent.policy import RiskLevel
        from voxa.agent.tools import default_registry

        registry = default_registry()
        tool = registry.get(call.tool)
        if tool.risk != RiskLevel.READ_ONLY:
            raise RuntimeError(f"fixture {text!r} routed to non-read-only tool {call.tool}")
        result = registry.call(call.tool, call.args)
        reply_first = result.speech
    else:
        from voxa.ollama import OllamaClient

        feeder = SentenceFeeder()
        clauses: list[str] = []
        client = services["ollama"]
        cancel = threading.Event()

        def on_chunk(chunk: str) -> None:
            if clauses:
                return
            clauses.extend(feeder.feed(chunk))
            if clauses:
                cancel.set()

        client.generate_stream(
            model=services["ollama_model"],
            prompt=heard,
            cancel_event=cancel,
            on_chunk=on_chunk,
            messages=[
                {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
                {"role": "user", "content": heard},
            ],
        )
        if not clauses:
            clauses = list(feeder.finish()) or [""]
        reply_first = clauses[0]
    timings.stages["reply_ms"] = (time.monotonic() - t2) * 1000.0

    # -- first TTS audio: the SpeechService offline fallback engine (espeak-ng)
    from voxa.speech import espeak_voice

    t3 = time.monotonic()
    proc = subprocess.Popen(
        ["espeak-ng", "--stdout", "-v", espeak_voice(settings.tts_voice),
         "-s", str(settings.tts_rate), reply_first],
        stdout=subprocess.PIPE,
    )
    first_audio = proc.stdout.read(4096)
    proc.kill()
    proc.wait()
    if not first_audio:
        raise RuntimeError(f"espeak-ng produced no audio for {reply_first!r}")
    timings.stages["tts_ms"] = (time.monotonic() - t3) * 1000.0
    timings.first_audio_ms = (time.monotonic() - speech_end) * 1000.0
    timings.stages["heard"] = heard  # type: ignore[assignment]
    return timings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=1, help="repeat every utterance N times")
    parser.add_argument("--json", type=Path, help="also write the raw samples here")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--quiet-machine", action="store_true",
                        help="refuse to run when the load average is 3 or higher")
    parser.add_argument("--pause-transcribe", choices=("on", "off"), default="on",
                        help="'off' reproduces the pre-fix flow, for the baseline run")
    args = parser.parse_args()

    os.environ.setdefault("VOXA_DEVICE", os.environ.get("VOICE2TEXT_DEVICE", "auto"))

    if args.quiet_machine:
        load = float(Path("/proc/loadavg").read_text().split()[0])
        if load >= 3.0:
            print(f"load average {load} >= 3; use a quiet machine (docs note why)", file=sys.stderr)
            return 2

    from voxa.config import Settings
    from voxa.transcription import WhisperService

    settings = Settings()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))

    def wait_ready(service: WhisperService, name: str) -> None:
        done = threading.Event()
        error: list[str] = []

        def ok(_model: str, backend: str) -> None:
            service_backend[0] = backend
            done.set()

        def fail(err: str) -> None:
            error.append(err)
            done.set()

        service_backend: list = [""]
        service.load_async(name, ok, fail)
        if not done.wait(300) or error:
            raise RuntimeError(f"whisper {name}: {error or 'load timed out'}")
        print(f"whisper {name}: {service_backend[0]}", file=sys.stderr)

    wake = WhisperService()
    base = WhisperService()
    wait_ready(wake, "tiny")
    wait_ready(base, settings.whisper_model)

    from voxa.ollama import OllamaClient

    services = {
        "wake_whisper": wake,
        "whisper": base,
        "ollama": OllamaClient(args.ollama_url),
        "ollama_model": args.ollama_model,
    }

    # Warm the reply brain once so the run measures the warm path (the app keeps
    # its brain loaded), not the first load.
    warm = threading.Event()
    services["ollama"].generate_stream(
        model=args.ollama_model, prompt="Reply with the single word warm.",
        cancel_event=warm, on_chunk=lambda chunk: None,
        messages=[{"role": "system", "content": "Reply with one word."},
                  {"role": "user", "content": "Reply with the single word warm."}],
    )

    stages = ("endpoint_ms", "transcribe_ms", "reply_ms", "tts_ms")
    samples: list[dict] = []
    for rep in range(args.reps):
        for item in manifest:
            path = FIXTURES / item["file"]
            samples_ = run_pipeline(load_fixture(path), item["text"], services, settings,
                                    pause_transcribe=args.pause_transcribe == "on")
            row = {"fixture": item["file"], "text": item["text"], "rep": rep,
                   "heard": samples_.stages["heard"],
                   **{k: round(v, 1) for k, v in samples_.stages.items() if k != "heard"},
                   "first_audio_ms": round(samples_.first_audio_ms or 0.0, 1)}
            samples.append(row)
            print(f"{item['file']}: " + " ".join(
                f"{k}={row[k]:.0f}" for k in (*stages, "first_audio_ms")))
    print()
    for stage in stages:
        print(f"{stage}_median: {statistics.median(s[stage] for s in samples):.0f}")
    first_med = statistics.median(s["first_audio_ms"] for s in samples)
    print(f"first_audio_median_ms: {first_med:.0f}")
    if args.json:
        args.json.write_text(json.dumps(samples, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
