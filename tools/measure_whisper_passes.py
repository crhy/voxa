#!/usr/bin/env python3
"""Count the Whisper passes a prompt turn pays, and their wall time, on the
latency fixtures (issue #148, task vrel22 step 1).

Feeds the ten fixed utterances in tests/fixtures/latency through the production
ConversationController as a post-wake prompt turn (arm_prompt), with the shipped
default settings: the tiny wake model, the base prompt model, the default pause
rules, no VAD and no Smart Turn (both off in the shipped default config). A
recording proxy around each WhisperService attributes every transcribe call to
the stage that made it - early check, endpoint probe, pause pass, refine,
hintless retry or final pass - and times it, so the redundancy the issue
describes is measured here, not read off the code.

Per fixture it prints the endpoint wall time (last voiced sample to segment
release), the heard text against the manifest, and each stage's pass count and
wall time. Run it from the checkout with the app venv, e.g.

    /Voxa/.venv/bin/python tools/measure_whisper_passes.py

Optionally name the fixtures to measure:

    /Voxa/.venv/bin/python tools/measure_whisper_passes.py 01 03
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voxa.conversation import ConversationController  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "latency"

SR = 16000
FRAME_S = 0.02


def load_fixture(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        assert wav.getnchannels() == 1 and wav.getframerate() == SR and wav.getsampwidth() == 2, (
            f"{path.name}: expected 16 kHz mono s16le"
        )
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return frames.astype(np.float64) / 32768.0


def rms_level(chunk: np.ndarray) -> float:
    """The level the segmenter sees: int16 RMS, the units voice_threshold uses."""
    return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)) * 32768.0)


class Recorder:
    """Wraps a WhisperService: times every pass and attributes it to a stage."""

    def __init__(self, service, role: str) -> None:
        self._service = service
        self._role = role
        self.controller: MeasuredController | None = None
        self.calls: list[dict] = []

    def __getattr__(self, name):
        return getattr(self._service, name)

    def transcribe(self, pcm_s16le: bytes, language: str = "en", hint: str = "",
                   hotwords: str = "", mode: str = "command") -> str:
        t0 = time.perf_counter()
        text = self._service.transcribe(pcm_s16le, language, hint, hotwords, mode=mode)
        self.calls.append({"stage": self._attribute(), "role": self._role,
                           "seconds": len(pcm_s16le) / 32000.0,
                           "ms": (time.perf_counter() - t0) * 1000.0, "text": text})
        return text

    def _attribute(self) -> str:
        name = threading.current_thread().name
        if self._role == "wake":
            controller = self.controller
            return "endpoint_probe" if controller is not None and controller._in_probe else "early_check"
        if name == "pause-transcription":
            return "pause_pass"
        if name == "dictation-partial":
            return "dictation_partial"
        return self.controller._active_final_label if self.controller is not None else "final_pass"


class MeasuredController(ConversationController):
    """The production controller plus stage labels for the recorders."""

    _in_probe = False
    _in_refine = False
    _refine_seen = 0
    _active_final_label = "final_pass"

    def _endpoint_probe(self, segment: bytes):
        self._in_probe = True
        try:
            return super()._endpoint_probe(segment)
        finally:
            self._in_probe = False

    def _refine_wake_utterance(self, segment, wake_text, wake_remainder):
        self._in_refine = True
        self._refine_seen = 0
        try:
            return super()._refine_wake_utterance(segment, wake_text, wake_remainder)
        finally:
            self._in_refine = False

    def _transcribe(self, segment, whisper, hint="", hotwords=""):
        if self._in_refine:
            self._refine_seen += 1
            self._active_final_label = "refine" if self._refine_seen == 1 else "retry"
        else:
            self._active_final_label = "final_pass"
        try:
            return super()._transcribe(segment, whisper, hint=hint, hotwords=hotwords)
        finally:
            self._active_final_label = "final_pass"

    def _take_pause_transcription(self, segment, language, hint):
        text = super()._take_pause_transcription(segment, language, hint)
        self.pause_reuse.append((len(segment), text is not None))
        return text


def measure(path: Path, expected: str, threshold: int,
            wake_rec: Recorder, prompt_rec: Recorder) -> dict:
    """One fixture through the production controller as a post-wake prompt turn."""
    samples = load_fixture(path)
    frame_n = int(SR * FRAME_S)
    frames = [samples[i:i + frame_n] for i in range(0, len(samples), frame_n)]

    controller = MeasuredController(
        wake_whisper=wake_rec,
        prompt_whisper=prompt_rec,
        language="en",
        wake_word="voxa",
        threshold=threshold,
        silence_ms=700,
        max_segment_seconds=20.0,
        early_silence_ms=300,
        early_final_pass=False,
        voice_detector=False,
        smart_turn_model="",
        on_woken=lambda: None,
        on_prompt=lambda _text: None,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )
    controller.pause_reuse = []
    wake_rec.controller = controller
    prompt_rec.controller = controller

    heard: dict[str, str] = {}
    timings: dict[str, float] = {}
    last_voiced = [0.0]
    start_wall = [time.monotonic()]
    delivered = threading.Event()

    def on_prompt(text: str) -> None:
        heard.setdefault("text", text)
        delivered.set()

    def on_timing(event: str) -> None:
        if event == "speech_end":
            timings["endpoint_ms"] = (time.monotonic() - last_voiced[0]) * 1000.0
            timings["turn_ms"] = (time.monotonic() - start_wall[0]) * 1000.0

    controller.on_prompt = on_prompt
    controller.on_timing = on_timing

    wake_rec.calls.clear()
    prompt_rec.calls.clear()

    controller.start()
    controller.arm_prompt()
    t0 = time.monotonic()
    start_wall[0] = t0
    i = 0
    deadline = len(frames) + int(5.0 / FRAME_S)
    while i < deadline and not delivered.is_set():
        at = t0 + i * FRAME_S
        now = time.monotonic()
        if now < at:
            time.sleep(at - now)
        chunk = frames[i] if i < len(frames) else np.zeros(frame_n)
        level = rms_level(chunk)
        if level >= threshold:
            last_voiced[0] = time.monotonic()
        controller.feed((chunk * 32768.0).astype("<i2").tobytes(), level)
        i += 1
    delivered.wait(30.0)
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)

    stages: dict[str, dict] = {}
    for call in wake_rec.calls + prompt_rec.calls:
        entry = stages.setdefault(call["stage"], {"count": 0, "ms": 0.0})
        entry["count"] += 1
        entry["ms"] += call["ms"]
    return {"file": path.name, "heard": heard.get("text", ""), "expected": expected,
            "stages": stages, "pause_reuse": controller.pause_reuse,
            "timings": {k: round(v, 1) for k, v in timings.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="only measure fixtures whose name starts with these")
    parser.add_argument("--dir", type=Path, default=None,
                        help="clip directory to measure (default: the latency fixtures)")
    args = parser.parse_args()

    os.environ.setdefault("VOXA_DEVICE", os.environ.get("VOICE2TEXT_DEVICE", "auto"))

    from voxa.config import Settings
    from voxa.transcription import WhisperService

    settings = Settings()
    clip_dir = args.dir or FIXTURES
    if args.dir:
        items = [{"file": p.name, "text": ""} for p in sorted(clip_dir.glob("*.wav"))]
    else:
        items = json.loads((clip_dir / "manifest.json").read_text(encoding="utf-8"))
    items = [item for item in items
             if not args.only or any(item["file"].startswith(p) for p in args.only)]
    if not items:
        print("no fixtures match", file=sys.stderr)
        return 2

    def wait_ready(service: WhisperService, name: str) -> None:
        done = threading.Event()
        error: list[str] = []

        def ok(_model: str, backend: str) -> None:
            done.set()

        def fail(err: str) -> None:
            error.append(err)
            done.set()

        service.load_async(name, ok, fail)
        if not done.wait(300) or error:
            raise RuntimeError(f"whisper {name}: {error or 'load timed out'}")
        print(f"whisper {name}: loaded", file=sys.stderr)

    wake = WhisperService()
    base = WhisperService()
    wait_ready(wake, "tiny")
    wait_ready(base, settings.whisper_model)

    wake_rec = Recorder(wake, "wake")
    prompt_rec = Recorder(base, "prompt")

    rows = []
    for item in items:
        row = measure(clip_dir / item["file"], item["text"], settings.voice_threshold,
                      wake_rec, prompt_rec)
        rows.append(row)
        stage_txt = " ".join(
            f"{stage}={s['count']}x/{s['ms']:.0f}ms" for stage, s in sorted(row["stages"].items()))
        reuse = ",".join(f"{n}B:{'hit' if hit else 'miss'}" for n, hit in row["pause_reuse"])
        print(f"{row['file']}: endpoint={row['timings'].get('endpoint_ms', -1):.0f}ms "
              f"turn={row['timings'].get('turn_ms', -1):.0f}ms {stage_txt} reuse=[{reuse}]")
        print(f"  heard={row['heard']!r} expected={row['expected']!r}")

    print()
    for stage in sorted({stage for row in rows for stage in row["stages"]}):
        counts = [row["stages"][stage]["count"] for row in rows if stage in row["stages"]]
        wall = sum(row["stages"].get(stage, {}).get("ms", 0.0) for row in rows)
        print(f"{stage}: turns_with_pass={len(counts)} total_passes={sum(counts)} wall_ms_total={wall:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())