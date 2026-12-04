#!/usr/bin/env python3
"""vx09: does Voxa's echo reference see what she plays inside the Flatpak?

Run against an installed Flatpak (the tone plays through the speakers):

    flatpak run --command=python3 io.github.crhy.voxa - < tools/echo_reference_probe.py

Run against a checkout (same probe, host sandbox not involved):

    python3 tools/echo_reference_probe.py

It plays a short tone through Voxa's own SpeechService on BOTH output paths (the playbin file
path and the appsrc stream path) and prints, for each:

* whether the render tap attached (``SpeechService.tap``) and, when it did not, why;
* whether the render timeline filled up (``timeline.total``);
* whether ``AudioService.reference_level()`` rises above 0 while the tone plays (the number
  ``window._maybe_barge_in`` hands to the barge-in gate as ``ref_level01``).

Exit code 0 means every path produced a non-silent reference; 1 means the silent-reference
bug reproduced.
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path


def _bootstrap_voxa_path() -> None:
    """Import the package whether this is the sandbox (/app/lib/voxa) or a checkout."""
    try:
        import voxa  # noqa: F401
        return
    except ImportError:
        pass
    for candidate in ("/app/lib/voxa", str(Path(__file__).resolve().parent.parent)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    import voxa  # noqa: F401


_bootstrap_voxa_path()

import numpy as np  # noqa: E402

from voxa.anc import EchoCanceller  # noqa: E402
from voxa.audio import AudioCapture  # noqa: E402
from voxa.speech import SpeechService  # noqa: E402
from voxa.timeline import RenderTimeline  # noqa: E402


def make_tone(path: str, seconds: float = 1.0, rate: int = 48000, hz: float = 440.0) -> None:
    """One short 16-bit mono sine, loud enough to see in the reference."""
    frames = int(seconds * rate)
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(
            struct.pack("<h", int(0.4 * 32767 * np.sin(2 * np.pi * hz * n / rate)))
            for n in range(frames)))


def timeline_rms(timeline: RenderTimeline) -> float:
    """RMS of the newest samples the timeline says her sink was handed."""
    if timeline.total <= 0:
        return 0.0
    length = min(timeline.total, timeline.sample_rate // 2)
    window = timeline.ring.window(timeline.total - length, length)
    return float(np.sqrt(np.mean(np.asarray(window, dtype=np.float64) ** 2)))


def probe_path(name: str, play) -> tuple[bool, bool]:
    """Run one output path; returns (tap_attached, reference_non_silent)."""
    timeline = RenderTimeline()
    service = SpeechService(allow_online_fallback=False, allow_offline_fallback=False)
    service.attach_render_timeline(timeline)
    audio = AudioCapture()
    audio.use_own_reference(timeline)
    tone = tempfile.mktemp(suffix=".wav", prefix="vx09-tone-")
    make_tone(tone)
    try:
        play(service, tone)
        level = 0.0
        power = 0.0
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            time.sleep(0.02)
            # What the capture path does with every microphone buffer (voxa/audio.py _on_sample):
            # stamp the arrival, then read the reference the canceller and attribution see.
            audio._last_arrival = time.monotonic()  # noqa: SLF001 - probe drives the real read
            level = max(level, audio.reference_level())
            power = max(power, audio.reference_power())
            if timeline.total >= timeline.sample_rate:
                break
        tap = dict(service.tap)
        print(f"[{name}] tap={tap}")
        print(f"[{name}] timeline: epoch={timeline.epoch} total_samples={timeline.total} "
              f"counters={timeline.counters()} rms={timeline_rms(timeline):.4f}")
        print(f"[{name}] reference_level()={level:.1f} reference_power()={power:.6f}")
        attached = bool(tap.get("attached"))
        non_silent = timeline.total > 0 and timeline_rms(timeline) > 0.0
        print(f"[{name}] tap_attached={attached} reference_non_silent={non_silent} "
              f"reference_power_above_0={power > 0.0} reference_level_above_0={level > 0.0}")
        service.stop()
        # reference_level() only moves while the microphone is open (it is fed by
        # _mix_or_passthrough), so these capture-less paths assert the timeline and
        # reference_power(); the mic mode below is what asserts the level.
        return attached, non_silent and power > 0.0
    finally:
        try:
            os.unlink(tone)
        except OSError:
            pass


def play_file(service: SpeechService, tone: str) -> None:
    """The reply path the live face uses: prepared/fetched audio through a playbin."""
    service._open_generation("tts-file")  # noqa: SLF001 - probe drives the real method
    service._play_file(tone, service.cancel_event)  # noqa: SLF001


def play_speak(service: SpeechService, _tone: str) -> None:
    """The streamed reply path: speak() -> appsrc -> decodebin -> autoaudiosink name=sink."""
    service.speak("The quick brown fox jumps over the lazy dog.", 0, "en-US-AriaNeural",
                  on_started=None, on_done=None, on_error=lambda message: print(f"speak error: {message}"))


def _tone_pcm(seconds: float, rate: int = 24000, hz: float = 440.0) -> bytes:
    frames = int(seconds * rate)
    return b"".join(
        struct.pack("<h", int(0.4 * 32767 * np.sin(2 * np.pi * hz * n / rate)))
        for n in range(frames))


def start_fake_stream_server() -> int:
    """A /synthesize_stream stub that flushes PCM clause by clause (vx19, no model).

    The same framing the real voice_server.py uses: one JSON meta line, then raw
    s16le PCM flushed as each clause "synthesizes". Serving it under
    VOXA_VOICE_SERVER also keeps the supervisor away (an external URL is never
    spawned for), so the probe measures Maggie's pipeline, not a real server.
    """
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.close_connection = True
            rate = 24000
            self.wfile.write(json.dumps({"rate": rate, "channels": 1, "bits": 16}).encode() + b"\n")
            for clause in range(3):  # 0.5 s per clause, flushed as it is "rendered"
                time.sleep(0.2)
                self.wfile.write(_tone_pcm(0.5, rate))
                self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="probe-voice-server").start()
    return server.server_address[1]


def play_local_voice(service: SpeechService, _tone: str) -> None:
    """vx19: Maggie's path - voice server PCM streamed through appsrc to the sink."""
    service.speak("Maggie, does her own echo reference hear herself?", 0, "local:maggie",
                  on_started=None, on_done=None, on_error=lambda message: print(f"local speak error: {message}"))


def probe_mic() -> bool:
    """Open the microphone like the live app does and read the reference under a played tone.

    This is the path the live barge-in uses: the microphone is open, every buffer stamps
    ``capture_clock`` and the canceller window, and ``reference_level()`` is only ever fed
    here (voxa/audio.py _mix_or_passthrough). It prints the same numbers the live path
    reads, so silence can be told from misalignment in one run.
    """
    timeline = RenderTimeline()
    service = SpeechService(allow_online_fallback=False, allow_offline_fallback=False)
    service.attach_render_timeline(timeline)
    audio = AudioCapture()
    audio.use_own_reference(timeline)
    frames = []

    def on_audio(_pcm, _level) -> None:
        frames.append(_pcm)

    audio.start("", on_audio, None, lambda message: print(f"capture error: {message}"))
    audio.canceller = EchoCanceller()
    audio._canceller_enabled = True  # noqa: SLF001 - probe mirrors window._prepare_microphone
    tone = tempfile.mktemp(suffix=".wav", prefix="vx09-tone-")
    make_tone(tone, seconds=2.0)
    try:
        service._open_generation("tts-file")  # noqa: SLF001 - probe drives the real method
        service._play_file(tone, service.cancel_event)  # noqa: SLF001
        level = power = 0.0
        reads = 0
        worst_gap = 0
        for _ in range(150):
            time.sleep(0.02)
            level = max(level, audio.reference_level())
            power = max(power, audio.reference_power())
            if audio._last_arrival is not None and timeline.total > 0:
                reads += 1
                mic_start, _ = audio.capture_clock.stamp(audio._last_arrival, 1600)  # noqa: SLF001
                asked = timeline.index_at_audible_time(mic_start)
                worst_gap = max(worst_gap, asked - timeline.total)
        print(f"[mic] frames={len(frames)} capture_latency={audio.capture_clock.latency} "
              f"timeline_epoch={timeline.epoch} total={timeline.total}")
        print(f"[mic] reference_level_max={level:.1f} reference_power_max={power:.6f} "
              f"max_read_past_render={worst_gap} samples")
        ok = level > 0.0 and power > 1e-5
        print(f"[mic] reference_non_silent={ok}")
        return ok
    finally:
        audio.stop()
        service.stop()
        try:
            os.unlink(tone)
        except OSError:
            pass


def main() -> int:
    print(f"echo reference probe: python {sys.version.split()[0]} "
          f"sandbox={Path('/app/lib/voxa/voxa.py').exists()}")
    failed = []
    for name, play in (("tts-file", play_file), ("tts-stream", play_speak)):
        attached, non_silent = probe_path(name, play)
        if not (attached and non_silent):
            failed.append(name)
    # vx19: Maggie's streamed PCM must be heard by her own reference too, or the
    # barge-in gate would fire on her own voice.
    port = start_fake_stream_server()
    os.environ["VOXA_VOICE_SERVER"] = f"http://127.0.0.1:{port}"
    attached, non_silent = probe_path("local-voice", play_local_voice)
    if not (attached and non_silent):
        failed.append("local-voice")
    del os.environ["VOXA_VOICE_SERVER"]
    if "--no-mic" not in sys.argv:
        if not probe_mic():
            failed.append("mic")
    if failed:
        print(f"PROBE FAIL: silent reference on: {', '.join(failed)}")
        return 1
    print("PROBE PASS: every path produced a non-silent echo reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
