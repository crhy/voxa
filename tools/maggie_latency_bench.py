#!/usr/bin/env python3
"""vx19: how long between the words and the sound? Maggie's latency bench.

Launches the repo's ``voice-server/voice_server.py`` with the installed voice
bundle's venv and models (CPU unless the machine can do CUDA), speaks 20 canned
replies through the real :class:`voxa.speech.SpeechService` with
``VOXA_AUDIO_SINK=file:`` (no speakers, no microphone), and prints the
percentiles from the service's OWN probes:

* text -> first audio  : ``service.audio_start_at`` (the first buffer the sink
  was handed) minus the moment the reply was submitted;
* inter-sentence gap   : ``service.sink_gaps`` (silent stretches > 0.12 s at
  the sink) - the streaming pass should keep these under a breath.

    tools/maggie_latency_bench.py                 # 20 replies, CPU bundle
    CUDA_VISIBLE_DEVICES=1 tools/maggie_latency_bench.py --device cuda --gate-ms 250
    tools/maggie_latency_bench.py --replies 5 --gate-ms 0

Exit 1 when the first-audio p50 exceeds --gate-ms (default 700 ms, the CPU
target; pass --gate-ms 250 on a machine where the server runs on CUDA).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
BUNDLE = HOME / ".local" / "share" / "voxa" / "voice-server"

# Real reply shapes: a greeting, a list, a long sentence, code-ish text, numbers.
REPLIES = [
    "Good morning! What can I make you today?",
    "The weather in Osaka is sunny with a high of 24 degrees Celsius.",
    "I found three results for that. First, the meeting notes from Monday. Second, the draft invoice.",
    "Sure: 5 cups of flour, 200 grams of butter, and a pinch of salt.",
    "The file rhymusic.com is not reachable right now; want me to try again?",
    "World War II ended in 1945 and the Bretton Woods agreement came a year earlier.",
    "Here is the summary: the plan looks solid, the budget is tight, and the team is one person short.",
    "That would be $12.50, not 12 dollars - the discount brought it down 3.5 percent.",
    "Let me check the calendar. You are free after 2 p.m., but 3 p.m. collides with the standup.",
    "Chapter II of the plan lists the risks; Part III covers who signs off.",
    "The tap attached to the sink at generation 'local-stream', so her own audio reaches the canceller.",
    "I can schedule it for Thursday the 5th, unless you would rather keep Friday.",
    "Short one.",
    "Loading the model took a moment, but the first sentence speaks while the rest is still synthesized.",
    "On this machine the cards are busy, so the server picked CPU and stayed real-time.",
    "Rename the file first, then run the gate, and the tests show what changed.",
    "It is about 3 km from here - roughly a 20 minute walk if you keep a good pace.",
    "The reply cited the source tag (report.pdf:12), which speech drops before synthesis.",
    "One, two, three - the counter climbed, and so did the render timeline.",
    "Done. The branch is pushed, the queue is empty, and the planner will add the next task.",
]


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(share * (len(ordered) - 1))))
    return ordered[index]


def start_server(port: int, python: str, voices: Path, log_path: Path,
                 device: str = "cpu") -> subprocess.Popen:
    """The repo's voice server on the bundle venv and its own port (device cpu|cuda)."""
    env = dict(os.environ)
    # The client may run under another Python's site-packages (the gate does);
    # the bundle venv must not inherit it - a 3.14 numpy crashes the 3.12 server.
    env.pop("PYTHONPATH", None)
    env.setdefault("VOXA_KOKORO_MODEL", str(BUNDLE / "models" / "kokoro" / "model.onnx"))
    env.setdefault("VOXA_KOKORO_VOICES", str(BUNDLE / "models" / "kokoro" / "voices.bin"))
    if device == "cuda":
        # onnxruntime-gpu ships its CUDA/cuDNN libraries inside the bundle venv
        # (pip extras); the dynamic loader must see them before the server starts.
        # The venv's bin/python is a symlink to the base interpreter: keep the
        # lexical venv path (the glob walks the symlinks) - resolving would land
        # on the interpreter and lose the venv.
        nvidia_libs = sorted(
            p for p in Path(python).parent.parent.glob("lib/python3.*/site-packages/nvidia/*/lib")
        )
        if nvidia_libs:
            env["LD_LIBRARY_PATH"] = ":".join(
                [str(p) for p in nvidia_libs] + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    log = log_path.open("w")
    proc = subprocess.Popen(
        [python, str(Path(__file__).resolve().parent.parent / "voice-server" / "voice_server.py"),
         "--port", str(port), "--device", device, "--voices", str(voices)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"voice server exited with {proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if json.loads(resp.read()).get("ok"):
                    return proc
        except OSError:
            time.sleep(0.25)
    proc.terminate()
    raise SystemExit("voice server never answered /health")


def speak_and_measure(service, text: str) -> tuple[float, list[float]]:
    """Submit one reply; return (seconds to first audio, sink gaps)."""
    done = threading.Event()
    errors: list[str] = []
    submitted = time.monotonic()
    service.speak(text, 0, "local:maggie", on_started=None, on_done=done.set,
                  on_error=errors.append)
    done.wait(90.0)
    if not done.is_set():
        raise SystemExit("speech never finished (no EOS, no error)")
    if errors:
        raise SystemExit(f"speech error: {errors[0]}")
    first = service.audio_start_at
    if (service.tap or {}).get("path") != "local-stream":
        raise SystemExit(f"reply did not speak through Maggie's pipeline (tap={service.tap})")
    # the tap failing to attach is a separate finding (probe reports it); the bench
    # only needs the pipeline to be Maggie's and the sink probe to have fired.
    return (first - submitted if first is not None else float("nan"), list(service.sink_gaps))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8771, help="avoid the installed server (8767)")
    ap.add_argument("--python", default=str(BUNDLE / "venv-runtime" / "bin" / "python"))
    ap.add_argument("--voices", default=str(BUNDLE / "voices"))
    ap.add_argument("--replies", type=int, default=20)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="the server's synthesis device (cuda: onnxruntime-gpu in the bundle venv)")
    ap.add_argument("--gate-ms", type=float, default=700.0, help="p50 text->first audio budget (0 to skip)")
    ap.add_argument("--json", default="", help="write the raw numbers here")
    args = ap.parse_args()

    os.environ["VOXA_VOICE_SERVER"] = f"http://127.0.0.1:{args.port}"
    out_wav = Path(tempfile.mktemp(suffix=".bench.wav"))
    os.environ["VOXA_AUDIO_SINK"] = f"file:{out_wav}"
    log_path = Path(tempfile.mktemp(suffix=".voice-server.log"))
    proc = start_server(args.port, args.python, Path(args.voices), log_path, args.device)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from voxa.speech import SpeechService

    try:
        service = SpeechService(allow_online_fallback=False, allow_offline_fallback=False)
        from voxa.timeline import RenderTimeline
        service.attach_render_timeline(RenderTimeline())  # like the live window
        # ... the live window's GLib main loop too: the speech bus delivers EOS
        # (which fires on_done) only while one runs.
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import GLib

        loop = GLib.MainLoop()
        threading.Thread(target=loop.run, daemon=True, name="bench-loop").start()
        # the supervisor's warm-up does not run for an external URL: load the model here
        warm_request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/synthesize",
            data=json.dumps({"text": "Warming up.", "voice": "maggie"}).encode(),
            headers={"Content-Type": "application/json"})
        warm_start = time.monotonic()
        with urllib.request.urlopen(warm_request, timeout=600) as warm:
            warm.read()
        print(f"model load: {time.monotonic() - warm_start:.1f} s")
        first_audio: list[float] = []
        gaps: list[float] = []
        for index in range(args.replies):
            latency, sentence_gaps = speak_and_measure(service, REPLIES[index % len(REPLIES)])
            first_audio.append(latency)
            gaps.extend(sentence_gaps)
            print(f"reply {index + 1:2d}: first audio {latency * 1000:7.0f} ms  gaps {len(sentence_gaps)}")
        # model load was warmed up above: every reply here is a steady-state reply.
        steady = first_audio
        print(f"text -> first audio: p50 {percentile(steady, 0.5) * 1000:.0f} ms "
              f"p95 {percentile(steady, 0.95) * 1000:.0f} ms n={len(steady)}")
        print(f"inter-sentence gap: p50 {percentile(gaps, 0.5) * 1000:.0f} ms "
              f"p95 {percentile(gaps, 0.95) * 1000:.0f} ms n={len(gaps)}")
        if args.json:
            Path(args.json).write_text(json.dumps({
                "first_audio_ms": [v * 1000 for v in first_audio],
                "sink_gaps_ms": [v * 1000 for v in gaps],
                "server_log": str(log_path),
            }, indent=2))
        worst = percentile(steady, 0.5) * 1000
        if args.gate_ms and worst > args.gate_ms:
            print(f"BENCH FAIL: first-audio p50 {worst:.0f} ms > {args.gate_ms:.0f} ms")
            return 1
        return 0
    finally:
        try:
            loop.quit()
        except (NameError, UnboundLocalError):
            pass
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            out_wav.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
