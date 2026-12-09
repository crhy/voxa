#!/usr/bin/env python3
"""Task vx32: measure Voxa's GPU components one at a time on the free card.

Loads the High face server, Whisper (the model Voxa uses), the default local
voice and the default small brain onto GPU 1 - the RTX 3050 - one at a time
and records nvidia-smi memory after each, plus the CPU fallback latencies for
whatever does not fit. Writes docs/notes/voxa-3050-budget.md with the table.

Offline only: no audio is played and no microphone is used. GPU 0 belongs to
Strata while this runs and is never touched.

Usage: /usr/bin/python3 tools/gpu_budget_probe.py [--gpu 1]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from voxa import hardware  # noqa: E402

HOME = Path.home()
FACE_SERVER = HOME / ".local/share/voxa/face-server/run-face-server.sh"
VOICE_SERVER = HOME / ".local/share/voxa/voice-server/run-voice-server.sh"
MAGGIE_WAV = HOME / ".local/share/voxa/voice-server/voices/maggie.wav"
WHISPER_PYTHON = "/Voxa/.venv/bin/python"
WHISPER_MODEL = "turbo"
BRAIN_MODEL = "elated_rhodes/spaced:0.8b-facts"
BRAIN_MODEL_BYTES = 684 * 1024 * 1024  # what `ollama list` reports for the default small brain
BENCH = REPO / ".voxa-bench"
NOTE = REPO / "docs" / "notes" / "voxa-3050-budget.md"

FACE_PORT = 8790
VOICE_PORT = 8791
BRAIN_GPU_PORT = 11435
BRAIN_CPU_PORT = 11436

FACE_READY_SECONDS = 300
FACE_UTTERANCE_SECONDS = 150
WHISPER_LOAD_SECONDS = 300
WHISPER_INFER_SECONDS = 180
VOICE_HEALTH_SECONDS = 120
VOICE_SYNTH_SECONDS = 120
BRAIN_UP_SECONDS = 60
BRAIN_GENERATE_SECONDS = 180

SPEECH = "Good morning, I am Maggie. This sentence is measured, not played."

WHISPER_CHILD = """
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
from faster_whisper import WhisperModel

started = time.time()
model = WhisperModel("turbo", device="cuda", device_index=int(os.environ["VX32_GPU"]),
                     compute_type="default")
print(f"LOAD {time.time() - started:.1f}", flush=True)
started = time.time()
segments, _info = model.transcribe(os.environ["VX32_WAV"])
count = sum(1 for _ in segments)
print(f"INFER {time.time() - started:.1f} SEGMENTS {count}", flush=True)
time.sleep(15)
"""


def smi(query: str, gpu: int | None = None) -> str | None:
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    if gpu is not None:
        command.append(f"--id={gpu}")
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_mib(gpu: int) -> int | None:
    try:
        return int(smi("memory.used", gpu).splitlines()[0].strip())
    except (AttributeError, IndexError, ValueError):
        return None


def loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().split()[0]
    except OSError:
        return "?"


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, want_open: bool, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if port_open(port) == want_open:
            return True
        time.sleep(0.5)
    return False


def log_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def wait_log(path: Path, needle: str, seconds: float, proc: subprocess.Popen | None = None) -> str | None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        text = log_text(path)
        if needle in text:
            return text
        if proc is not None and proc.poll() is not None:
            return text
        time.sleep(0.5)
    return None


def spawn(command: list[str], env_extra: dict[str, str], log: Path) -> subprocess.Popen:
    BENCH.mkdir(parents=True, exist_ok=True)
    handle = open(log, "wb")
    env = {**os.environ, **env_extra}
    return subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)


def kill_group(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        return
    deadline = time.time() + 5
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.2)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def peak_sampler(gpu: int, stop: threading.Event, result: dict) -> None:
    peak = 0
    while not stop.is_set():
        value = gpu_mib(gpu)
        if value is not None:
            peak = max(peak, value)
        stop.wait(0.5)
    result["peak_mib"] = peak


def http_json(url: str, payload: dict | None = None, timeout: float = 15.0):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def http_post_raw(url: str, payload: dict, timeout: float) -> tuple[int, int, float]:
    started = time.time()
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    return response.status, len(body), time.time() - started


def wait_health(port: int, seconds: float) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            health = http_json(f"http://127.0.0.1:{port}/health", timeout=3)
            if health.get("ok"):
                return health
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"voice server on {port} not healthy within {seconds}s")


def _read_message(sock: socket.socket) -> tuple[dict, bytes]:
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(1 << 16)
        if not chunk:
            raise ValueError("connection closed")
        buf += chunk
    line, buf = buf.split(b"\n", 1)
    message = json.loads(line)
    need = int(message.get("bytes", 0))
    while len(buf) < need:
        chunk = sock.recv(1 << 16)
        if not chunk:
            raise ValueError("connection closed")
        buf += chunk
    return message, buf[:need]


def face_utterance(port: int) -> dict:
    """One silent utterance through the relay, so the face is measured mid-render."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.settimeout(FACE_UTTERANCE_SECONDS)

    def send(message: dict, payload: bytes = b"") -> None:
        if payload:
            message = dict(message, bytes=len(payload))
        sock.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n" + payload)

    try:
        try:
            send({"op": "hello"})
            hello, _ = _read_message(sock)
            uid = "vx32probe"
            send({"op": "utterance", "id": uid, "character": hello["characters"][0], "size": 384, "fps": 15})
            send({"op": "audio", "id": uid}, b"\x00\x00" * 16000)
            send({"op": "end", "id": uid})
            stop = threading.Event()

            def pump() -> None:
                started = time.monotonic()
                while not stop.is_set():
                    try:
                        send({"op": "progress", "id": uid, "seconds": time.monotonic() - started})
                    except OSError:
                        return
                    stop.wait(0.1)

            threading.Thread(target=pump, daemon=True).start()
            deadline = time.time() + FACE_UTTERANCE_SECONDS
            while time.time() < deadline:
                message, _ = _read_message(sock)
                if message.get("op") == "done":
                    return {"frames": message.get("frames"), "seconds": message.get("seconds"),
                            "first_frame": message.get("first_frame")}
                if message.get("op") == "error":
                    return {"error": message.get("message")}
            return {"error": f"no done within {FACE_UTTERANCE_SECONDS}s"}
        except (OSError, ValueError) as exc:  # noqa: BLE001 - a broken utterance is a measurement, not a crash
            return {"error": repr(exc)}
    finally:
        sock.close()


def measure_face(gpu: int) -> dict:
    result: dict = {"component": "High face server (Ditto, 5 steps, 15 fps)"}
    log = BENCH / "vx32-face.log"
    result["baseline_mib"] = gpu_mib(gpu)
    env = {"CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    proc = spawn([str(FACE_SERVER), "--port", str(FACE_PORT), "--steps", "5", "--max-fps", "15"], env, log)
    try:
        text = wait_log(log, "face server ready", FACE_READY_SECONDS, proc)
        if text is None or "face server ready" not in text:
            result["error"] = f"not ready within {FACE_READY_SECONDS}s; log tail: {log_text(log)[-300:]}"
            return result
        warm = re.search(r"warm-up done in ([0-9.]+)s", text)
        result["warmup_seconds"] = float(warm.group(1)) if warm else None
        result["warmup_failed"] = "warm-up failed" in text
        result["after_ready_mib"] = gpu_mib(gpu)
        stop = threading.Event()
        peaks: dict = {}
        sampler = threading.Thread(target=peak_sampler, args=(gpu, stop, peaks), daemon=True)
        sampler.start()
        try:
            utterance = face_utterance(FACE_PORT)
        finally:
            time.sleep(2)
            stop.set()
            sampler.join(timeout=5)
        result["peak_mib"] = peaks.get("peak_mib")
        result["utterance"] = utterance
        frames = utterance.get("frames")
        took = utterance.get("seconds")
        if frames and took:
            result["fps"] = round(frames / took, 1)
    finally:
        kill_group(proc)
        wait_port(FACE_PORT, False, 10)
    result["idle_mib"] = gpu_mib(gpu)
    return result


def measure_whisper(gpu: int) -> dict:
    result: dict = {"component": f"Whisper {WHISPER_MODEL} ({WHISPER_MODEL} = faster-whisper-large-v3-turbo)"}
    child = BENCH / "vx32-whisper-child.py"
    child.write_text(WHISPER_CHILD)
    log = BENCH / "vx32-whisper.log"
    result["baseline_mib"] = gpu_mib(gpu)
    # The host has no libcublas in ldconfig, so ctranslate2 finds the CUDA 12
    # libraries in the voice bundle's venv - the same trick run-voice-server.sh
    # uses for onnxruntime (vx28). Without them the CUDA load succeeds and the
    # first inference fails with "Library libcublas.so.12 is not found".
    nvidia_libs = [
        str(path)
        for path in sorted(
            (HOME / ".local/share/voxa/voice-server").glob("venv-runtime/lib/python3.*/site-packages/nvidia/*/lib")
        )
    ]
    env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "VX32_GPU": str(gpu),
        "VX32_WAV": str(MAGGIE_WAV),
    }
    if nvidia_libs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join([*nvidia_libs, existing] if existing else nvidia_libs)
    proc = spawn([WHISPER_PYTHON, str(child)], env, log)
    stop = threading.Event()
    peaks: dict = {}
    sampler = threading.Thread(target=peak_sampler, args=(gpu, stop, peaks), daemon=True)
    sampler.start()
    try:
        text = wait_log(log, "LOAD ", WHISPER_LOAD_SECONDS, proc)
        if text is None or "LOAD " not in text:
            result["error"] = f"model not loaded within {WHISPER_LOAD_SECONDS}s; log tail: {log_text(log)[-300:]}"
            return result
        load = re.search(r"LOAD ([0-9.]+)", text)
        result["load_seconds"] = float(load.group(1)) if load else None
        result["after_load_mib"] = gpu_mib(gpu)
        text = wait_log(log, "INFER ", WHISPER_INFER_SECONDS, proc)
        infer = re.search(r"INFER ([0-9.]+) SEGMENTS ([0-9]+)", text or "")
        if infer is None:
            result["error"] = f"inference did not finish: {log_text(log)[-200:]}"
            return result
        result["infer_seconds"] = float(infer.group(1))
        result["segments"] = int(infer.group(2))
        time.sleep(2)
    finally:
        stop.set()
        sampler.join(timeout=5)
        kill_group(proc)
    result["peak_mib"] = peaks.get("peak_mib")
    result["idle_mib"] = gpu_mib(gpu)
    return result


def measure_voice(gpu: int, on_card: bool) -> dict:
    side = "gpu" if on_card else "cpu"
    result: dict = {"component": "Local voice (Maggie, Kokoro)"}
    env = {"VOXA_VOICE_PORT": str(VOICE_PORT)}
    if on_card:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    else:
        env["VOXA_VOICE_DEVICE"] = "cpu"
    log = BENCH / f"vx32-voice-{side}.log"
    result["baseline_mib"] = gpu_mib(gpu)
    proc = spawn([str(VOICE_SERVER)], env, log)
    stop = threading.Event()
    peaks: dict = {}
    sampler = threading.Thread(target=peak_sampler, args=(gpu, stop, peaks), daemon=True)
    sampler.start()
    try:
        health = wait_health(VOICE_PORT, VOICE_HEALTH_SECONDS)
        result["device"] = health.get("device")
        _status, size, first = http_post_raw(
            f"http://127.0.0.1:{VOICE_PORT}/synthesize", {"text": SPEECH, "voice": "maggie"}, VOICE_SYNTH_SECONDS
        )
        result["first_seconds"] = round(first, 2)
        result["wav_bytes"] = size
        _status, _size, warm = http_post_raw(
            f"http://127.0.0.1:{VOICE_PORT}/synthesize", {"text": SPEECH, "voice": "maggie"}, VOICE_SYNTH_SECONDS
        )
        result["warm_seconds"] = round(warm, 2)
        time.sleep(2)
    except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        result["error"] = repr(exc)
    finally:
        stop.set()
        sampler.join(timeout=5)
        kill_group(proc)
        wait_port(VOICE_PORT, False, 10)
    result["peak_mib"] = peaks.get("peak_mib")
    result["idle_mib"] = gpu_mib(gpu)
    return result


def measure_brain(gpu: int, on_card: bool) -> dict:
    side = "gpu" if on_card else "cpu"
    port = BRAIN_GPU_PORT if on_card else BRAIN_CPU_PORT
    result: dict = {"component": f"Small brain ({BRAIN_MODEL})"}
    env = {"OLLAMA_HOST": f"127.0.0.1:{port}"}
    if on_card:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # OLLAMA_NUM_GPU is not an ollama env var; num_gpu in the request options is
    # what actually keeps the layers off the card.
    offload = {} if on_card else {"num_gpu": 0}
    log = BENCH / f"vx32-ollama-{side}.log"
    result["baseline_mib"] = gpu_mib(gpu)
    proc = spawn(["ollama", "serve"], env, log)
    stop = threading.Event()
    peaks: dict = {}
    sampler = threading.Thread(target=peak_sampler, args=(gpu, stop, peaks), daemon=True)
    sampler.start()
    try:
        deadline = time.time() + BRAIN_UP_SECONDS
        up = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
                    up = response.status == 200
                break
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        if not up:
            result["error"] = f"ollama on {port} not up within {BRAIN_UP_SECONDS}s; log tail: {log_text(log)[-300:]}"
            return result
        started = time.time()
        http_json(
            f"http://127.0.0.1:{port}/api/generate",
            {"model": BRAIN_MODEL, "prompt": "Say hello in one word.", "stream": False,
             "options": {"num_predict": 8, **offload}},
            BRAIN_GENERATE_SECONDS,
        )
        result["load_and_first_seconds"] = round(time.time() - started, 1)
        result["after_load_mib"] = gpu_mib(gpu)
        reply = http_json(
            f"http://127.0.0.1:{port}/api/generate",
            {"model": BRAIN_MODEL, "prompt": "Count from one to thirty, one number per line.",
             "stream": False, "options": {"num_predict": 96, **offload}},
            BRAIN_GENERATE_SECONDS,
        )
        count = reply.get("eval_count") or 0
        duration = reply.get("eval_duration") or 0
        if count and duration:
            result["tok_s"] = round(count / (duration / 1e9), 1)
        time.sleep(2)
    except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        result["error"] = repr(exc)
    finally:
        stop.set()
        sampler.join(timeout=5)
        kill_group(proc)
        wait_port(port, False, 10)
    result["peak_mib"] = peaks.get("peak_mib")
    result["idle_mib"] = gpu_mib(gpu)
    return result


def measure_together(gpu: int) -> dict:
    """All four components loaded on the card at once (task vx33).

    The face server, the voice server, the brain and Whisper are started one
    after another onto the same card and left resident together; Whisper goes
    last so the other three are already on the card when its peak is sampled.
    `nvidia-smi` memory.used is sampled across the whole window, so the peak is
    the highest simultaneous use with all four loaded. Offline: no audio is
    played and no microphone is used.
    """
    result: dict = {"component": "All four together (face + Whisper + voice + brain)"}
    result["measured_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    result["baseline_mib"] = gpu_mib(gpu)
    result["card_total_mib"] = _smi_int("memory.total", gpu)
    card_env = {"CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    face_log = BENCH / "vx33-together-face.log"
    voice_log = BENCH / "vx33-together-voice.log"
    brain_log = BENCH / "vx33-together-ollama.log"
    whisper_log = BENCH / "vx33-together-whisper.log"
    whisper_child = BENCH / "vx33-together-whisper-child.py"
    whisper_child.write_text(WHISPER_CHILD)
    nvidia_libs = [
        str(path)
        for path in sorted(
            (HOME / ".local/share/voxa/voice-server").glob("venv-runtime/lib/python3.*/site-packages/nvidia/*/lib")
        )
    ]
    whisper_env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "VX32_GPU": str(gpu), "VX32_WAV": str(MAGGIE_WAV)}
    if nvidia_libs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        whisper_env["LD_LIBRARY_PATH"] = ":".join([*nvidia_libs, existing] if existing else nvidia_libs)

    procs: list[subprocess.Popen] = []
    stop = threading.Event()
    peaks: dict = {}
    sampler = threading.Thread(target=peak_sampler, args=(gpu, stop, peaks), daemon=True)
    sampler.start()
    try:
        face_proc = spawn([str(FACE_SERVER), "--port", str(FACE_PORT), "--steps", "5", "--max-fps", "15"], card_env, face_log)
        procs.append(face_proc)
        text = wait_log(face_log, "face server ready", FACE_READY_SECONDS, face_proc)
        result["face_ready"] = text is not None and "face server ready" in text
        result["after_face_mib"] = gpu_mib(gpu)

        voice_proc = spawn([str(VOICE_SERVER)], {"VOXA_VOICE_PORT": str(VOICE_PORT), **card_env}, voice_log)
        procs.append(voice_proc)
        try:
            wait_health(VOICE_PORT, VOICE_HEALTH_SECONDS)
            http_post_raw(f"http://127.0.0.1:{VOICE_PORT}/synthesize", {"text": SPEECH, "voice": "maggie"}, VOICE_SYNTH_SECONDS)
            result["voice_ready"] = True
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            result["voice_ready"] = False
            result["voice_error"] = repr(exc)
        result["after_voice_mib"] = gpu_mib(gpu)

        brain_proc = spawn(["ollama", "serve"], {"OLLAMA_HOST": f"127.0.0.1:{BRAIN_GPU_PORT}", **card_env}, brain_log)
        procs.append(brain_proc)
        result["brain_ready"] = _wait_ollama_up(BRAIN_GPU_PORT, BRAIN_UP_SECONDS)
        if result["brain_ready"]:
            try:
                http_json(
                    f"http://127.0.0.1:{BRAIN_GPU_PORT}/api/generate",
                    {"model": BRAIN_MODEL, "prompt": "Say hello in one word.", "stream": False,
                     "options": {"num_predict": 8}},
                    BRAIN_GENERATE_SECONDS,
                )
            except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
                result["brain_ready"] = False
                result["brain_error"] = repr(exc)
        result["after_brain_mib"] = gpu_mib(gpu)

        whisper_proc = spawn([WHISPER_PYTHON, str(whisper_child)], whisper_env, whisper_log)
        procs.append(whisper_proc)
        text = wait_log(whisper_log, "LOAD ", WHISPER_LOAD_SECONDS, whisper_proc)
        result["whisper_loaded"] = text is not None and "LOAD " in text
        result["after_whisper_mib"] = gpu_mib(gpu)
        if result["whisper_loaded"]:
            wait_log(whisper_log, "INFER ", WHISPER_INFER_SECONDS, whisper_proc)
        time.sleep(3)
    finally:
        stop.set()
        sampler.join(timeout=5)
        for proc in reversed(procs):
            kill_group(proc)
        wait_port(FACE_PORT, False, 10)
        wait_port(VOICE_PORT, False, 10)
        wait_port(BRAIN_GPU_PORT, False, 10)
    result["peak_mib"] = peaks.get("peak_mib")
    result["idle_mib"] = gpu_mib(gpu)
    result["all_four"] = bool(
        result.get("face_ready") and result.get("voice_ready") and result.get("brain_ready") and result.get("whisper_loaded")
    )
    return result


def _smi_int(query: str, gpu: int) -> int | None:
    try:
        return int(smi(query, gpu).splitlines()[0].strip())
    except (AttributeError, IndexError, ValueError):
        return None


def _wait_ollama_up(port: int, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
                if response.status == 200:
                    return True
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    return False


def mib_text(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "?"
    return f"{value} MiB ({value / 1024:.2f} GiB)"


def seconds_text(value: object) -> str:
    return f"{value} s" if isinstance(value, (int, float)) else "?"


def write_note(results: dict[str, dict], context: dict) -> None:
    face = results.get("face", {})
    whisper = results.get("whisper", {})
    voice_gpu = results.get("voice_gpu", {})
    voice_cpu = results.get("voice_cpu", {})
    brain_gpu = results.get("brain_gpu", {})
    brain_cpu = results.get("brain_cpu", {})
    together = results.get("together", {})

    devices = hardware.detect_gpu_devices()
    plan = hardware.plan_gpu_work("auto", devices, face_mode="live", brain_bytes=BRAIN_MODEL_BYTES)
    status = hardware.gpu_plan_status(plan, face_running=True, voice_running=True)

    # The per-component peaks were measured in an earlier probe pass; keep that
    # time for them and name the together pass separately (task vx33).
    prior_match = re.search(r"Measured (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", NOTE.read_text()) if NOTE.exists() else None
    if together.get("measured_at") and prior_match:
        measured_line = (
            f"Per-component peaks measured {prior_match.group(1)}; all four together measured "
            f"{together['measured_at']} by `tools/gpu_budget_probe.py` on rhY's machine while Strata held GPU 0."
        )
    else:
        measured_line = f"Measured {context['started']} by `tools/gpu_budget_probe.py` on rhY's machine while Strata held GPU 0."

    where = {True: f"GPU {context['gpu']} ({context['card_name']})", False: "the processor"}
    lines = [
        "# Voxa on the RTX 3050: the measured GPU budget",
        "",
        measured_line,
        "",
        "## The machine",
        "",
        "```",
        context["smi_table"],
        "```",
        "",
        f"Load average when the probe ran: {context['loadavg']} (Strata was serving this task),",
        "so CPU-side figures are pessimistic; the GPU figures are what matters.",
        "",
        "## Method",
        "",
        "Each component was loaded alone on GPU 1, one at a time, with `nvidia-smi` `memory.used`",
        "sampled every 0.5 s. Every component started exactly as Voxa starts it: the face server via",
        "`run-face-server.sh --steps 5 --max-fps 15` with `CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID`;",
        f"Whisper as Faster Whisper `device=cuda, device_index=1, compute_type=default` on `{WHISPER_MODEL}`;",
        f"the voice via `run-voice-server.sh` with `VOXA_VOICE_PORT={VOICE_PORT}` and the same card pin;",
        f"the brain as a throwaway `ollama serve` on 127.0.0.1:{BRAIN_GPU_PORT} with the same pin",
        f"(and on 127.0.0.1:{BRAIN_CPU_PORT} with `num_gpu: 0` in the request options for the CPU pass).",
        "Offline only: no audio was played and no microphone was used. The CPU passes used the same",
        "request shapes (one Kokoro sentence; two generations for the brain's tok/s). The 'all four together'",
        "pass (task vx33) loaded the face server, the voice server, the brain and Whisper onto GPU 1 at the",
        "same time and sampled `memory.used` across the whole window, so its peak is the highest simultaneous",
        "use with all four resident.",
        "",
        "## Measured",
        "",
        "| Component | Runs on | Video memory | Speed |",
        "|---|---|---|---|",
    ]

    def row(component: str, where_on: str, memory: str, speed: str) -> None:
        lines.append(f"| {component} | {where_on} | {memory} | {speed} |")

    face_speed = []
    if face.get("warmup_seconds") is not None:
        face_speed.append(f"warm-up {seconds_text(face['warmup_seconds'])}")
    utterance = face.get("utterance") or {}
    if face.get("fps"):
        face_speed.append(f"live utterance {face['fps']} fps")
    if utterance.get("first_frame") is not None:
        face_speed.append(f"first frame {seconds_text(utterance['first_frame'])}")
    if face.get("error"):
        face_speed = [f"failed: {face['error']}"]
    row("High face server (Ditto)", where[True], mib_text(face.get("peak_mib")), "; ".join(face_speed) or "?")

    whisper_speed = []
    if whisper.get("load_seconds") is not None:
        whisper_speed.append(f"load {seconds_text(whisper['load_seconds'])}")
    if whisper.get("infer_seconds") is not None:
        whisper_speed.append(f"12.8 s clip in {seconds_text(whisper['infer_seconds'])}")
    if whisper.get("error"):
        whisper_speed = [f"failed: {whisper['error']}"]
    row(f"Whisper {WHISPER_MODEL}", where[True], mib_text(whisper.get("peak_mib")), "; ".join(whisper_speed) or "?")

    voice_speed = []
    if voice_gpu.get("first_seconds") is not None:
        voice_speed.append(f"first {seconds_text(voice_gpu['first_seconds'])}, warm {seconds_text(voice_gpu['warm_seconds'])}")
    if voice_gpu.get("error"):
        voice_speed = [f"failed: {voice_gpu['error']}"]
    row("Maggie voice (Kokoro)", where[True], mib_text(voice_gpu.get("peak_mib")), "; ".join(voice_speed) or "?")

    voice_cpu_speed = []
    if voice_cpu.get("first_seconds") is not None:
        voice_cpu_speed.append(f"first {seconds_text(voice_cpu['first_seconds'])}, warm {seconds_text(voice_cpu['warm_seconds'])}")
    if voice_cpu.get("error"):
        voice_cpu_speed = [f"failed: {voice_cpu['error']}"]
    row("Maggie voice (Kokoro)", where[False], "no card memory", "; ".join(voice_cpu_speed) or "?")

    brain_speed = []
    if brain_gpu.get("load_and_first_seconds") is not None:
        brain_speed.append(f"load+first {seconds_text(brain_gpu['load_and_first_seconds'])}")
    if brain_gpu.get("tok_s") is not None:
        brain_speed.append(f"{brain_gpu['tok_s']} tok/s")
    if brain_gpu.get("error"):
        brain_speed = [f"failed: {brain_gpu['error']}"]
    row(f"{BRAIN_MODEL}", where[True], mib_text(brain_gpu.get("peak_mib")), "; ".join(brain_speed) or "?")

    brain_cpu_speed = []
    if brain_cpu.get("tok_s") is not None:
        brain_cpu_speed.append(f"{brain_cpu['tok_s']} tok/s")
    if brain_cpu.get("error"):
        brain_cpu_speed = [f"failed: {brain_cpu['error']}"]
    row(f"{BRAIN_MODEL}", where[False], f"GPU 1 stayed at {mib_text(brain_cpu.get('peak_mib'))}", "; ".join(brain_cpu_speed) or "?")

    if together.get("peak_mib") is not None:
        card_total = together.get("card_total_mib")
        spare = (card_total - together["peak_mib"]) if isinstance(card_total, (int, float)) else None
        if together.get("all_four") and spare is not None:
            together_speed = f"all four resident; {spare} MiB spare on the {card_total} MiB card"
        elif together.get("all_four"):
            together_speed = "all four resident"
        else:
            together_speed = "did not load all four; see the log"
        row("All four together (face + Whisper + voice + brain)", where[True], mib_text(together.get("peak_mib")), together_speed)

    measured_face = face.get("peak_mib")
    measured_whisper = whisper.get("peak_mib")
    measured_voice = voice_gpu.get("peak_mib")
    measured_brain = brain_gpu.get("peak_mib")
    all_on_card = bool(plan.face and plan.whisper and plan.voice and plan.brain)
    lines += [
        "",
        "## The budget on 8 GB",
        "",
        f"Voxa's shares now come from the measured table (voxa/hardware.py MEASURED_VRAM_MIB): face {hardware.FACE_SERVER_VRAM_GB:.2f} GB"
        f" + Whisper {hardware.WHISPER_VRAM_GB:.2f} GB + voice {hardware.VOICE_SERVER_VRAM_GB:.2f} GB"
        f" + the small brain about {hardware.small_brain_need_gb(BRAIN_MODEL_BYTES):.2f} GB.",
        "",
        f"Measured peaks, one component at a time: face {mib_text(measured_face)}, Whisper {mib_text(measured_whisper)},"
        f" voice {mib_text(measured_voice)}, brain {mib_text(measured_brain)}.",
        "",
    ]
    if together.get("peak_mib") is not None:
        lines += [
            f"All four loaded together on GPU {context['gpu']} peaked at {mib_text(together['peak_mib'])}"
            f" ({together.get('measured_at', 'time ?')}).",
            "",
        ]
    if all_on_card:
        lines += [
            "With the measured budget all four fit on the 8 GB card and run there - the order Voxa applies",
            "(face and speech recognition first, then voice, then the small brain) keeps them all on the card;",
            "the status line below agrees. A smaller card sends the overflow to the processor in that order.",
        ]
    else:
        lines += [
            "On this card the voice and/or the small brain do not fit, so they run on the processor - the",
            "order Voxa applies (face and speech recognition first, then voice, then the small brain), with",
            "the status line below saying why.",
        ]
    lines += [""]
    lines += [
        "## What runs where on rhY's machine (choice: Automatic, High face on)",
        "",
        f"> {status}",
        "",
        f"- High face: {where[True] if plan.face else 'off the card'},",
        f"- Speech recognition: {where[True] if plan.whisper else 'the processor'},",
        f"- Voice: {where[True] if plan.voice else 'the processor'}"
        + (f" (first {seconds_text(voice_cpu.get('first_seconds'))}, warm {seconds_text(voice_cpu.get('warm_seconds'))})"
           if plan.voice is None and voice_cpu.get("first_seconds") is not None else ""),
        f"- Small brain: {where[True] if plan.brain else 'the processor'}"
        + (f" ({brain_cpu.get('tok_s')} tok/s)" if plan.brain is None and brain_cpu.get("tok_s") else ""),
        "",
        "rhY's current setting is `face_mode: still` (no face server); with High (`live`) the budget",
        "above is what the 3050 has to hold. The card choice itself is one setting shared by the",
        "Preferences row and the voice command (`Settings.gpu_device`, docs/notes/voxa-gpu-choice.md).",
        "",
    ]
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    NOTE.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="the card to measure (GPU 1 = the RTX 3050)")
    parser.add_argument("--only", default="", help="comma-separated steps to run (default: all)")
    args = parser.parse_args()
    gpu = args.gpu
    BENCH.mkdir(parents=True, exist_ok=True)

    devices = hardware.detect_gpu_devices()
    card = next((device for device in devices if device.index == gpu), None)
    if card is None:
        print(f"GPU {gpu} is not in this machine today: {devices}")
        return 1
    busy = gpu_mib(gpu)
    if busy is not None and busy > 500:
        print(f"warning: GPU {gpu} already uses {busy} MiB; measuring anyway")
    for port in (FACE_PORT, VOICE_PORT, BRAIN_GPU_PORT, BRAIN_CPU_PORT):
        if port_open(port):
            print(f"port {port} is taken; refusing to run (nothing of rhY's is touched)")
            return 1

    context = {
        "gpu": gpu,
        "card_name": card.name,
        "started": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "loadavg": loadavg(),
        "smi_table": smi("index,name,memory.used,memory.total,utilization.gpu") or "?",
    }
    print(f"measuring on GPU {gpu} ({card.name}); load {context['loadavg']}", flush=True)

    steps = (
        ("face", lambda: measure_face(gpu)),
        ("whisper", lambda: measure_whisper(gpu)),
        ("voice_gpu", lambda: measure_voice(gpu, True)),
        ("voice_cpu", lambda: measure_voice(gpu, False)),
        ("brain_gpu", lambda: measure_brain(gpu, True)),
        ("brain_cpu", lambda: measure_brain(gpu, False)),
        ("together", lambda: measure_together(gpu)),
    )
    results_path = BENCH / "vx32-results.json"
    results: dict[str, dict] = {}
    wanted = {name.strip() for name in args.only.split(",")} if args.only.strip() else None
    if wanted is not None and results_path.exists():
        try:
            results = json.loads(results_path.read_text())
        except (OSError, ValueError):
            results = {}
    for name, step in steps:
        if wanted is not None and name not in wanted:
            continue
        print(f"== {name}", flush=True)
        try:
            results[name] = step()
        except Exception as exc:  # noqa: BLE001 - one broken component must not end the probe
            results[name] = {"component": name, "error": repr(exc)}
        print(json.dumps(results[name], default=str), flush=True)

    results_path.write_text(json.dumps(results, indent=2, default=str))
    write_note(results, context)
    print(f"note written to {NOTE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())