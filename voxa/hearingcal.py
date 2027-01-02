"""Calibrate hearing: measure this speaker and microphone, keep the canceller that works best (crhy/voxa#72 item 11).

rhY's comment on #72 asked for a routine that plays test signals, measures how much
echo is left, and saves the result per output/microphone pair. The audio path
already locks the speaker-to-microphone delay with its pilot chirp on every route
change (task v11d), so this does the part that was missing:

1. play a three-second probe (a sweep, then noise) through the speakers while the
   selected microphone records, both through the sound server's own tools;
2. find the delay between what was played and what came back;
3. run every echo canceller this machine has (AEC3, the neural DTLN stage,
   Voxa's own NLMS) over the recording and measure how much of the probe each
   removes (ERLE, dB) once it has settled;
4. return the best one with every measurement, keyed by the speaker/mic pair.

The measuring (``probe``, ``evaluate``) is pure numpy and runs on recordings, so
it is tested on simulated rooms; only ``play_and_record`` touches audio devices.
It plays sound, so it runs only when the user presses the button.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import anc
from .agent.host import host_command

log = logging.getLogger(__name__)

__all__ = ["Calibration", "evaluate", "play_and_record", "probe"]

RATE = 16000
PROBE_SECONDS = 3.0
# The first second is the canceller settling; ERLE is judged on the rest.
SETTLE_SECONDS = 1.0
CHUNK = 1600  # 100 ms, the size the live capture hands the canceller

# Modes tried, in order of preference when two measure within half a dB.
CANDIDATES = ("aec3", "dtln", "voxa")


@dataclass(frozen=True, slots=True)
class Calibration:
    pair: str
    delay_ms: float
    best_mode: str
    erle_db: dict[str, float] = field(default_factory=dict)
    probe_level_db: float = -120.0
    note: str = ""

    @property
    def best_erle_db(self) -> float:
        return self.erle_db.get(self.best_mode, 0.0)

    def summary(self) -> str:
        if not self.erle_db:
            return self.note or "No measurement."
        label = {"aec3": "WebRTC AEC3", "dtln": "the neural stage", "voxa": "Voxa's own canceller"}.get(
            self.best_mode, self.best_mode
        )
        return f"Best here: {label}, removing {self.best_erle_db:.0f} dB of echo (speaker-to-mic delay {self.delay_ms:.0f} ms)."

    def as_dict(self) -> dict:
        return {
            "delay_ms": round(self.delay_ms, 1),
            "best_mode": self.best_mode,
            "erle_db": {k: round(v, 1) for k, v in self.erle_db.items()},
            "probe_level_db": round(self.probe_level_db, 1),
            "measured": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


def probe(rate: int = RATE, seconds: float = PROBE_SECONDS, seed: int = 0) -> np.ndarray:
    """Half a logarithmic sweep (100 Hz to 7 kHz), half shaped noise, at a comfortable level."""
    n = int(rate * seconds)
    half = n // 2
    t = np.arange(half) / rate
    f0, f1, dur = 100.0, 7000.0, half / rate
    k = np.log(f1 / f0)
    sweep = np.sin(2 * np.pi * f0 * dur / k * (np.exp(t / dur * k) - 1.0))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n - half)
    noise = np.convolve(noise, np.ones(4) / 4.0, mode="same")  # a little darker than white
    noise /= max(1e-9, float(np.max(np.abs(noise))))
    signal = np.concatenate([sweep, noise]).astype(np.float32)
    fade = int(0.02 * rate)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    signal[:fade] *= ramp
    signal[-fade:] *= ramp[::-1]
    return 0.3 * signal


def _db(x: np.ndarray) -> float:
    power = float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) if x.size else 0.0
    return 10.0 * float(np.log10(power)) if power > 1e-20 else -120.0


def _default_factory(mode: str):
    if mode == "aec3":
        from .aec3full import Aec3FullCanceller, aec3full_available

        if aec3full_available()[0]:
            return Aec3FullCanceller(RATE, claim=False)
        if not anc.aec3_available():
            return None
        return anc.Aec3Canceller(RATE, claim=False, double_talk_guard=False)
    if mode == "dtln":
        from .dtln import DtlnCanceller, dtln_available

        ok, _why = dtln_available()
        return DtlnCanceller(RATE, claim=False) if ok else None
    if mode == "voxa":
        return anc.EchoCanceller(RATE)
    return None


def evaluate(
    mic: np.ndarray,
    played: np.ndarray,
    *,
    pair: str = "",
    modes: tuple[str, ...] = CANDIDATES,
    factory: Callable[[str], object | None] = _default_factory,
    rate: int = RATE,
) -> Calibration:
    """Measure each canceller on one recording of the probe; the best one wins."""
    mic = np.asarray(mic, dtype=np.float32)
    played = np.asarray(played, dtype=np.float32)
    max_delay = int(1.0 * rate)  # 0.3 s of recorder lead plus the output latency
    # The recording starts before playback: align the played probe to where it shows up.
    delay = anc.estimate_delay(
        mic, np.concatenate([played, np.zeros(max(0, mic.size - played.size), np.float32)]), max_delay=max_delay
    )
    ref = np.zeros(mic.size, dtype=np.float32)
    end = min(mic.size, delay + played.size)
    if end > delay:
        ref[delay:end] = played[: end - delay]
    active = slice(min(mic.size, delay + int(SETTLE_SECONDS * rate)), end)
    level = _db(mic[active])
    if level < -60.0:
        return Calibration(
            pair,
            delay * 1000.0 / rate,
            "",
            {},
            level,
            "The microphone did not hear the test sound: is it muted, or the volume at zero?",
        )
    scores: dict[str, float] = {}
    for mode in modes:
        try:
            canceller = factory(mode)
        except Exception as exc:  # noqa: BLE001 - a canceller this machine cannot build is skipped
            log.info("calibrate: %s unavailable: %s", mode, exc)
            continue
        if canceller is None:
            continue
        out = np.zeros_like(mic)
        for i in range(0, mic.size, CHUNK):
            out[i : i + CHUNK] = canceller.process(mic[i : i + CHUNK], ref[i : i + CHUNK])[: min(CHUNK, mic.size - i)]
        scores[mode] = anc.erle_db(mic[active], out[active])
        close = getattr(canceller, "close", None)
        if callable(close):
            close()
    if not scores:
        return Calibration(
            pair, delay * 1000.0 / rate, "", {}, level, "No echo canceller is available on this computer."
        )
    top = max(scores.values())
    best = next(m for m in modes if m in scores and scores[m] >= top - 0.5)
    return Calibration(pair, delay * 1000.0 / rate, best, scores, level)


def pair_key(output: str, microphone: str) -> str:
    return f"{output or 'default output'} -> {microphone or 'default microphone'}"


def _write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


RECORDER_START_SECONDS = 6.0


def play_and_record(
    signal: np.ndarray, source: str | None, *, rate: int = RATE, popen=subprocess.Popen, run=subprocess.run
) -> np.ndarray:
    """Play ``signal`` through the default output while ``source`` (or the default mic) records.

    Uses the sound server's own ``parecord``/``paplay`` (through the Flatpak host bridge), so
    it works beside Voxa's own capture. Returns the recording as float32 at ``rate``.
    """
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    # paplay runs on the host: of a Flatpak's own runtime folder it only sees app/<id>.
    app_id = os.environ.get("FLATPAK_ID")
    runtime = runtime / "app" / app_id if app_id else runtime / "voxa"
    runtime.mkdir(parents=True, exist_ok=True)
    wav_path = runtime / "calibrate-probe.wav"
    _write_wav(wav_path, signal, rate)
    record = ["parecord", "--raw", "--format=s16le", f"--rate={rate}", "--channels=1", "--latency-msec=20"]
    if source:
        record.append(f"--device={source}")
    recorder = popen(host_command(record), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunks: list[bytes] = []
    running = threading.Event()

    def drain() -> None:
        assert recorder.stdout is not None
        while True:
            block = recorder.stdout.read(3200)
            if not block:
                break
            chunks.append(block)
            running.set()

    reader = threading.Thread(target=drain, name="voxa-calibrate-rec", daemon=True)
    reader.start()
    try:
        # The recorder is running before the first sample plays: a sleeping sound card takes
        # almost two seconds to deliver anything.
        if not running.wait(RECORDER_START_SECONDS):
            raise OSError("the microphone delivered no sound")
        played = run(host_command(["paplay", str(wav_path)]), check=False, timeout=15, capture_output=True)
        if played is not None and getattr(played, "returncode", 0):
            raise OSError("the test sound could not be played")
        time.sleep(0.5)  # the room's tail
    finally:
        recorder.terminate()
        try:
            recorder.wait(timeout=3)
        except subprocess.TimeoutExpired:
            recorder.kill()
        reader.join(2)
        wav_path.unlink(missing_ok=True)
    raw = b"".join(chunks)
    raw = raw[: len(raw) // 2 * 2]
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
