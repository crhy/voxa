#!/usr/bin/env python3
"""Build the speech_activity fixture set for the Jev-Tiny vs Silero eval (vj01).

20 SPEECH clips: the 10 latency WAVs plus 10 read-aloud clips from the bench
corpus TTS (resampled to 16 kHz).
20 NON-SPEECH clips: 6 room-tone segments from the recorded noise fixtures,
8 generated tonal "music" clips, 6 generated tone/beep clips (no live sound
was recorded; everything synthetic is labelled as such).

Rewrites tests/fixtures/speech_activity/ (WAVs + labels.json).
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LATENCY = REPO / "tests" / "fixtures" / "latency"
CORPUS = REPO / ".voxa-bench" / "hearing-corpus"
OUT = REPO / "tests" / "fixtures" / "speech_activity"
SR = 16000


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as wav:
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        return x, wav.getframerate()


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    if rate == SR:
        return x
    n = int(len(x) * SR / rate)
    pos = np.linspace(0.0, len(x) - 1.0, n)
    idx = pos.astype(np.int64)
    frac = pos - idx
    nxt = np.minimum(idx + 1, len(x) - 1)
    return x[idx] * (1.0 - frac) + x[nxt] * frac


def gen_music(seed: int, seconds: float) -> np.ndarray:
    """Synthetic tonal music: harmonically rich chord progression (saw-based
    with vibrato), deterministic from the seed."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.integers(90, 150))
    beat = 60.0 / bpm
    base = float(rng.choice([196.0, 220.0, 246.9, 261.6]))
    ratios = [1.0, 1.25, 1.5]  # major-ish triad
    t = np.arange(int(seconds * SR)) / SR
    out = np.zeros_like(t)
    for bar in range(int(seconds // beat) + 1):
        start = int(bar * beat * SR)
        if start >= len(t):
            break
        length = min(int(0.9 * beat * SR), len(t) - start)
        f0 = base * ratios[int(rng.integers(0, 3))]
        seg = np.arange(length) / SR
        env = np.minimum(1.0, seg / 0.01) * np.exp(-3.0 * seg / (beat * 0.9))
        vib = 1.0 + 0.004 * np.sin(2 * np.pi * 5.5 * seg)
        wave_seg = np.zeros_like(seg)
        for k, ratio in enumerate((1.0, 2.0, 3.0, 4.0)):
            wave_seg += (0.5 ** k) * np.sin(2 * np.pi * f0 * ratio * vib * seg)
        out[start:start + len(seg)] += env * wave_seg
    peak = float(np.max(np.abs(out))) or 1.0
    return out / peak * 0.5


def gen_tone(seed: int, seconds: float) -> np.ndarray:
    """Synthetic tone / beep: pure or square-ish, with on/off envelope."""
    rng = np.random.default_rng(seed)
    f0 = float(rng.choice([440.0, 660.0, 880.0, 1320.0]))
    t = np.arange(int(seconds * SR)) / SR
    duty = 1.0 if rng.random() < 0.5 else 3.0
    if duty == 1.0:
        sig = np.sin(2 * np.pi * f0 * t)
    else:
        sig = np.where((t % (2 * duty / f0)) < (duty / f0), 1.0, -1.0)
    onsets = np.r_[0.0, np.cumsum(rng.random(t.size) < 0.0004 * t.size / 2.0)]
    onsets = np.unique(np.round(onsets, 3))
    env = np.zeros_like(t)
    for o in onsets:
        i = int(o * SR)
        env[i:i + int(0.25 * SR)] = 1.0
    return sig * env * 0.5


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in list(OUT.glob("*.wav")) + list(OUT.glob("labels.json")):
        stale.unlink()
    labels = []

    # --- 20 speech clips -----------------------------------------------------
    manifest = json.loads((LATENCY / "manifest.json").read_text())
    for entry in manifest:
        src = LATENCY / entry["file"]
        (OUT / entry["file"]).write_bytes(src.read_bytes())
        labels.append({"file": entry["file"], "label": "speech", "kind": "recorded voice",
                       "text": entry["text"]})

    tts = sorted(CORPUS.glob("tts/dict-*.wav"))
    taken = 0
    for p in tts:
        if taken >= 10:
            break
        x, rate = read_wav(p)
        x = resample(x, rate)
        if len(x) < 1.5 * SR:
            continue
        x = x[:int(3.5 * SR)]
        name = f"s-tts-{taken + 1:02d}.wav"
        write_wav(OUT / name, x)
        labels.append({"file": name, "label": "speech", "kind": "TTS read-aloud (bench corpus)",
                       "text": ""})
        taken += 1

    # --- 20 non-speech clips -------------------------------------------------
    n = 0
    for name in ("noise-A.wav", "noise-B.wav"):
        x, rate = read_wav(CORPUS / name)
        x = resample(x, rate)
        third = len(x) // 3
        for part, seg in enumerate((x[:third], x[third:2 * third], x[2 * third:]), 1):
            n += 1
            out_name = f"n{n:02d}-noise-{name[-5]}{part}.wav"
            write_wav(OUT / out_name, seg)
            labels.append({"file": out_name, "label": "non-speech",
                           "kind": "recorded room noise (bench corpus segment)", "text": ""})
    for seed in range(1, 9):
        n += 1
        name = f"n{n:02d}-music-{seed:02d}.wav"
        write_wav(OUT / name, gen_music(1000 + seed, 2.6))
        labels.append({"file": name, "label": "non-speech", "kind": "generated tonal music",
                       "text": ""})
    for seed in range(1, 7):
        n += 1
        name = f"n{n:02d}-tone-{seed:02d}.wav"
        write_wav(OUT / name, gen_tone(2000 + seed, 2.2))
        labels.append({"file": name, "label": "non-speech", "kind": "generated tone/beep",
                       "text": ""})

    (OUT / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.suffix in (".wav", ".json"))
    print(f"{len(labels)} clips, {total / 1e6:.2f} MB total in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
