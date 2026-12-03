#!/usr/bin/env python3
"""Build the turn_end fixture set for the Jev-Tiny vs Smart Turn eval (task vj01).

COMPLETE clips are the 10 read-aloud questions from tests/fixtures/latency/.
INCOMPLETE clips are mid-sentence cuts at a word boundary, synthesized with
espeak-ng (the 10 extra phrases the task asks for), resampled to 16 kHz mono,
peak-matched to the latency WAVs and padded with 350 ms of trailing silence so
the probe sees the 250 ms of VAD silence it would ride on in the app.

Rewrites tests/fixtures/turn_end/ (WAVs + labels.json) from scratch.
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
OUT = REPO / "tests" / "fixtures" / "turn_end"
SR = 16000
TAIL_SILENCE_MS = 350.0

# The 10 incomplete phrases: every one ends mid-sentence at a word boundary.
# The first two are the example phrases from task vj01.
# Five public clips from the Smart Turn v3.2 dataset (CC-BY-4.0, pipecat-ai)
# that the Jev-Tiny SDK ships as its turn_completion tutorial records; the
# targets come from the SDK's samples.jsonl (1.0 complete / 0.0 incomplete).
TUTORIAL_CLIPS = [
    ("st01-smartturn-2e43.wav", "f6bcaeb0ba76bc35d427c459.wav",
     "f6bcaeb0ba76bc35d427c45922a5081db67aa148e34771ab5862cb483daee9ea", "complete"),
    ("st02-smartturn-1381.wav", "1954ae4c3f2bab111ac99030.wav",
     "1954ae4c3f2bab111ac9903080152a8a144b9a5d6649fc6c38deeaa8de8faf4f", "complete"),
    ("st03-smartturn-d33d.wav", "825d60da328ce53116825efa.wav",
     "825d60da328ce53116825efa022113319b23ddf4767fea60344010a657714e0c", "incomplete"),
    ("st04-smartturn-2b70.wav", "813ba18035a576f00a056c7e.wav",
     "813ba18035a576f00a056c7ecbdcbc33356887f455a66ac429478a56372cd777", "incomplete"),
    ("st05-smartturn-2e99.wav", "2eefebf3d839810a1d9f0847.wav",
     "2eefebf3d839810a1d9f084728de07eb083b4de3e508b1e6bd80c35c02387248", "complete"),
]
TUTORIAL_URL = ("https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/"
                "examples/audios/tasks/{}")

INCOMPLETE_TEXTS = [
    ("e01-set-a-timer-for.wav", "set a timer for"),
    ("e02-whats-the-weather-in.wav", "what's the weather in"),
    ("e03-convert-ten-miles-to.wav", "convert ten miles to"),
    ("e04-how-tall-is-mount.wav", "how tall is mount"),
    ("e05-whats-the-capital-of.wav", "what's the capital of"),
    ("e06-how-much-battery-is.wav", "how much battery is"),
    ("e07-who-wrote-the-play.wav", "who wrote the play"),
    ("e08-what-time-is.wav", "what time is"),
    ("e09-play-the-latest-episode-of.wav", "play the latest episode of"),
    ("e10-turn-off-the-lights-and.wav", "turn off the lights and"),
]


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


def resample_to_sr(samples: np.ndarray, rate: int) -> np.ndarray:
    """Linear-interpolation resample to 16 kHz (good enough for fixtures)."""
    n = int(len(samples) * SR / rate)
    pos = np.linspace(0.0, len(samples) - 1.0, n)
    idx = pos.astype(np.int64)
    frac = pos - idx
    nxt = np.minimum(idx + 1, len(samples) - 1)
    return samples[idx] * (1.0 - frac) + samples[nxt] * frac


def espeak_wav(text: str) -> np.ndarray:
    proc = subprocess.run(["espeak-ng", "-v", "en-us", "-s", "160", "--stdout", text],
                          check=True, capture_output=True)
    with wave.open(__import__("io").BytesIO(proc.stdout)) as wav:
        rate = wav.getframerate()
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    if rate != SR:
        raw = resample_to_sr(raw, rate)
    return raw


def add_dataset_clips(labels: list[dict]) -> None:
    """Balanced real-utterance anchor: short clips from the Smart Turn v3.2
    TEST split (CC-BY-4.0) that no shipped model was trained on. Downloads the
    first parquet shard of that split into the bench cache and reads rows with
    pyarrow. Needs the bench venv (huggingface_hub + pyarrow + soundfile)."""
    import io

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    shard = hf_hub_download(
        repo_id="pipecat-ai/smart-turn-data-v3.2-test", repo_type="dataset",
        filename="data/train-00000-of-00010.parquet",
        cache_dir=str(REPO / ".voxa-bench" / "hf_cache"))
    columns = ["audio", "id", "endpoint_bool", "midfiller", "endfiller",
               "spoken_text", "dataset", "language"]
    want = {"complete": 8, "incomplete": 8}
    got = 0
    par = pq.ParquetFile(shard)
    seen = 0
    for rg in range(par.metadata.num_row_groups):
        if want["complete"] <= 0 and want["incomplete"] <= 0:
            break
        table = par.read_row_group(rg, columns=columns)
        for row in table.to_pylist():
            if want["complete"] <= 0 and want["incomplete"] <= 0:
                break
            audio = row["audio"] or {}
            data = audio.get("bytes")
            if not data:
                continue
            try:
                import soundfile as sf
                samples, rate = sf.read(io.BytesIO(data), dtype="int16")
            except Exception:  # noqa: BLE001 - only plain 16k mono WAVs pass
                continue
            if rate != 16000:
                continue
            pcm = np.asarray(samples, dtype=np.float64)
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            duration = len(pcm) / 16000
            label = "complete" if row["endpoint_bool"] else "incomplete"
            if (duration < 1.0 or duration > 3.0 or row["midfiller"] or row["endfiller"]
                    or want[label] <= 0):
                continue
            want[label] -= 1
            got += 1
            name = f"ds{got:02d}-{str(row['id'])[:8]}.wav"
            write_wav(OUT / name, pcm / 32768.0)
            labels.append({"file": name, "label": label, "text": str(row.get("spoken_text") or ""),
                           "source": f"pipecat-ai/smart-turn-data-v3.2-test (CC-BY-4.0) "
                                     f"id={row['id']} dataset={row.get('dataset')} "
                                     f"language={row.get('language')}"})
            seen += 1
    if got == 0:
        raise RuntimeError("found no usable clips in the smart-turn-data-v3.2-test shard")
    print(f"{seen} dataset clips picked from the first v3.2-test shard")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in list(OUT.glob("*.wav")) + list(OUT.glob("labels.json")):
        stale.unlink()
    labels = []

    manifest = json.loads((LATENCY / "manifest.json").read_text())
    for entry in manifest:
        src = LATENCY / entry["file"]
        dst = OUT / entry["file"]
        dst.write_bytes(src.read_bytes())
        with wave.open(str(dst)) as wav:
            assert wav.getframerate() == SR and wav.getnchannels() == 1, entry["file"]
        labels.append({"file": entry["file"], "label": "complete",
                       "text": entry["text"], "source": "tests/fixtures/latency"})

    # Match the loudness of the real clips (they peak near 0.65-0.7).
    target_peak = 0.66
    for name, text in INCOMPLETE_TEXTS:
        raw = espeak_wav(text)
        peak = float(np.max(np.abs(raw))) if len(raw) else 0.0
        if peak > 0:
            raw = raw * (target_peak / peak)
        pad = np.zeros(int(TAIL_SILENCE_MS / 1000.0 * SR))
        write_wav(OUT / name, np.concatenate([raw, pad]))
        labels.append({"file": name, "label": "incomplete", "text": text,
                       "source": f"espeak-ng en-us cut at word boundary: '{text}'"})

    add_dataset_clips(labels)

    import hashlib
    import urllib.request

    for name, upstream, sha, label in TUTORIAL_CLIPS:
        dst = OUT / name
        if not dst.exists():
            raw = urllib.request.urlopen(TUTORIAL_URL.format(upstream), timeout=60).read()
            if hashlib.sha256(raw).hexdigest() != sha or len(raw) > 2_000_000:
                raise RuntimeError(f"download of {upstream} failed sha256 check")
            dst.write_bytes(raw)
        labels.append({"file": name, "label": label, "text": "",
                       "source": "Smart Turn v3.2 dataset (CC-BY-4.0, pipecat-ai) via "
                                 "Qwen-Audio-Jev turn_completion tutorial"})

    (OUT / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.suffix in (".wav", ".json"))
    print(f"{len(labels)} clips, {total/1e6:.2f} MB total in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
