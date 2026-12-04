#!/usr/bin/env python3
"""vx15: measure local voices (Kokoro, Piper) against edge-tts for Voxa, on this CPU.

For the 12 reply sentences in tests/data/vx15_sentences.txt this measures
edge-tts (what Voxa speaks today, en-IE-EmilyNeural at the Aoife rate 230),
Kokoro-82M through kokoro-onnx and Piper through piper-tts, all on CPU (no GPU):
time to first audio, total synthesis time, real-time factor and peak RSS, once
idle (the typical user: one GPU free for Whisper and the small brain) and,
secondary, while a load generator keeps 4 cores busy (rhY's Strata box, where
Whisper and the small brain run on the CPU).

Each engine and voice runs in its own subprocess, so peak RSS is that child's
own resource.getrusage (interpreter, model and caches included) and a crash in
one engine cannot poison the others. Sentence load and model load are reported
separately; per-sentence timings never include model load.

Run with the eval venv (it carries edge-tts, kokoro-onnx and piper-tts):

    /media/rhy/data/voxa-tts-eval/venv/bin/python tools/voice_bench.py \
        --out /media/rhy/data/voxa-tts-eval/bench-results.tsv \
        --samples /media/rhy/data/voxa-tts-eval/samples

The markdown table in docs/notes/vx15-local-voice-eval.md is written from the
final TSV by hand; the WAV samples are for rhY to listen to, not a gate.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SENTENCES = REPO / "tests" / "data" / "vx15_sentences.txt"
DEFAULT_OUT = Path("/media/rhy/data/voxa-tts-eval/bench-results.tsv")
DEFAULT_SAMPLES = Path("/media/rhy/data/voxa-tts-eval/samples")

# Emily at Voxa rate 230: voxa/speech.py maps rate -> percent with
# round(((rate - 180) / 120) * 50), so rate 230 is "+21%".
EMILY = "en-IE-EmilyNeural"
EMILY_RATE = "+21%"

# The fp32 Kokoro ONNX export vx16b already cached (~311 MB, Apache-2.0);
# voices_merged.npz carries the named style embeddings.
HF_KOKORO = Path(
    "/media/rhy/data/voxa-voice/cache/hf/hub/models--onnx-community--Kokoro-82M-v1.0-ONNX"
    "/snapshots/1939ad2a8e416c0acfeecc08a694d14ef25f2231"
)
KOKORO_MODEL = HF_KOKORO / "onnx" / "model.onnx"
KOKORO_VOICES = HF_KOKORO / "voices" / "voices_merged.npz"
KOKORO_SPEED = 1.2  # ~ +20%, matching Emily at rate 230
KOKORO_LANG = {
    "bf_emma": "en-gb",
    "bf_isabella": "en-gb",
    "bf_alice": "en-gb",
    "bf_lily": "en-gb",
    "af_heart": "en-us",
}

# The best en_GB female voice of the piper voices (dataset "cori"), 109 MB high
# quality. piper length_scale is a duration multiplier, so 1/1.2 matches +20%.
PIPER_MODEL = Path("/media/rhy/data/voxa-tts-eval/piper-voices/en_GB-cori-high.onnx")
PIPER_LENGTH_SCALE = 1.0 / KOKORO_SPEED

# (engine, voice label, kokoro style or piper model, edge voice or None)
ENGINES = (
    ("edge", "emily", None, EMILY),
    ("kokoro", "bf_emma", "bf_emma", None),
    ("kokoro", "bf_isabella", "bf_isabella", None),
    ("kokoro", "bf_alice", "bf_alice", None),
    ("kokoro", "bf_lily", "bf_lily", None),
    ("kokoro", "af_heart", "af_heart", None),
    ("piper", "en_GB-cori-high", str(PIPER_MODEL), None),
)


def float_to_wav_bytes(chunks: list, sample_rate: int) -> bytes:
    import numpy as np

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return out.getvalue()


EDGE_RATE_HZ = 24000  # Edge TTS always delivers 24 kHz


def decode_mp3(mp3: bytes) -> bytes:
    """Decode Edge's MP3 stream to raw signed 16-bit PCM with ffmpeg.

    Raw output because ffmpeg cannot patch a WAV header on a pipe: its streamed
    WAV header claims a bogus length (vx15: 89478 s for one sentence)."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-ar",
            str(EDGE_RATE_HZ),
            "-ac",
            "1",
            "pipe:1",
        ],
        input=bytes(mp3),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')[:200]}")
    return proc.stdout


def pcm_duration(pcm: bytes) -> float:
    return len(pcm) / 2 / EDGE_RATE_HZ


def pcm_to_wav_bytes(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(EDGE_RATE_HZ)
        handle.writeframes(pcm)
    return out.getvalue()


def _word_timing() -> dict:
    """Same boundary probe as voxa/speech.py, so the bench speaks Emily as Voxa does."""
    import edge_tts

    try:
        import inspect

        if "boundary" in inspect.signature(edge_tts.Communicate.__init__).parameters:
            return {"boundary": "WordBoundary"}
    except (TypeError, ValueError):
        pass
    return {}


async def worker_edge(sentences: list, voice: str, sample_dir: Path | None, sample_count: int) -> list:
    import edge_tts

    results = []
    for index, text in enumerate(sentences, 1):
        communicate = edge_tts.Communicate(text, voice, rate=EMILY_RATE, **_word_timing())
        started = time.perf_counter()
        first = None
        mp3 = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                if first is None:
                    first = time.perf_counter() - started
                mp3.extend(chunk["data"])
        total = time.perf_counter() - started
        pcm = decode_mp3(mp3)
        if sample_dir and index <= sample_count:
            wav = pcm_to_wav_bytes(pcm)
            (sample_dir / f"edge-{EMILY}-s{index}.wav").write_bytes(wav)
        results.append({"i": index, "ttfa": first or total, "total": total, "audio": pcm_duration(pcm)})
    return results


async def worker_kokoro(sentences: list, style: str, sample_dir: Path | None, sample_count: int) -> tuple:
    import kokoro_onnx

    load_start = time.perf_counter()
    kokoro = kokoro_onnx.Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    load_s = time.perf_counter() - load_start
    results = []
    for index, text in enumerate(sentences, 1):
        started = time.perf_counter()
        first = None
        chunks: list = []
        async for audio, _ in kokoro.create_stream(
            text, style, speed=KOKORO_SPEED, lang=KOKORO_LANG[style]
        ):
            if first is None:
                first = time.perf_counter() - started
            chunks.append(audio)
        total = time.perf_counter() - started
        audio_s = sum(len(chunk) for chunk in chunks) / 24000  # Kokoro ONNX is 24 kHz
        if sample_dir and index <= sample_count:
            wav = float_to_wav_bytes(chunks, 24000)
            (sample_dir / f"kokoro-{style}-s{index}.wav").write_bytes(wav)
        results.append({"i": index, "ttfa": first or total, "total": total, "audio": audio_s})
    return results, load_s


def worker_piper(sentences: list, model: str, sample_dir: Path | None, sample_count: int) -> tuple:
    from piper import PiperVoice, SynthesisConfig

    load_start = time.perf_counter()
    voice = PiperVoice.load(model)
    load_s = time.perf_counter() - load_start
    config = SynthesisConfig(length_scale=PIPER_LENGTH_SCALE)
    results = []
    for index, text in enumerate(sentences, 1):
        started = time.perf_counter()
        first = None
        chunks: list = []
        sample_rate = 22050
        for chunk in voice.synthesize(text, syn_config=config):
            if first is None:
                first = time.perf_counter() - started
            chunks.append(chunk.audio_float_array)
            sample_rate = chunk.sample_rate
        total = time.perf_counter() - started
        audio_s = sum(len(chunk) for chunk in chunks) / sample_rate
        if sample_dir and index <= sample_count:
            wav = float_to_wav_bytes(chunks, sample_rate)
            (sample_dir / f"piper-en_GB-cori-high-s{index}.wav").write_bytes(wav)
        results.append({"i": index, "ttfa": first or total, "total": total, "audio": audio_s})
    return results, load_s


def run_worker(args: argparse.Namespace) -> int:
    """Measure one engine in its own process; print JSON lines, then the metrics line."""
    import resource

    sentences = [line.strip() for line in Path(args.sentences).read_text().splitlines() if line.strip()]
    sample_dir = Path(args.sample_dir) if args.sample_dir else None
    if sample_dir:
        sample_dir.mkdir(parents=True, exist_ok=True)
    load_s = 0.0
    try:
        if args.engine == "edge":
            results = asyncio.run(worker_edge(sentences, args.edge_voice, sample_dir, args.sample_count))
        elif args.engine == "kokoro":
            results, load_s = asyncio.run(worker_kokoro(sentences, args.style, sample_dir, args.sample_count))
        else:
            results, load_s = worker_piper(sentences, args.style, sample_dir, args.sample_count)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        print(json.dumps({"kind": "error", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    for row in results:
        print(json.dumps({"kind": "sentence", **row}), flush=True)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"kind": "metrics", "load_s": round(load_s, 2), "peak_rss_mb": int(peak_kb / 1024)}))
    return 0


def median(values: list) -> float:
    return round(statistics.median(values), 3)


def run_parent(args: argparse.Namespace) -> int:
    sentences = [line.strip() for line in Path(args.sentences).read_text().splitlines() if line.strip()]
    wanted = set(args.only.split(",")) if args.only else None
    engines = [e for e in ENGINES if wanted is None or f"{e[0]}:{e[1]}" in wanted]
    modes = args.modes.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["mode", "engine", "voice", "model_load_s", "ttfa_med_s", "total_med_s", "rtf", "peak_rss_mb", "note"]
    rows = []
    for mode in modes:
        loadgen = []
        if mode == "load":
            loadgen = [
                subprocess.Popen([sys.executable, "-c", "while True:\n    pass"])
                for _ in range(args.load_cores)
            ]
            time.sleep(1.0)
        load_avg = os_loadavg()
        for engine, label, style, edge_voice in engines:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--engine",
                engine,
                "--sentences",
                str(Path(args.sentences).resolve()),
                "--sample-count",
                str(args.samples_count if args.samples else 0),
            ]
            if style is not None:
                command += ["--style", style]
            if edge_voice is not None:
                command += ["--edge-voice", edge_voice]
            if args.samples:
                command += ["--sample-dir", str(Path(args.samples))]
            proc = subprocess.run(command, capture_output=True, text=True, check=False)
            note = f"loadavg {load_avg:.1f}"
            if engine == "edge":
                note += f" sent {EMILY_RATE} boundary"
            if proc.returncode != 0:
                tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else proc.stdout.strip()[-120:]
                rows.append([mode, engine, label, "-", "-", "-", "-", "-", f"FAILED rc={proc.returncode}: {tail}"])
                continue
            sentences_rows, metrics, failed = [], {}, 0
            for line in proc.stdout.splitlines():
                payload = json.loads(line)
                if payload.get("kind") == "sentence":
                    sentences_rows.append(payload)
                elif payload.get("kind") == "metrics":
                    metrics = payload
                elif payload.get("kind") == "error":
                    failed = 1
                    note += f" {payload['error']}"
            if not sentences_rows or failed:
                rows.append([mode, engine, label, "-", "-", "-", "-", "-", f"FAILED: {note}"])
                continue
            audio_s = sum(row["audio"] for row in sentences_rows)
            total_s = sum(row["total"] for row in sentences_rows)
            rows.append(
                [
                    mode,
                    engine,
                    label,
                    metrics.get("load_s", "-"),
                    median([row["ttfa"] for row in sentences_rows]),
                    median([row["total"] for row in sentences_rows]),
                    round(total_s / audio_s, 3) if audio_s else "-",
                    metrics.get("peak_rss_mb", "-"),
                    f"{note} sentences {len(sentences_rows)}/{len(sentences)}",
                ]
            )
            print(f"{mode:5} {engine:6} {label:16} ok {len(sentences_rows)}/{len(sentences)}", flush=True)
        for proc in loadgen:
            proc.kill()
    with out.open("w") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(str(value) for value in row) + "\n")
    print(f"wrote {out}")
    return 0


def os_loadavg() -> float:
    import os

    return os.getloadavg()[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--samples", default=None, help="directory for the first N WAVs per voice")
    parser.add_argument("--samples-count", type=int, default=2)
    parser.add_argument("--modes", default="idle,load")
    parser.add_argument("--load-cores", type=int, default=4)
    parser.add_argument("--only", default=None, help="comma list of engine:voice to narrow the run")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--engine", default="edge", choices=["edge", "kokoro", "piper"])
    parser.add_argument("--style", default=None)
    parser.add_argument("--edge-voice", default=EMILY)
    parser.add_argument("--sample-dir", default=None)
    parser.add_argument("--sample-count", type=int, default=0)
    args = parser.parse_args()
    return run_worker(args) if args.worker else run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
