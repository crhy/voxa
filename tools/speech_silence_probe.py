#!/usr/bin/env python3
"""Measure the longest silence inside a piece of Voxa speech.

Task vx10: rhY hears "REALLY long" pauses *inside* a spoken reply (~20 s) even though Voxa
leaves no gap *between* pieces.  The pauses are inside a single edge-tts utterance: a piece can
run 9-18 s and carry markup such as a source tag "(SpacedFacts1226.md:15)", stray quote marks and
blank lines between sentences.  edge-tts turns those into long low-level gaps.

This tool synthesizes text through Voxa's own edge-tts path
(:meth:`voxa.speech.SpeechService._fetch_to_file`), decodes the MP3 to PCM and reports the longest
run whose RMS stays below ``SILENCE_DBFS`` for at least ``SILENCE_SECONDS``.  The detector is a
plain function so tests can run it over synthetic audio with no network and no TTS.
"""

from __future__ import annotations

import argparse
import array
import math
import subprocess
import sys
from pathlib import Path

# A silence is a stretch whose windowed RMS is below -45 dBFS; a pause only bothers the ear once
# it lasts at least 0.7 s (the task's threshold).
SILENCE_DBFS = -45.0
SILENCE_SECONDS = 0.7
FRAME_MS = 10.0  # the analysis window; 10 ms is shorter than any real pause but longer than noise.
FULL_SCALE = 32767.0


def dbfs(rms_linear: float) -> float:
    """A 16-bit RMS magnitude in dBFS (full scale = 0 dBFS)."""
    if rms_linear <= 0.0:
        return -float("inf")
    return 20.0 * math.log10(rms_linear / FULL_SCALE)


def longest_silence(samples, sample_rate: int, *,
                    silence_dbfs: float = SILENCE_DBFS, frame_ms: float = FRAME_MS):
    """(longest_seconds, total_silence_seconds) of the longest run of silent frames.

    ``samples`` is 16-bit PCM: raw ``bytes`` or a sequence of signed ints. A frame is silent when
    its RMS is below ``silence_dbfs``. The returned duration is the longest consecutive run of
    silent frames divided by the sample rate (a run shorter than one frame is 0.0).
    """
    if isinstance(samples, (bytes, bytearray, memoryview)):
        data = array.array("h", bytes(samples))
    else:
        data = array.array("h", samples)
    if sample_rate <= 0 or not data:
        return (0.0, 0.0)
    frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    threshold = FULL_SCALE * (10.0 ** (silence_dbfs / 20.0))
    longest = run = 0
    for start in range(0, len(data) - frame + 1, frame):
        window = data[start:start + frame]
        mean_sq = sum(int(s) * int(s) for s in window) / frame
        rms = math.sqrt(mean_sq)
        if rms < threshold:
            run += frame
            if run > longest:
                longest = run
        else:
            run = 0
    return (longest / sample_rate, longest / sample_rate)


def decode_to_pcm(audio_path: str, sample_rate: int = 24000) -> tuple[bytes, int]:
    """Decode any audio file to mono 16-bit PCM at ``sample_rate`` using ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", audio_path, "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True,
        check=True,
    )
    return proc.stdout, sample_rate


def synthesize(text: str, voice: str = "en-US-AriaNeural", rate: int = 180) -> str:
    """Synthesize ``text`` through Voxa's real edge-tts path; return the MP3 path."""
    from voxa.speech import SpeechService, _run_quietly  # local: needs the venv / edge_tts

    service = SpeechService()
    path, _words = _run_quietly(service._fetch_to_file(text, rate, voice, lambda: False))
    if not path:
        raise RuntimeError("edge-tts returned no audio")
    return path


def measure(text: str, voice: str = "en-US-AriaNeural", rate: int = 180,
            sample_rate: int = 24000) -> dict:
    """Full pipeline: synthesize, decode, and report the longest internal silence."""
    mp3 = synthesize(text, voice, rate)
    try:
        pcm, rate_hz = decode_to_pcm(mp3, sample_rate)
    finally:
        Path(mp3).unlink(missing_ok=True)
    longest, _total = longest_silence(pcm, rate_hz)
    return {"longest_silence": longest, "audio_bytes": len(pcm), "sample_rate": rate_hz}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the longest silence inside a spoken piece.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="a single piece of text to synthesize")
    group.add_argument("--file", type=Path, help="a file whose text to synthesize")
    parser.add_argument("--voice", default="en-US-AriaNeural")
    parser.add_argument("--rate", type=int, default=180)
    args = parser.parse_args(argv)
    text = args.text if args.text is not None else args.file.read_text()
    result = measure(text, args.voice, args.rate)
    verdict = "SILENT" if result["longest_silence"] > SILENCE_SECONDS else "ok"
    print(f"longest_silence={result['longest_silence']:.2f}s ({verdict}) "
          f"threshold={SILENCE_SECONDS}s@{SILENCE_DBFS}dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
