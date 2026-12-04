"""vx10: the silence detector of tools/speech_silence_probe.py, run over synthetic audio with no
network and no TTS. A silence is a window whose RMS is below -45 dBFS; the tool reports the longest
such run so the task can compare pieces before and after the fix.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

from tools.speech_silence_probe import (
    FRAME_MS,
    SILENCE_DBFS,
    SILENCE_SECONDS,
    decode_to_pcm,
    longest_silence,
)

RATE = 24000


def _tone(seconds: float, amplitude: int = 12000) -> list[int]:
    return [
        int(amplitude * math.sin(2 * math.pi * 220 * t / RATE))
        for t in range(int(RATE * seconds))
    ]


def _quiet(seconds: float) -> list[int]:
    return [0] * int(RATE * seconds)


def test_longest_pause_is_reported() -> None:
    pcm = _tone(1.0) + _quiet(1.2) + _tone(0.5)
    longest, _total = longest_silence(pcm, RATE)
    assert longest > SILENCE_SECONDS
    assert abs(longest - 1.2) < FRAME_MS / 1000.0


def test_short_pause_is_not_long_enough_to_bother_the_ear() -> None:
    pcm = _tone(1.0) + _quiet(0.3) + _tone(1.0)
    longest, _total = longest_silence(pcm, RATE)
    assert longest < SILENCE_SECONDS


def test_detector_accepts_raw_bytes() -> None:
    import array

    samples = _tone(0.5) + _quiet(0.9) + _tone(0.5)
    raw = array.array("h", samples).tobytes()
    longest, _total = longest_silence(raw, RATE)
    assert abs(longest - 0.9) < 2 * FRAME_MS / 1000.0


def test_all_quiet_audio_is_all_silence() -> None:
    longest, _total = longest_silence(_quiet(1.0), RATE)
    assert abs(longest - 1.0) < FRAME_MS / 1000.0


def test_decode_to_pcm_decodes_real_audio() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "tone.mp3"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1", "-b:a", "64k", str(src)],
            check=True,
        )
        pcm, rate = decode_to_pcm(str(src), RATE)
    assert rate == RATE
    assert pcm and longest_silence(pcm, rate)[0] < SILENCE_SECONDS


def test_thresholds_are_the_task_constants() -> None:
    assert SILENCE_DBFS == -45.0
    assert SILENCE_SECONDS == 0.7
