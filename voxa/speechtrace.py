"""Whether Voxa may keep what she hears, for troubleshooting (#215).

Off by default. barge.log then carries timings and lengths, never words, and nothing that was not said to her is
recorded. The switch under Preferences > Help turns it on for one hour, so nobody can forget it.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

SECONDS = 3600.0
# The barge.log fields that hold spoken words.
WORDS = frozenset({"heard", "text", "word", "raw"})


def on(settings, now: float | None = None) -> bool:
    if os.environ.get("VOXA_TRACE_SPEECH") == "1":  # VoxaTest and the live checks
        return True
    left = float(getattr(settings, "trace_speech_until", 0.0) or 0.0) - (time.time() if now is None else now)
    return 0.0 < left <= SECONDS  # a clock set back must not leave it on


def without_words(fields: dict) -> dict:
    return {key: f"({len(str(value).split())} words)" if key in WORDS else value for key, value in fields.items()}


def clean_up(folder: Path) -> int:
    """Remove kept clips, and the log lines from the same time: those of a finished troubleshooting hour, and
    those Voxa 0.1.14 and earlier made for everybody."""
    count = 0
    for clip in folder.glob("ignored-*.wav"):
        try:
            clip.unlink()
            count += 1
        except OSError:
            logging.warning("could not delete %s", clip)
    if count:
        try:
            (folder / "barge.log").write_text("", encoding="utf-8")
        except OSError:
            logging.warning("could not empty barge.log")
    return count
