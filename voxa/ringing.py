"""The ring of an alarm (#240): three soft notes that Voxa makes herself, louder each time until somebody answers."""

from __future__ import annotations

import io
import math
import wave
from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np

RATE = 24000
EVERY_SECONDS = 5  # the chime takes 1.6: in the rest she can hear "stop"
RINGS = 60  # five minutes
STILL_FRESH = timedelta(minutes=10)  # an alarm that Voxa slept through is told, not rung hours later
_NOTES = (659.3, 784.0, 987.8)


def chime(level: float) -> bytes:
    """One ring as a WAV file; ``level`` 0 to 1."""
    t = np.arange(int(RATE * 1.6)) / RATE
    sound = np.zeros_like(t)
    for number, note in enumerate(_NOTES):
        since = np.maximum(t - 0.28 * number, 0.0)
        tone = np.sin(math.tau * note * since) + 0.35 * np.sin(math.tau * 2 * note * since)
        sound += np.minimum(since / 0.01, 1.0) * np.exp(-3.5 * since) * tone
    file = io.BytesIO()
    with wave.open(file, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes((32767 * level * sound / np.abs(sound).max()).astype("<i2").tobytes())
    return file.getvalue()


def alarm_phrase(now: datetime) -> str:
    part = "morning" if 4 <= now.hour < 12 else "afternoon" if 12 <= now.hour < 18 else "evening"
    return f"Good {part}. It's {now.strftime('%I:%M %p').lstrip('0')}."


class Ringer:
    """Rings until ``stop``. ``after`` and ``forget`` are GLib's timeout functions; ``allowed`` is asked before each ring."""

    def __init__(self, play: Callable[[bytes], object], after: Callable[..., int], forget: Callable[[int], object],
                 allowed: Callable[[], bool]) -> None:
        self._play, self._after, self._forget, self._allowed = play, after, forget, allowed
        self._ended: Callable[[], object] = lambda: None
        self._source, self._rung = 0, 0
        self._unanswered = False

    @property
    def ringing(self) -> bool:
        return bool(self._source)

    def start(self, ended: Callable[[], object] = lambda: None) -> None:
        """``ended`` is called when somebody stops it."""
        self.stop()
        self._rung, self._unanswered, self._ended = 0, True, ended
        self._source = self._after(EVERY_SECONDS, self._ring)
        self._ring()

    def _ring(self) -> bool:
        if not self._allowed():
            self._source = 0
            return False
        self._play(chime(min(1.0, 0.2 + 0.1 * self._rung)))
        self._rung += 1
        if self._rung >= RINGS:
            self._source = 0
        return bool(self._source)

    def stop(self) -> None:
        was, self._source = self._source, 0
        if was:
            self._forget(was)
            self._ended()

    def answered(self) -> bool:
        """Somebody spoke: end the ring. True for the first words after it began."""
        self.stop()
        was, self._unanswered = self._unanswered, False
        return was
