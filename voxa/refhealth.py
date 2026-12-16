"""Reference-health episodes: issue #72, tasks vfix12 and vx152a.

While Voxa speaks, her playback reference must be alive: the render tap attached and this
reply's turn rendering audible samples. A reference that is missing (no tap, no turn, no
samples) or silent (the tap attached but the turn measured nothing) for MISSING_SECONDS
leaves attribution with nothing to compare the microphone against - the degraded state that
held every user interruption in the 2026-12-13 session (docs/voxatest/session-20261213-1737/
barge-rhy-session.log: 10 timestamped HOLD events, the held "Open Pluma" among them; the
log's only other "hold" is the dictation transcript "...needed to be put on hold.", which
is text, not an event). This tracker turns that state into ONE reportable episode per
reply: the window logs ``reference-missing``, shows the status and counts it for VoxaTest.

A scheduled gap inside a live turn is NOT a missing reference while it stays inside the
health window: the turn keeps its samples and audible peak, so ``reference_alive`` stays
true and the timer resets. But cumulative samples and peak alone do NOT establish ongoing
reference health (review 2026-12-14): a reference that starts audibly and then stalls keeps
them forever, so freshness is read from the turn's scheduled playback and its last audible
render (voxa/pipeline_mixin.py ``_reference_alive``). A stall past MISSING_SECONDS
accumulates exactly like a reference that never arrived. The clock is injectable so tests
run in microseconds.
"""

from __future__ import annotations

import time
from collections.abc import Callable

MISSING_SECONDS = 3.0
# The same floor the reply-end render-tap report uses for a silent turn (voxa/pipeline_mixin.py).
SILENCE_FLOOR = 1e-3


class ReferenceHealth:
    """One reply's reference health: fires exactly when a missing episode opens."""

    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 missing_seconds: float = MISSING_SECONDS) -> None:
        self._clock = clock
        self._missing_seconds = missing_seconds
        self._missing_since: float | None = None
        self._fired = False

    def reset(self) -> None:
        """A new reply, or a recovered reference: the episode starts over."""
        self._missing_since = None
        self._fired = False

    def note(self, *, speaking: bool, reference_alive: bool) -> bool:
        """Feed one frame's reading; True exactly when this frame opens an episode.

        ``speaking`` is the barge controller's ``speaking_now()``: her voice stays her
        responsibility from the first speak-start until the echo tail. ``reference_alive``
        is the tap attached AND the turn rendering audible samples - a scheduled gap inside
        a live turn keeps both true, so valid silence never accumulates.
        """
        now = self._clock()
        if not speaking:
            self._missing_since = None
            return False
        if reference_alive:
            self.reset()
            return False
        if self._missing_since is None:
            self._missing_since = now
            return False
        if not self._fired and now - self._missing_since >= self._missing_seconds:
            self._fired = True
            return True
        return False