"""Per-turn stage accounting for voice latency (issue #69, task vspeed1).

One spoken turn runs through stages - VAD end, endpoint, STT done, route/tool/model
done, first PCM delivered, estimated sink playback, reply end - on different threads
with different clocks in between. This joins them under ONE turn ID so a report can
say where the milliseconds went, and keeps every within-reply silence it was handed.

Pure Python: no GTK, no host access. The marks are monotonic timestamps; the joined
result is whole milliseconds. A software delivery timestamp (the sink probe) runs
before the sink synchronizes with its clock: it is not physical audibility. The
``sink_playback`` mark carries an explicit basis label (``SINK_BASIS_ESTIMATED``):
a scheduled-time estimate computed from the pipeline's own clocks, never a physical
speaker measurement (task vspeed2r).
"""

from __future__ import annotations

import threading
import time
from typing import Any

__all__ = ["STAGES", "INTERVALS", "StageJournal", "GAP_REPORT_THRESHOLD_S", "GAP_TARGET_S",
           "SINK_BASIS_ESTIMATED"]

#: What the ``sink_playback`` mark is: the sink probe's scheduled-time estimate - the
#: buffer's PTS through its segment, the pipeline's base time, configured latency and
#: clock (voxa.timeline.scheduled_audible_time). A mark proven by physical loopback
#: capture would carry "measured" and nothing here produces it yet (task vspeed2r).
SINK_BASIS_ESTIMATED = "estimated"

#: The stages of one turn, in order. Every stage is optional: a turn that was held,
#: cancelled or never spoke simply lacks the later marks.
STAGES = (
    "vad_end",
    "endpoint",
    "stt_done",
    "route_done",
    "first_pcm",
    "sink_playback",
    "reply_end",
)

#: The reported intervals: each neighbouring pair plus the headline spans.
#: ``vad_first_pcm_ms`` is end-of-speech to first PCM delivery (software);
#: ``vad_sink_ms`` is end-of-speech to the estimated sink playback instant.
INTERVALS = (
    ("vad_endpoint_ms", "vad_end", "endpoint"),
    ("endpoint_stt_ms", "endpoint", "stt_done"),
    ("stt_route_ms", "stt_done", "route_done"),
    ("route_first_pcm_ms", "route_done", "first_pcm"),
    ("first_pcm_sink_ms", "first_pcm", "sink_playback"),
    ("vad_first_pcm_ms", "vad_end", "first_pcm"),
    ("vad_sink_ms", "vad_end", "sink_playback"),
    ("vad_reply_end_ms", "vad_end", "reply_end"),
)

#: Silences the report counts against the mid-reply targets (issue #69).
GAP_REPORT_THRESHOLD_S = 0.25
GAP_TARGET_S = 0.3

#: A reply is streamed piece by piece; a runaway log line is worse than a lost gap.
MAX_GAPS = 32


class StageJournal:
    """Thread-safe stage marks for one open turn, joined by a turn ID.

    ``begin()`` opens a turn and drops any unfinished one (a barge-in starts a new
    utterance; the old reply's late end must not file under the new turn - callers
    compare ``generation``). ``mark()`` is first-wins per stage. ``note_silence()``
    collects within-reply silences. ``close()`` computes the joined milliseconds and
    returns the record fields, or ``None`` when no turn was open.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._open = False
        self._turn_id = ""
        self._marks: dict[str, float] = {}
        self._gaps: list[float] = []
        self._meta: dict[str, str] = {}

    @property
    def generation(self) -> int:
        """The current turn's generation; changes on every ``begin()``."""
        with self._lock:
            return self._generation

    def has_open_turn(self) -> bool:
        with self._lock:
            return self._open

    def begin(self, turn_id: str = "") -> int:
        """Open a new turn under a fresh generation; an unfinished one is dropped."""
        with self._lock:
            self._generation += 1
            self._open = True
            self._turn_id = turn_id or f"t{self._generation}-{int(time.time() * 1000)}"
            self._marks = {}
            self._gaps = []
            self._meta = {}
            return self._generation

    def mark(self, stage: str, when: float | None = None, generation: int | None = None) -> bool:
        """Record one stage timestamp; the first mark of a stage wins.

        Returns False when the stage is already marked, no turn is open, or the
        caller's ``generation`` is stale (a replaced reply).
        """
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if not self._open or stage in self._marks:
                return False
            self._marks[stage] = time.monotonic() if when is None else when
            return True

    def has_stage(self, stage: str) -> bool:
        with self._lock:
            return stage in self._marks

    def note_silence(self, seconds: float, generation: int | None = None) -> None:
        """Record one within-reply silence (a delivery gap or a chunk transition)."""
        if not seconds > 0:
            return
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if not self._open or len(self._gaps) >= MAX_GAPS:
                return
            self._gaps.append(seconds)

    def set_meta(self, key: str, value: str) -> None:
        """Attach one report field (hardware, model, warm state) to the open turn."""
        with self._lock:
            if self._open:
                self._meta[key] = str(value)

    def close(self, generation: int | None = None) -> dict[str, Any] | None:
        """Compute the joined stage milliseconds and close the turn.

        ``None`` when no turn was open, nothing was marked, or the caller's
        ``generation`` is stale (a barge-in replaced the turn: its late end must
        not file under the newer one). The returned dict has ``turn``, ``timings``
        (ms per interval plus the gap counts), ``gaps`` (the raw silences in
        seconds) and ``meta``.
        """
        with self._lock:
            if not self._open:
                return None
            if generation is not None and generation != self._generation:
                return None
            self._open = False
            marks = dict(self._marks)
            gaps = list(self._gaps)
            meta = dict(self._meta)
            turn_id = self._turn_id
        if not marks:
            return None
        timings: dict[str, int] = {}
        for name, start, end in INTERVALS:
            t0 = marks.get(start)
            t1 = marks.get(end)
            if t0 is not None and t1 is not None:
                timings[name] = int((t1 - t0) * 1000)
        over_report = [g for g in gaps if g > GAP_REPORT_THRESHOLD_S]
        over_target = [g for g in gaps if g > GAP_TARGET_S]
        if over_report:
            timings["gaps_over_250ms"] = len(over_report)
        if over_target:
            timings["gaps_over_300ms"] = len(over_target)
        if gaps:
            timings["max_gap_ms"] = int(max(gaps) * 1000)
        return {
            "turn": turn_id,
            "timings": timings,
            "gaps": [round(g, 3) for g in gaps],
            "meta": meta,
        }
