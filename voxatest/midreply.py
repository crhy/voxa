"""Mid-reply pauses per reply (issue #147): count and attribute the stops inside one reply.

Voxa "still pauses mid sentence too often". A reply is one turn: a ``request`` line opens it and a
``reply-end`` line closes it. Inside that span the reply path can interrupt her speech in four ways,
and this module counts each one and says which it was:

* ``chunk-wait`` - a gap longer than :data:`PAUSE_THRESHOLD_S` between one spoken piece's
  ``speak-end`` and the next piece's ``speak-start``. The pump had nothing queued to play next, so
  the reply path was waiting. ``detail["subcause"]`` reads the ``speak-end`` state: ``pump-delay``
  when ``next_ready=True`` (the next piece was already synthesized, so the wait is a thread or
  scheduling delay) and ``model-or-tts-wait`` when ``next_ready=False`` (the model's next text or its
  synthesis had not arrived).
* ``interruption`` - a ``yield`` event while she was speaking that stopped her for a REAL second
  source: a genuine user interruption. Attributed from the #149 echo chain - the onset frame's
  level towers over the echo the gate learned (``gate-open`` ``echo=``), or the candidate judged
  after the yield reads ``source='user'``.
* ``own-echo`` - a ``yield`` event whose audio was her OWN reply reaching the microphone, not a
  second source. The #149 chain says so when the onset frame's level sits below the learned echo
  (``gate-open`` ``echo=`` above the ``onset`` ``level=``), or the candidate judged after the yield
  reads ``source='echo'``. This is the false mid-sentence stop issue #147 is about.
* ``engine-stall`` - a ``mainloop_stall`` longer than :data:`PAUSE_THRESHOLD_S` inside the reply. The
  GLib main loop blocked, so nothing - level sampling, the gate, the pump - ran during it.

A ``yield`` is a stop, not a gap: it ends the reply, so it is counted whatever its length, and
attributed to ``interruption`` or ``own-echo`` by the #149 evidence above. The chunk-wait and
engine-stall counts are thresholded at 400 ms. The headline number is the total interruptions per
reply; ``summarize`` also breaks them down by cause so a reader can see which of the four the reply
path actually produced.

Usage: ``python3 -m voxatest.midreply LOG [LOG ...]``
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field

#: A mid-reply interruption is only counted at or above this length, except ``barge-yield`` (a stop).
PAUSE_THRESHOLD_S = 0.400

_REQUEST = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) request\b")
_REPLY_END = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) reply-end\b")
_SPEAK_START = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) speak-start path='(?P<path>[\w-]+)'(?: t=(?P<t>[\d.]+))?"
)
_SPEAK_END = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) speak-end t=(?P<t>[\d.]+) queued=(?P<queued>\d+) next_ready=(?P<ready>\w+)"
)
_YIELD = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) yield generation=(?P<gen>\d+) .*?margin_db=(?P<margin>[\d.]+) "
    r"audible_seconds=(?P<audible>[\d.]+)"
)
_STALL = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) mainloop_stall duration=(?P<dur>[\d.]+)s\b")
# The #149 echo chain's per-frame readings, used to attribute a yield to a cause.
_GATE_OPEN = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) gate-open .*?echo=(?P<echo>[\d.]+)")
_ONSET = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) onset .*?level=(?P<level>[\d.]+)")
_WORDS = re.compile(
    r"^(\d\d:\d\d:\d\d\.\d+) words .*?source='(?P<source>\w+)'")


@dataclass
class Pause:
    """One mid-reply interruption: its cause, its length in seconds, and the evidence."""

    kind: str
    seconds: float
    detail: dict = field(default_factory=dict)


@dataclass
class Reply:
    """One turn (``request`` .. ``reply-end``) and the interruptions found inside it."""

    index: int
    pauses: list[Pause] = field(default_factory=list)

    @property
    def paused(self) -> bool:
        return bool(self.pauses)


def _attribute_yield(pending: list[Pause], echo: float | None, level: float | None) -> None:
    """Decide the cause of yields still awaiting their words verdict, from the #149 readings.

    The onset frame's level against the echo the gate learned: a microphone below the learned echo
    is her own reply (``own-echo``); above it, a real second source (``interruption``). The candidate
    judged after the yield overrides this when it has a source: ``source='echo'`` is her own,
    ``source='user'`` is a real interruption.
    """
    for pause in pending:
        if echo is not None and level is not None and level < echo:
            pause.kind = "own-echo"
        else:
            pause.kind = "interruption"


def mid_reply_pauses(lines: Iterable[str]) -> list[Reply]:
    """Split a ``barge.log`` into replies and find every mid-reply interruption in each.

    A ``request`` opens a reply and a ``reply-end`` closes it. A log can start mid-turn, so a yield
    or stall that arrives before any request still opens a reply of its own: a genuine mid-sentence
    stop is never dropped for want of the request line above it.
    """
    replies: list[Reply] = []
    current: Reply | None = None
    # speak-end events waiting for the next piece's speak-start, per reply
    pending_end: dict | None = None
    # The #149 echo readings of the current reply, and the yields awaiting their words verdict.
    last_echo: float | None = None
    last_level: float | None = None
    pending_yields: list[Pause] = []
    index = 0

    def open_reply() -> Reply:
        nonlocal current, index, last_echo, last_level, pending_yields
        if current is None:
            current = Reply(index=index)
            replies.append(current)
            index += 1
            last_echo = None
            last_level = None
            pending_yields = []
        return current

    def close_reply() -> None:
        nonlocal current, pending_end, last_echo, last_level, pending_yields
        _attribute_yield(pending_yields, last_echo, last_level)
        current = None
        pending_end = None
        last_echo = None
        last_level = None
        pending_yields = []

    for line in lines:
        if _REQUEST.match(line):
            current = Reply(index=index)
            replies.append(current)
            index += 1
            pending_end = None
            last_echo = None
            last_level = None
            pending_yields = []
            continue
        if _REPLY_END.match(line):
            close_reply()
            continue
        m = _SPEAK_END.match(line)
        if m:
            if current is not None:
                pending_end = {
                    "t": float(m.group("t")),
                    "queued": int(m.group("queued")),
                    "ready": m.group("ready") == "True",
                }
            continue
        m = _SPEAK_START.match(line)
        if m:
            if m.group("path") == "piece" and current is not None and pending_end is not None:
                gap = float(m.group("t") or 0.0) - pending_end["t"]
                if gap > PAUSE_THRESHOLD_S:
                    current.pauses.append(Pause(
                        kind="chunk-wait",
                        seconds=round(gap, 3),
                        detail={
                            "subcause": "pump-delay" if pending_end["ready"] else "model-or-tts-wait",
                            "queued_at_end": pending_end["queued"],
                        },
                    ))
                pending_end = None
            continue
        m = _GATE_OPEN.match(line)
        if m:
            if current is not None:
                last_echo = float(m.group("echo"))
            continue
        m = _ONSET.match(line)
        if m:
            if current is not None:
                last_level = float(m.group("level"))
            continue
        m = _WORDS.match(line)
        if m:
            if current is not None and pending_yields:
                # The candidate judged after the yield names its source: that is the attribution.
                source = m.group("source")
                for pause in pending_yields:
                    pause.kind = "own-echo" if source == "echo" else "interruption"
                    pause.detail["words_source"] = source
                pending_yields = []
            continue
        m = _YIELD.match(line)
        if m:
            reply = open_reply()
            pause = Pause(
                kind="interruption",  # provisional; the #149 evidence below and the words decide
                seconds=round(float(m.group("audible")), 3),
                detail={
                    "generation": int(m.group("gen")),
                    "margin_db": float(m.group("margin")),
                },
            )
            reply.pauses.append(pause)
            pending_yields.append(pause)
            pending_end = None
            continue
        m = _STALL.match(line)
        if m:
            duration = float(m.group("dur"))
            if duration > PAUSE_THRESHOLD_S:
                open_reply().pauses.append(Pause(
                    kind="engine-stall",
                    seconds=round(duration, 3),
                    detail={"duration_s": duration},
                ))
            continue
    if current is not None:
        _attribute_yield(pending_yields, last_echo, last_level)
    return replies


def summarize(replies: list[Reply]) -> dict:
    """Totals and the per-reply rate, broken down by cause."""
    by_cause = {"chunk-wait": 0, "interruption": 0, "own-echo": 0, "engine-stall": 0}
    subcauses: dict[str, int] = {}
    total = 0
    paused = 0
    for reply in replies:
        if reply.paused:
            paused += 1
        for pause in reply.pauses:
            total += 1
            by_cause[pause.kind] = by_cause.get(pause.kind, 0) + 1
            if pause.kind == "chunk-wait":
                subcauses[pause.detail["subcause"]] = subcauses.get(pause.detail["subcause"], 0) + 1
    return {
        "replies": len(replies),
        "paused_replies": paused,
        "pauses": by_cause,
        "chunk_subcauses": subcauses,
        "total": total,
        "per_reply": round(total / len(replies), 4) if replies else 0.0,
    }


def format_summary(summary: dict) -> str:
    """The metric in words, for a report line or a CLI run."""
    causes = summary["pauses"]
    breakdown = ", ".join(f"{name} {count}" for name, count in sorted(causes.items()))
    subcauses = summary.get("chunk_subcauses") or {}
    sub = f" ({', '.join(f'{k} {v}' for k, v in sorted(subcauses.items()))})" if subcauses else ""
    return (
        f"{summary['replies']} replies, {summary['total']} mid-reply interruptions "
        f"({summary['per_reply']:.2f} per reply): {breakdown}{sub}; "
        f"{summary['paused_replies']} replies paused."
    )


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python3 -m voxatest.midreply LOG [LOG ...]", file=sys.stderr)
        return 2
    grand: list[Reply] = []
    for path in argv[1:]:
        with open(path, encoding="utf-8", errors="replace") as handle:
            replies = mid_reply_pauses(handle.readlines())
        grand.extend(replies)
        print(f"{path}: {format_summary(summarize(replies))}")
    if len(argv) > 2:
        print(f"TOTAL: {format_summary(summarize(grand))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))