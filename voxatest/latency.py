"""Latency reporting for voice commands."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from voxa.agent.actionlog import ActionLog

STAGES = (
    "transcribe_ms",
    "route_ms",
    "act_ms",
    "first_token_ms",
    "to_speech_ms",
    "total_ms",
)

#: The joined per-turn intervals of the stage journal (issue #69, task vspeed1),
#: as written by the window's ``route="stage"`` action-log records.
STAGE_INTERVALS = (
    "vad_endpoint_ms",
    "endpoint_stt_ms",
    "stt_route_ms",
    "route_first_pcm_ms",
    "first_pcm_sink_ms",
    "vad_first_pcm_ms",
    "vad_sink_ms",
    "vad_reply_end_ms",
    "max_gap_ms",
)


def load_records(path: Path | None, last: int | None) -> list[dict[str, Any]]:
    """Read action-log records, keeping only the most recent `last`."""
    return ActionLog(path).read(limit=last)


def latency_report(records: list[dict]) -> dict:
    """Summarise timing records into per-stage stats and the slowest commands."""
    samples: dict[str, list[int]] = {stage: [] for stage in STAGES}
    slowest: list[dict[str, Any]] = []
    count = 0
    for record in records:
        if record.get("route") != "timing":
            continue
        timings = record.get("timings")
        if not timings:
            continue
        count += 1
        for stage in STAGES:
            value = timings.get(stage)
            if isinstance(value, int) and not isinstance(value, bool):
                samples[stage].append(value)
        total = timings.get("total_ms")
        if isinstance(total, int) and not isinstance(total, bool):
            slowest.append({"heard": str(record.get("heard", "")), "total_ms": total})

    stages: dict[str, dict[str, int]] = {}
    for stage, values in samples.items():
        if not values:
            continue
        values.sort()
        n = len(values)
        p95_index = math.ceil(0.95 * n) - 1
        stages[stage] = {
            "median": values[n // 2],
            "p95": values[p95_index],
            "max": values[-1],
            "samples": n,
        }

    slowest.sort(key=lambda entry: entry["total_ms"], reverse=True)
    return {"count": count, "stages": stages, "slowest": slowest[:5]}


def stage_latency_report(records: list[dict]) -> dict:
    """Summarise the joined per-turn stage records (``route="stage"``) into median/p90.

    Each record is one spoken turn: the window's stage journal joined VAD end,
    endpoint, STT done, route/tool/model done, first PCM delivered, estimated sink
    playback and reply end into whole milliseconds, plus the within-reply silences
    it saw. ``meta`` carries the hardware, whisper model and voice-server state the
    report must name, plus the ``sink_basis`` label of the sink_playback mark:
    "estimated" (scheduled playback time from the pipeline's own clocks) or
    "measured" (physical loopback capture). A software delivery timestamp is not
    physical audibility, and the report says which one it is.
    """
    samples: dict[str, list[int]] = {stage: [] for stage in STAGE_INTERVALS}
    states: dict[tuple[str, str, str], int] = {}
    sink_bases: dict[str, int] = {}
    turns = 0
    gaps_over_250 = 0
    gaps_over_300 = 0
    for record in records:
        if record.get("route") != "stage":
            continue
        timings = record.get("timings")
        if not isinstance(timings, dict) or not timings:
            continue
        turns += 1
        for stage in STAGE_INTERVALS:
            value = timings.get(stage)
            if isinstance(value, int) and not isinstance(value, bool):
                samples[stage].append(value)
        over_250 = timings.get("gaps_over_250ms")
        over_300 = timings.get("gaps_over_300ms")
        if isinstance(over_250, int) and not isinstance(over_250, bool):
            gaps_over_250 += over_250
        if isinstance(over_300, int) and not isinstance(over_300, bool):
            gaps_over_300 += over_300
        meta = record.get("meta")
        meta = meta if isinstance(meta, dict) else {}
        key = (
            str(meta.get("hardware") or "?"),
            str(meta.get("whisper") or "?"),
            str(meta.get("voice_proc") or "?"),
        )
        states[key] = states.get(key, 0) + 1
        # Task vspeed2r: the sink_playback mark's basis, labelled per turn.
        basis = str(meta.get("sink_basis") or "")
        if basis:
            sink_bases[basis] = sink_bases.get(basis, 0) + 1

    stages: dict[str, dict[str, int]] = {}
    for stage, values in samples.items():
        if not values:
            continue
        values.sort()
        n = len(values)
        p90_index = math.ceil(0.90 * n) - 1
        stages[stage] = {
            "median": values[n // 2],
            "p90": values[p90_index],
            "max": values[-1],
            "samples": n,
        }
    ordered_states = sorted(states.items(), key=lambda item: -item[1])
    return {
        "turns": turns,
        "stages": stages,
        "states": ordered_states[:5],
        "sink_bases": sink_bases,
        "gaps_over_250ms": gaps_over_250,
        "gaps_over_300ms": gaps_over_300,
    }


def format_stage_latency(report: dict) -> str:
    """Render the stage report as Markdown: per-stage median/p90, samples, states, gaps."""
    if report.get("turns", 0) == 0:
        return "No stage-timed turns yet."

    lines = ["| Stage | Median | 90th | Max | Samples |", "|-------|--------|------|-----|---------|"]
    for stage in STAGE_INTERVALS:
        stats = report["stages"].get(stage)
        if stats is None:
            continue
        lines.append(
            f"| {stage} | {stats['median']} ms | {stats['p90']} ms | {stats['max']} ms | {stats['samples']} |"
        )
    lines.append("")
    lines.append(
        f"Turns: {report['turns']}. Mid-reply silences: {report['gaps_over_250ms']} over 250 ms, "
        f"{report['gaps_over_300ms']} over 300 ms (target: zero over 300 ms)."
    )
    lines.append("")
    lines.append("## Turn states (hardware / whisper / voice-server process)")
    for (hardware, whisper, voice_proc), count in report["states"]:
        lines.append(f"- {hardware} / {whisper} / {voice_proc}: {count} turns")
    # Task vspeed2r: name what the sink_playback mark actually is. The pipeline's own
    # scheduled playback time is an estimate; only a physical loopback capture measures.
    sink_bases = report.get("sink_bases") or {}
    if sink_bases:
        parts = ", ".join(f"{basis}={count}" for basis, count in sorted(sink_bases.items()))
        lines.append("")
        lines.append(
            f"sink_playback basis: {parts}. \"estimated\" is scheduled playback time from "
            "the pipeline's clocks, not a measured audible instant; \"measured\" would "
            "require a physical loopback capture."
        )
    return "\n".join(lines)


def format_latency(report: dict) -> str:
    """Render a latency report as Markdown."""
    if report.get("count", 0) == 0:
        return "No timed commands yet."

    lines = ["| Stage | Median | 95th | Max | Samples |", "|-------|--------|------|-----|---------|"]
    for stage in STAGES:
        stats = report["stages"].get(stage)
        if stats is None:
            continue
        lines.append(
            f"| {stage} | {stats['median']} ms | {stats['p95']} ms | {stats['max']} ms | {stats['samples']} |"
        )

    lines.append("")
    lines.append("## Slowest commands")
    for entry in report["slowest"]:
        lines.append(f"- {entry['heard']}: {entry['total_ms']} ms")

    return "\n".join(lines)
