#!/usr/bin/env python3
"""One-command scorecard over Voxa's own logs: the measuring stick every release is compared with.

    python3 tools/voxa_scorecard.py ACTIONS.jsonl BARGE.log [VOXATEST_REPORT.json ...]
        [--json OUT.json] [--wake-word voxa] [--followup-seconds 10.0]

Reads Voxa's action log (one JSON object per request) and the barge trace (``HH:MM:SS.mmm event
key=value`` lines) and prints a Markdown report; ``--json`` writes the same numbers as JSON.

What it measures (task vqual1):

* requests per route, failures by tool with the heard text, tool ``act_ms`` percentiles,
  refusal-like replies and duplicate requests (from actions.jsonl);
* reply latency - end of speech to her first spoken reply - p50/p90/p99, from each turn's first
  ``speak-start turn_ms`` (the barge log already measures endpoint -> first audio);
* wake-word discipline: EVERY request taken without the wake word classified as dictation mode,
  short follow-up inside the window (allowed), long speech or narration inside the window
  (VIOLATION), no wake word and no window (VIOLATION), or a misheard wake word ("Vloksa",
  "Voxel", "Box", "Fox" at the start - counted separately). Every ``no-wake`` capture that was
  heard but ignored is classified the same way and reported as ignored, never as a violation;
* a verdict: wake-word violations must be 0, each violation listed with time and text;
* VoxaTest pass rate per category from any run reports given.

Exit code: 0 when the verdict is clean, 1 when wake-word violations were found, 2 on bad input.

The classification uses the product's own rules (``voxa.conversation.strip_wake_word`` for what
counts as the wake word and its mishearings, ``voxa.endpoint.followup_needs_wake`` for whether a
capture inside the window is a short follow-up or long speech/narration), so the stick measures
the release that ships. Approximations the log alone
forces: the follow-up window is taken to open at each ``reply-end`` and last
``--followup-seconds``; dictation mode spans the log between a "start dictation" and a "stop
dictation" request (an auto-timeout stop leaves the span open); prompt-held paths (the save
flow, the radio picker) are not visible in the log.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.agent.hearing import normalize  # noqa: E402
from voxa.agent.intents import is_start_dictation  # noqa: E402
from voxa.conversation import strip_wake_word  # noqa: E402
from voxa.endpoint import followup_needs_wake  # noqa: E402
from voxa.pausewords import wake_aliases  # noqa: E402

BUCKET_DICTATION = "dictation_mode"
BUCKET_FOLLOWUP = "followup_allowed"
BUCKET_MISHEARD = "misheard_wake"
BUCKET_LONG_IN_WINDOW = "violation_long_in_window"
BUCKET_NO_WINDOW = "violation_no_window"
BUCKET_WAKE = "wake_word"
BUCKET_EMPTY = "empty"

VIOLATION_BUCKETS = (BUCKET_LONG_IN_WINDOW, BUCKET_NO_WINDOW)

#: The polite openers voxa.conversation strips before the wake word ("okay", "ok", "hey").
_OPENER_RE = re.compile(r"^(?:okay|ok|hey)\b[\s,]*", re.IGNORECASE)

#: A reply reads as refusal-like when its opening says it cannot or does not have something.
#: Only the first REFUSAL_SCAN_CHARS are scanned: a poem containing "I cannot write" deep in
#: its text is not a refusal.
_REFUSAL_RE = re.compile(
    r"\bi can'?t\b|\bi cannot\b|\bi'?m unable\b|\bunable to\b|\bi'?m not able\b|\bi don'?t have\b",
    re.IGNORECASE,
)
REFUSAL_SCAN_CHARS = 120

#: Utterances that end a dictation session (the shapes voxa.conversation._STOP_PHRASES accepts).
_DICTATION_STOPS = frozenset({"stop dictating", "stop dictation", "stop talking",
                              "stop listening", "stop it", "stop"})

_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\s+(.*)$")
_FIRST_KV_RE = re.compile(r"\b\w+=")
_KV_RE = re.compile(r"(\w+)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^\s]*)")


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: the smallest value whose rank reaches p percent of the sample."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100.0 * len(ordered)) - 1)
    return ordered[index]


def _stats(values: list[float], p99: bool = False) -> dict:
    if not values:
        out = {"count": 0, "mean": None, "p50": None, "p90": None}
    else:
        out = {"count": len(values), "mean": round(sum(values) / len(values), 1),
               "p50": round(percentile(values, 50), 1), "p90": round(percentile(values, 90), 1)}
    if p99:
        out["p99"] = round(percentile(values, 99), 1) if values else None
        out["min"] = min(values) if values else None
        out["max"] = max(values) if values else None
    return out


def has_exact_wake(text: str, wake_word: str) -> bool:
    """True when the utterance STARTS with the wake word spelled exactly (after a polite opener).

    The app's own fuzzy matcher also accepts near-misses ("Fox", "Vloksa"); those are misheard
    wake words, not exact ones, and the scorecard must be able to tell them apart.
    """
    lowered = (text or "").casefold().strip()
    wake = wake_word.casefold().strip()
    if not wake:
        return False
    stripped = _OPENER_RE.sub("", lowered)
    for alias in sorted(set((wake, *wake_aliases(wake_word))), key=len, reverse=True):
        if stripped.startswith(alias):
            after = stripped[len(alias):len(alias) + 1]
            return after == "" or not after.isalnum()
    return False


def _without_wake(text: str, wake_word: str) -> str:
    """The utterance with a polite opener and an exactly-spelled wake word removed."""
    stripped = _OPENER_RE.sub("", (text or "").strip())
    for alias in sorted(wake_aliases(wake_word), key=len, reverse=True):
        if stripped.casefold().startswith(alias):
            return stripped[len(alias):].lstrip(" ,.!?—-\t")
    return stripped


def _dictation_command(heard: str, wake_word: str) -> str | None:
    """``start`` / ``stop`` / ``None``: what one request-heard utterance does to dictation mode."""
    text = _without_wake(heard, wake_word)
    if not text.strip():
        return None
    if is_start_dictation(text):
        return "start"
    folded = normalize(text).casefold().strip().rstrip(".!?")
    if folded in _DICTATION_STOPS:
        return "stop"
    return None


def _fields(rest: str) -> dict:
    """One barge.log line's ``key=value`` tail: repr-quoted strings, bare numbers, plain words."""
    fields: dict[str, object] = {}
    for match in _KV_RE.finditer(rest):
        key, raw = match.group(1), match.group(2)
        if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
            try:
                fields[key] = ast.literal_eval(raw)
            except (SyntaxError, ValueError):
                fields[key] = raw[1:-1]
        elif re.fullmatch(r"-?\d+", raw):
            fields[key] = int(raw)
        elif re.fullmatch(r"-?\d+\.\d+", raw):
            fields[key] = float(raw)
        else:
            fields[key] = raw
    return fields


def parse_barge(path: Path) -> tuple[list[dict], int]:
    """The barge trace as events with monotonic seconds (``HH:MM:SS`` has no date; midnight rolls over)."""
    events: list[dict] = []
    skipped = 0
    last_today: float | None = None
    day_offset = 0.0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _TS_RE.match(line.strip())
        if not match:
            if line.strip():
                skipped += 1
            continue
        hh, mm, ss, ms, rest = match.groups()
        today = int(hh) * 3600 + int(mm) * 60 + int(ss) + (int(ms) / 1000.0 if ms else 0.0)
        if last_today is not None and today < last_today:
            day_offset += 86400.0
        seconds = today + day_offset
        last_today = today
        split = _FIRST_KV_RE.search(rest)
        if split:
            event, tail = rest[:split.start()].strip(), rest[split.start():]
        else:
            event, tail = rest.strip(), ""
        if event == "request":
            # Older builds traced ``request heard='...'`` (event "request", heard= the first
            # field); current builds trace ``request heard turn_ms=... heard='...'``.
            event = "request heard"
        events.append({"seconds": seconds, "event": event, "fields": _fields(tail)})
    return events, skipped


def parse_actions(path: Path) -> tuple[list[dict], int]:
    """The action log as one dict per line; malformed lines are counted and skipped."""
    rows: list[dict] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            skipped += 1
    return rows, skipped


def classify(heard: str, seconds: float, wake_word: str, spans: list[tuple],
             reply_ends: list[float], followup_seconds: float) -> tuple[str, str]:
    """One wake-word-free capture: (bucket, why) under the product's own rules.

    ``spans`` are the dictation spans; ``reply_ends`` the sorted ``reply-end`` seconds (a window
    opens at each and lasts ``followup_seconds``). The verdict only counts violations that were
    TAKEN (a ``request heard``); the same buckets on an ignored ``no-wake`` capture are diagnostics.
    """
    text = (heard or "").strip()
    if not text:
        return (BUCKET_EMPTY, "empty_heard")
    if has_exact_wake(text, wake_word):
        return (BUCKET_WAKE, "exact_wake")
    if strip_wake_word(text, wake_word) is not None:
        return (BUCKET_MISHEARD, "fuzzy_wake_misreading")
    for start, end in spans:
        if start < seconds and (end is None or seconds <= end):
            return (BUCKET_DICTATION, "dictation_active")
    if is_start_dictation(_without_wake(text, wake_word)):
        # The command that opens dictation mode: the mode starts with this utterance.
        return (BUCKET_DICTATION, "dictation_control")
    window = bisect_window(reply_ends, seconds, followup_seconds)
    if window is None:
        return (BUCKET_NO_WINDOW, "no_window_open")
    if followup_needs_wake(text):
        return (BUCKET_LONG_IN_WINDOW, "long_or_narration")
    return (BUCKET_FOLLOWUP, "short_followup")


def bisect_window(reply_ends: list[float], seconds: float, followup_seconds: float) -> float | None:
    """The ``reply-end`` whose window covers ``seconds``, or None when no window is open."""
    index = bisect.bisect_right(reply_ends, seconds) - 1
    if index < 0:
        return None
    start = reply_ends[index]
    return start if seconds <= start + followup_seconds else None


def dictation_spans(events: list[dict], wake_word: str) -> list[tuple[float, float | None]]:
    """Dictation-mode spans in one barge log: between a start-dictation and a stop-dictation request."""
    spans: list[tuple[float, float | None]] = []
    open_start: float | None = None
    for event in events:
        if event["event"] != "request heard":
            continue
        command = _dictation_command(str(event["fields"].get("heard", "")), wake_word)
        if command == "start":
            open_start = event["seconds"]
        elif command == "stop" and open_start is not None:
            spans.append((open_start, event["seconds"]))
            open_start = None
    if open_start is not None:
        spans.append((open_start, None))
    return spans


def latency_values(events: list[dict]) -> tuple[list[int], int]:
    """End of speech -> first spoken reply, per turn: the first ``speak-start turn_ms`` after each
    ``user-end``. Returns (values, unmeasured): a ``turn_ms=0`` means no endpoint was measured."""
    values: list[int] = []
    unmeasured = 0
    turn_open = False
    filled = False
    for event in events:
        if event["event"] == "user-end":
            turn_open, filled = True, False
        elif event["event"] == "speak-start" and turn_open and not filled:
            turn_ms = event["fields"].get("turn_ms")
            if isinstance(turn_ms, int):
                if turn_ms > 0:
                    values.append(turn_ms)
                    filled = True
                else:
                    unmeasured += 1
                    filled = True
    return values, unmeasured


def voxatest_rates(paths: list[Path]) -> dict:
    """Pass rate per category from VoxaTest run reports, per file and aggregated."""
    reports = []
    aggregate: dict[str, dict[str, int]] = {}
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reports.append({"path": str(path), "error": "unreadable"})
            continue
        results = data.get("results") or []
        by_category: dict[str, dict[str, int]] = {}
        for result in results:
            if not isinstance(result, dict):
                continue
            category = str(result.get("category") or "general")
            stats = by_category.setdefault(category, {"total": 0, "passed": 0})
            stats["total"] += 1
            if result.get("passed"):
                stats["passed"] += 1
        if not by_category and isinstance(data.get("summary"), dict):
            for category, stats in (data["summary"].get("by_category") or {}).items():
                by_category[category] = {"total": int(stats.get("total", 0)),
                                         "passed": int(stats.get("passed", 0))}
        total = sum(stats["total"] for stats in by_category.values())
        passed = sum(stats["passed"] for stats in by_category.values())
        reports.append({"path": str(path), "total": total, "passed": passed,
                        "pass_rate": round(100.0 * passed / total, 1) if total else None,
                        "by_category": {name: {**stats,
                                              "rate": round(100.0 * stats["passed"] / stats["total"], 1)
                                              if stats["total"] else None}
                                       for name, stats in sorted(by_category.items())}})
        for name, stats in by_category.items():
            slot = aggregate.setdefault(name, {"total": 0, "passed": 0})
            slot["total"] += stats["total"]
            slot["passed"] += stats["passed"]
    total = sum(stats["total"] for stats in aggregate.values())
    passed = sum(stats["passed"] for stats in aggregate.values())
    return {"reports": reports,
            "aggregate_by_category": {name: {**stats,
                                             "rate": round(100.0 * stats["passed"] / stats["total"], 1)
                                             if stats["total"] else None}
                                     for name, stats in sorted(aggregate.items())},
            "aggregate": {"total": total, "passed": passed,
                          "pass_rate": round(100.0 * passed / total, 1) if total else None}}


def _clock(seconds: float) -> str:
    whole = int(seconds) % 86400
    millis = min(999, int(round((seconds % 1) * 1000)))
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}.{millis:03d}"


def build_scorecard(actions_path: Path, barge_path: Path, voxatest_paths: list[Path],
                    wake_word: str = "voxa", followup_seconds: float = 10.0) -> dict:
    """Every number of the scorecard as one JSON-ready dict."""
    actions, actions_skipped = parse_actions(actions_path)
    events, barge_skipped = parse_barge(barge_path)
    spans = dictation_spans(events, wake_word)
    reply_ends = sorted(event["seconds"] for event in events if event["event"] == "reply-end")

    routes: Counter = Counter()
    failures: dict[str, dict] = {}
    act_ms: dict[str, list[float]] = {}
    all_act_ms: list[float] = []
    refusals: list[dict] = []
    heard_keys: dict[str, list[str]] = {}
    for row in actions:
        routes[str(row.get("route") or "unknown")] += 1
        tool = str(row.get("tool") or "")
        heard = str(row.get("heard") or "")
        if row.get("ok") is False:
            key = tool or str(row.get("route") or "unknown")
            slot = failures.setdefault(key, {"count": 0, "items": []})
            slot["count"] += 1
            slot["items"].append({"time": str(row.get("time") or ""), "heard": heard[:120]})
        timings = row.get("timings")
        if isinstance(timings, dict) and isinstance(timings.get("act_ms"), (int, float)):
            all_act_ms.append(float(timings["act_ms"]))
            if tool:
                act_ms.setdefault(tool, []).append(float(timings["act_ms"]))
        speech = str(row.get("speech") or "")
        if speech and _REFUSAL_RE.search(speech[:REFUSAL_SCAN_CHARS]):
            refusals.append({"time": str(row.get("time") or ""), "heard": heard[:80],
                             "speech": speech[:100]})
        key = re.sub(r"\s+", " ", heard.casefold()).strip()
        if key:
            heard_keys.setdefault(key, []).append(str(row.get("time") or ""))
    duplicates = [{"heard": key[:80], "count": len(times), "first": times[0], "last": times[-1]}
                  for key, times in heard_keys.items() if len(times) > 1]
    duplicates.sort(key=lambda item: (-item["count"], item["heard"]))

    taken: dict[str, list[dict]] = {name: [] for name in
                                    (BUCKET_DICTATION, BUCKET_FOLLOWUP, BUCKET_MISHEARD,
                                     BUCKET_LONG_IN_WINDOW, BUCKET_NO_WINDOW, BUCKET_WAKE,
                                     BUCKET_EMPTY)}
    ignored: dict[str, list[dict]] = {name: [] for name in taken}
    for event in events:
        if event["event"] == "request heard":
            heard = str(event["fields"].get("heard", ""))
            bucket, why = classify(heard, event["seconds"], wake_word, spans, reply_ends,
                                   followup_seconds)
            taken[bucket].append({"time": _clock(event["seconds"]), "seconds": event["seconds"],
                                  "text": heard[:160], "why": why})
        elif event["event"] == "no-wake":
            heard = str(event["fields"].get("heard", ""))
            bucket, why = classify(heard, event["seconds"], wake_word, spans, reply_ends,
                                   followup_seconds)
            ignored[bucket].append({"time": _clock(event["seconds"]), "seconds": event["seconds"],
                                    "text": heard[:160], "why": why})

    violations = [item for bucket in VIOLATION_BUCKETS for item in taken[bucket]]
    latency, unmeasured = latency_values(events)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"actions": str(actions_path), "barge": str(barge_path),
                   "voxatest": [str(path) for path in voxatest_paths]},
        "settings": {"wake_word": wake_word, "followup_seconds": followup_seconds,
                     "actions_lines_skipped": actions_skipped, "barge_lines_skipped": barge_skipped},
        "requests": {"total": len(actions), "by_route": dict(sorted(routes.items()))},
        "failures_by_tool": {key: failures[key] for key in sorted(failures)},
        "latency_ms": _stats(latency, p99=True) | {"unmeasured_turns": unmeasured},
        "act_ms_by_tool": {tool: _stats(values) for tool, values in sorted(act_ms.items())},
        "act_ms_all": _stats(all_act_ms),
        "refusals": {"count": len(refusals), "items": refusals},
        "duplicates": {"groups": len(duplicates), "extra": sum(item["count"] - 1 for item in duplicates),
                       "items": duplicates},
        "wake_word_free": {
            "taken": {"counts": {name: len(taken[name]) for name in sorted(taken)}, "items": taken},
            "ignored": {"counts": {name: len(ignored[name]) for name in sorted(ignored)}, "items": ignored},
        },
        "verdict": {"wake_word_violations": len(violations), "ok": not violations, "items": violations},
        "voxatest": voxatest_rates(voxatest_paths),
    }


def render_markdown(score: dict) -> str:
    """The Markdown report: the same numbers a release comparison reads."""
    settings = score["settings"]
    lines = [
        "# Voxa scorecard",
        "",
        f"Generated {score['generated_at']} - wake word {settings['wake_word']!r}, "
        f"follow-up window {settings['followup_seconds']:g}s.",
        f"Inputs: {score['inputs']['actions']}, {score['inputs']['barge']}"
        + (f", {len(score['inputs']['voxatest'])} VoxaTest report(s)" if score["inputs"]["voxatest"] else ""),
        "",
        "## Requests",
        "",
        f"Total: {score['requests']['total']}",
        "",
        "| Route | Requests |",
        "|---|---|",
    ]
    for route, count in score["requests"]["by_route"].items():
        lines.append(f"| {route} | {count} |")
    lines += ["", "## Failures by tool", ""]
    if score["failures_by_tool"]:
        for tool, slot in score["failures_by_tool"].items():
            lines.append(f"- **{tool}** ({slot['count']}): "
                         + "; ".join(f"{item['time']} \u201c{item['heard']}\u201d" for item in slot["items"]))
    else:
        lines.append("None.")
    latency = score["latency_ms"]
    lines += ["", "## Reply latency (end of speech -> first spoken reply)", "",
              f"Samples: {latency['count']} turns"
              + (f", {latency['unmeasured_turns']} without an endpoint measurement"
                 if latency["unmeasured_turns"] else ""), ""]
    if latency["count"]:
        lines += [f"- p50: {latency['p50']} ms", f"- p90: {latency['p90']} ms",
                  f"- p99: {latency['p99']} ms", f"- mean: {latency['mean']} ms",
                  f"- min/max: {latency['min']}/{latency['max']} ms"]
    else:
        lines.append("No spoken turns measured.")
    lines += ["", "## Tool act_ms", ""]
    if score["act_ms_by_tool"]:
        lines += ["| Tool | n | mean | p50 | p90 |", "|---|---|---|---|---|"]
        for tool, stats in score["act_ms_by_tool"].items():
            lines.append(f"| {tool} | {stats['count']} | {stats['mean']} | {stats['p50']} | {stats['p90']} |")
    else:
        lines.append("No tool timings.")
    refusals = score["refusals"]
    lines += ["", f"## Refusal-like replies ({refusals['count']})", ""]
    for item in refusals["items"]:
        lines.append(f"- {item['time']} \u201c{item['heard']}\u201d -> \u201c{item['speech']}\u201d")
    if not refusals["items"]:
        lines.append("None.")
    duplicates = score["duplicates"]
    lines += ["", f"## Duplicate requests ({duplicates['groups']} groups, {duplicates['extra']} extra)", ""]
    for item in duplicates["items"][:10]:
        lines.append(f"- x{item['count']} \u201c{item['heard']}\u201d (first {item['first']}, last {item['last']})")
    if not duplicates["items"]:
        lines.append("None.")

    wake_free = score["wake_word_free"]
    shown = (BUCKET_DICTATION, BUCKET_FOLLOWUP, BUCKET_MISHEARD, BUCKET_LONG_IN_WINDOW,
             BUCKET_NO_WINDOW)
    lines += ["", "## Wake-word-free captures", "", "### Taken (acted on)", ""]
    taken = wake_free["taken"]
    lines += ["| Classification | Count |", "|---|---|"]
    for name in shown:
        if taken["counts"].get(name):
            lines.append(f"| {name} | {taken['counts'][name]} |")
    if taken["counts"].get(BUCKET_WAKE):
        lines.append(f"| (carried the wake word, not classified) | {taken['counts'][BUCKET_WAKE]} |")
    taken_misheard = taken["items"][BUCKET_MISHEARD]
    if taken_misheard:
        lines += ["", "Misheard wake words (taken, counted separately):"]
        for item in taken_misheard:
            lines.append(f"- {item['time']} \u201c{item['text']}\u201d")
    lines += ["", "### Ignored (heard, not acted on)", ""]
    ignored = wake_free["ignored"]
    lines += ["| Classification | Count |", "|---|---|"]
    for name in shown:
        if ignored["counts"].get(name):
            lines.append(f"| {name} | {ignored['counts'][name]} |")
    missed = ignored["items"][BUCKET_MISHEARD]
    if ignored["counts"].get(BUCKET_LONG_IN_WINDOW) or ignored["counts"].get(BUCKET_NO_WINDOW):
        lines += ["", "Ignored captures are diagnostics - the rule working, not violations; only "
                  "taken captures count in the verdict."]
    if missed:
        lines += ["", "Misheard wake words missed (she did not respond):"]
        for item in missed:
            lines.append(f"- {item['time']} \u201c{item['text']}\u201d")

    verdict = score["verdict"]
    lines += ["", "## Verdict", ""]
    if verdict["ok"]:
        lines.append("Wake-word violations: 0 - PASS.")
    else:
        lines.append(f"Wake-word violations: {verdict['wake_word_violations']} - FAIL")
        for item in verdict["items"]:
            lines.append(f"- {item['time']} \u201c{item['text']}\u201d ({item['why']})")
    lines += ["", "## VoxaTest pass rate per category", ""]
    voxatest = score["voxatest"]
    if voxatest["reports"]:
        for report in voxatest["reports"]:
            if "error" in report:
                lines.append(f"- {report['path']}: {report['error']}")
                continue
            lines.append(f"- {Path(report['path']).name}: {report['passed']}/{report['total']} "
                         f"({report['pass_rate']}%)")
            for name, stats in report["by_category"].items():
                lines.append(f"  - {name}: {stats['passed']}/{stats['total']} ({stats['rate']}%)")
        aggregate = voxatest["aggregate"]
        if aggregate["total"]:
            lines += ["", f"Aggregate: {aggregate['passed']}/{aggregate['total']} "
                      f"({aggregate['pass_rate']}%)"]
            for name, stats in voxatest["aggregate_by_category"].items():
                lines.append(f"- {name}: {stats['passed']}/{stats['total']} ({stats['rate']}%)")
    else:
        lines.append("No VoxaTest reports given.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("actions", type=Path, help="Voxa's actions.jsonl")
    parser.add_argument("barge", type=Path, help="Voxa's barge.log")
    parser.add_argument("voxatest", type=Path, nargs="*", help="VoxaTest run report JSON files")
    parser.add_argument("--json", type=Path, metavar="OUT", help="also write the JSON scorecard here")
    parser.add_argument("--wake-word", default="voxa", help="the configured wake word (default: voxa)")
    parser.add_argument("--followup-seconds", type=float, default=10.0,
                        help="the configured follow-up window (default: 10.0, voxa/config.py)")
    args = parser.parse_args(argv)
    for path in (args.actions, args.barge, *args.voxatest):
        if not path.exists():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
    score = build_scorecard(args.actions, args.barge, args.voxatest,
                            wake_word=args.wake_word, followup_seconds=args.followup_seconds)
    print(render_markdown(score))
    if args.json:
        args.json.write_text(json.dumps(score, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if score["verdict"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())