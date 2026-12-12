#!/usr/bin/env python3
"""One-command scorecard for Voxa: a measuring stick every release is compared against.

    python3 tools/voxa_scorecard.py ACTIONS.jsonl BARGE.log [REPORT.json ...] [--json OUT.json]

Reads Voxa's action log (one JSON object per request), the barge-in trace
(``HH:MM:SS.mmm <event> key=value`` lines) and optional VoxaTest run reports, then prints a
Markdown report (plus JSON with ``--json``). It measures:

- requests per route, and every failure with the heard text;
- time from the end of the user's speech to her first spoken reply (p50/p90/p99, from the
  ``speak-start`` ``turn_ms`` field), and the tool ``act_ms``;
- refusal-like replies and duplicate requests;
- a wake-word audit: EVERY request taken without the exact wake word is classified as
  dictation mode, a short follow-up inside the window (allowed), long speech or narration
  inside the window (VIOLATION), no wake word and no window (VIOLATION), or a misheard wake
  word ("Vloksa", "Voxel", "Box", "Fox" at the start: counted separately);
- VoxaTest pass rate per category.

The verdict fails unless there are zero wake-word violations. Exits 1 on a failed verdict.
The window length defaults to the app's ``followup_seconds`` default (10 s); ``--window``
overrides it. Violations are listed with time and text, never with anything else.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.agent.intents import is_start_dictation  # noqa: E402
from voxa.conversation import strip_wake_word  # noqa: E402
from voxa.endpoint import followup_needs_wake  # noqa: E402

DEFAULT_WAKE_WORD = "voxa"
DEFAULT_WINDOW_SECONDS = 10.0

WAKE_CATEGORY = "wake-word"
MISHEARD_CATEGORY = "misheard-wake"
DICTATION_CATEGORY = "dictation"
DICTATION_CONTROL_CATEGORY = "dictation-control"
FOLLOWUP_CATEGORY = "follow-up-allowed"
VIOLATION_LONG_CATEGORY = "violation-long-or-narration"
VIOLATION_NOWINDOW_CATEGORY = "violation-no-wake-no-window"
VIOLATION_CATEGORIES = (VIOLATION_LONG_CATEGORY, VIOLATION_NOWINDOW_CATEGORY)

# Wake-word misspellings at the START of an utterance, counted separately from clean
# requests: the shapes named in the task plus the ones the repo's own matchers know
# (voxa/conversation.py's phonetic shapes, voxa/pausewords.py's pause mishearings).
MISHEARD_WAKE_WORDS = frozenset({
    "vloksa", "voxel", "box", "fox", "boxa", "boxes", "vox", "voks",
    "voxup", "bazaar", "vatza", "voxo", "vaxa",
})

# Audit-level dictation control: a superset of the app's own matchers, so that phrases like
# "Start the dictation." (which is_start_dictation misses and the router sent to a tool) are
# counted as dictation control instead of wake-word violations.
_DICTATION_STOP = re.compile(r"\b(?:stop|end|cancel) (?:the )?(?:dictation|dictating)\b", re.IGNORECASE)
_DICTATION_START = re.compile(r"\b(?:start|begin) (?:the )?dictation\b", re.IGNORECASE)
_OPENER = re.compile(r"^(?:okay|ok|hey)\b[\s,]*", re.IGNORECASE)

REFUSAL_PATTERNS = (
    r"\bi can'?t\b", r"\bi cannot\b", r"\bi can not\b", r"\bi'?m unable\b",
    r"\bi am unable\b", r"\bi'?m not able\b", r"\bi am not able\b",
    r"\bcan'?t do that\b", r"\bcan'?t help with\b", r"\bunable to help\b",
)

_BARGE_STAMP = re.compile(r"^(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\s+(.+)$")
_FIELD_START = re.compile(r"(?:^|\s)(\w+)=")
_ESCAPES = {"n": "\n", "t": "\t", "'": "'", '"': '"', "\\": "\\"}


def parse_barge_value(text: str) -> tuple[str, int]:
    """One value after ``key=``: a repr-quoted string (escape sequences included) or a bare token."""
    if text[:1] in ("'", '"'):
        quote = text[0]
        buf: list[str] = []
        i = 1
        while i < len(text):
            char = text[i]
            if char == "\\" and i + 1 < len(text):
                buf.append(_ESCAPES.get(text[i + 1], text[i + 1]))
                i += 2
                continue
            if char == quote:
                return "".join(buf), i + 1
            buf.append(char)
            i += 1
        return "".join(buf), i
    end = text.find(" ")
    if end < 0:
        return text.strip(), len(text)
    return text[:end].strip(), end


def parse_barge_fields(rest: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i = 0
    while i < len(rest):
        match = _FIELD_START.search(rest, i)
        if match is None:
            break
        value, consumed = parse_barge_value(rest[match.end():])
        fields[match.group(1)] = value
        i = match.end() + consumed
    return fields


def parse_barge_line(line: str) -> dict[str, Any] | None:
    """One barge.log line: stamp, seconds-of-day, event name (may be two words) and fields."""
    stripped = line.strip()
    match = _BARGE_STAMP.match(stripped)
    if match is None:
        return None
    hours, minutes, seconds, millis, rest = match.groups()
    field = _FIELD_START.search(rest)
    if field is None:
        event, fields_part = rest.strip(), ""
    else:
        event, fields_part = rest[:field.start()].strip(), rest[field.start():]
    fields = parse_barge_fields(fields_part)
    if event in ("request", "no-wake", "words") and "heard" in fields:
        event = f"{event} heard"
    stamp = stripped.split()[0]
    return {
        "stamp": stamp,
        "seconds": int(hours) * 3600 + int(minutes) * 60 + int(seconds) + (int(millis) / 1000.0 if millis else 0.0),
        "event": event,
        "fields": fields,
    }


def parse_barge(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parsed = parse_barge_line(line)
            if parsed is not None:
                events.append(parsed)
    return events


def parse_actions(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def strip_opener(text: str) -> str:
    return _OPENER.sub("", text.strip())


def first_word(text: str) -> str:
    words = re.split(r"[\s,]+", text.strip())
    if not words:
        return ""
    return re.sub(r"[^a-z]", "", words[0].casefold())


def has_exact_wake(text: str, wake_word: str) -> bool:
    wake = wake_word.casefold().strip()
    return bool(wake) and strip_opener(text).casefold().startswith(wake)


def is_misheard_wake(text: str, wake_word: str) -> bool:
    """A wake word heard wrong at the START: a known misspelling, or the app's own fuzzy
    acceptance of a near-miss (which is not the exact wake word)."""
    if first_word(strip_opener(text)) in MISHEARD_WAKE_WORDS:
        return True
    return strip_wake_word(text, wake_word) is not None and not has_exact_wake(text, wake_word)


def dictation_control(text: str) -> str | None:
    if _DICTATION_STOP.search(text):
        return "stop"
    if is_start_dictation(text) or _DICTATION_START.search(text):
        return "start"
    return None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


def classify_requests(events: list[dict[str, Any]], wake_word: str, window_seconds: float) -> dict[str, Any]:
    """Walk barge.log in order: track dictation mode, the speaking state and the follow-up
    window, and classify every ``request heard`` event taken without the exact wake word.

    The window opens at each ``reply-end`` and lasts ``window_seconds``; the first accepted
    follow-up consumes it (the app clears the window on the first wake-word-free acceptance).
    Latency pairs each request with the first ``speak-start`` (``path='whole-reply'``) before
    the next request: its ``turn_ms`` is endpoint (end of speech) -> first spoken audio.
    """
    counts: Counter[str] = Counter()
    violations: list[dict[str, Any]] = []
    misheard: list[dict[str, Any]] = []
    latency: list[dict[str, Any]] = []
    dictation = False
    last_reply_end: float | None = None
    pending: dict[str, Any] | None = None

    for event in events:
        name = event["event"]
        when = event["seconds"]
        stamp = event["stamp"]
        if name == "reply-end":
            last_reply_end = when
            continue
        if name == "speak-start":
            if event["fields"].get("path") != "whole-reply":
                continue
            if pending is not None:
                turn_ms = event["fields"].get("turn_ms")
                if turn_ms is not None:
                    try:
                        latency.append({"stamp": pending["stamp"], "request": pending["text"], "turn_ms": int(float(turn_ms))})
                    except ValueError:
                        pass
                pending = None
            continue
        if name != "request heard":
            continue

        raw = str(event["fields"].get("heard") or event["fields"].get("text") or "")
        control = dictation_control(raw)
        if control is not None:
            dictation = control == "start"
            counts[DICTATION_CONTROL_CATEGORY] += 1
            pending = {"stamp": stamp, "text": raw}
            continue
        if dictation:
            counts[DICTATION_CATEGORY] += 1
            continue
        if has_exact_wake(raw, wake_word):
            counts[WAKE_CATEGORY] += 1
            pending = {"stamp": stamp, "text": raw}
            continue
        if is_misheard_wake(raw, wake_word):
            counts[MISHEARD_CATEGORY] += 1
            misheard.append({"stamp": stamp, "text": raw})
            pending = {"stamp": stamp, "text": raw}
            continue

        entry = {"stamp": stamp, "text": raw}
        if last_reply_end is None:
            counts[VIOLATION_NOWINDOW_CATEGORY] += 1
            violations.append({**entry, "category": VIOLATION_NOWINDOW_CATEGORY})
        else:
            delta = when - last_reply_end
            if delta < 0:
                delta += 86400.0  # the log crossed midnight
            if delta <= window_seconds:
                if followup_needs_wake(raw):
                    counts[VIOLATION_LONG_CATEGORY] += 1
                    violations.append({**entry, "category": VIOLATION_LONG_CATEGORY})
                else:
                    counts[FOLLOWUP_CATEGORY] += 1
                    last_reply_end = None  # the first accepted follow-up consumes the window
            else:
                counts[VIOLATION_NOWINDOW_CATEGORY] += 1
                violations.append({**entry, "category": VIOLATION_NOWINDOW_CATEGORY})
        pending = {"stamp": stamp, "text": raw}

    return {
        "counts": dict(counts),
        "violations": violations,
        "misheard": misheard,
        "latency": latency,
    }


def refusal_like(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pattern = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
    out = []
    for record in records:
        speech = str(record.get("speech") or "")
        if speech and pattern.search(speech):
            out.append({
                "time": record.get("time", ""),
                "route": record.get("route", ""),
                "heard": str(record.get("heard", ""))[:80],
                "speech": speech[:100],
            })
    return out


def duplicates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter(str(record.get("heard", "")) for record in records)
    routes: dict[str, set[str]] = {}
    for record in records:
        routes.setdefault(str(record.get("heard", "")), set()).add(str(record.get("route", "")))
    return [
        {"heard": heard, "count": count, "routes": sorted(routes.get(heard, ()))}
        for heard, count in counts.most_common()
        if count > 1
    ]


def failures(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for record in records:
        if record.get("ok") is False:
            out.append({
                "time": record.get("time", ""),
                "route": record.get("route", ""),
                "tool": record.get("tool", "") or record.get("route", ""),
                "heard": str(record.get("heard", ""))[:80],
                "detail": str(record.get("detail", ""))[:100],
            })
    return out


def act_ms_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_tool: dict[str, list[int]] = {}
    for record in records:
        timings = record.get("timings")
        if not isinstance(timings, dict) or "act_ms" not in timings:
            continue
        try:
            value = int(float(timings["act_ms"]))
        except (TypeError, ValueError):
            continue
        name = str(record.get("tool") or record.get("route") or "?")
        by_tool.setdefault(name, []).append(value)
    all_values = [value for values in by_tool.values() for value in values]
    return {
        "by_tool": {
            name: {"count": len(values), "mean_ms": round(sum(values) / len(values)),
                   "p50_ms": round(percentile(values, 50) or 0), "p90_ms": round(percentile(values, 90) or 0),
                   "max_ms": max(values)}
            for name, values in sorted(by_tool.items())
        },
        "overall": {"count": len(all_values), "mean_ms": round(sum(all_values) / len(all_values)) if all_values else 0,
                    "p50_ms": round(percentile(all_values, 50) or 0) if all_values else 0,
                    "p90_ms": round(percentile(all_values, 90) or 0) if all_values else 0,
                    "max_ms": max(all_values) if all_values else 0},
    }


def voxatest_categories(paths: list[Path]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    reports_used = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        reports_used.append(str(path))
        results = payload.get("results")
        if isinstance(results, list) and results:
            for result in results:
                if not isinstance(result, dict):
                    continue
                category = str(result.get("category") or "general")
                stats = by_category.setdefault(category, {"total": 0, "passed": 0})
                stats["total"] += 1
                if result.get("passed"):
                    stats["passed"] += 1
        else:
            summary = payload.get("summary")
            if isinstance(summary, dict):
                for category, stats in (summary.get("by_category") or {}).items():
                    if not isinstance(stats, dict):
                        continue
                    entry = by_category.setdefault(str(category), {"total": 0, "passed": 0})
                    entry["total"] += int(stats.get("total", 0))
                    entry["passed"] += int(stats.get("passed", 0))
    return {
        "reports": reports_used,
        "by_category": {
            category: {"total": stats["total"], "passed": stats["passed"],
                       "rate": round(stats["passed"] / stats["total"], 3) if stats["total"] else 0.0}
            for category, stats in sorted(by_category.items())
        },
    }


def build_report(actions_path: Path, barge_path: Path, report_paths: list[Path], *,
                 wake_word: str = DEFAULT_WAKE_WORD, window_seconds: float = DEFAULT_WINDOW_SECONDS) -> dict[str, Any]:
    records = parse_actions(actions_path)
    events = parse_barge(barge_path)
    audit = classify_requests(events, wake_word, window_seconds)
    latency_values = [sample["turn_ms"] for sample in audit["latency"]]
    request_heard = sum(1 for event in events if event["event"] == "request heard")
    by_route: dict[str, dict[str, int]] = {}
    for record in records:
        route = str(record.get("route", "?"))
        stats = by_route.setdefault(route, {"requests": 0, "failed": 0})
        stats["requests"] += 1
        if record.get("ok") is False:
            stats["failed"] += 1
    violations = audit["violations"]
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"actions": str(actions_path), "barge": str(barge_path),
                   "voxatest": [str(path) for path in report_paths]},
        "settings": {"wake_word": wake_word, "window_seconds": window_seconds},
        "actions": {
            "records": len(records),
            "by_route": dict(sorted(by_route.items())),
            "failures": failures(records),
            "refusal_like": refusal_like(records),
            "duplicates": duplicates(records),
            "act_ms": act_ms_stats(records),
        },
        "barge": {
            "events": len(events),
            "requests_heard": request_heard,
            "wake_audit": {key: audit["counts"].get(key, 0) for key in (
                WAKE_CATEGORY, MISHEARD_CATEGORY, DICTATION_CATEGORY, DICTATION_CONTROL_CATEGORY,
                FOLLOWUP_CATEGORY, VIOLATION_LONG_CATEGORY, VIOLATION_NOWINDOW_CATEGORY)},
            "misheard": audit["misheard"],
            "latency_ms": {
                "count": len(latency_values),
                "requests_without_reply": request_heard - len(latency_values),
                "p50": round(percentile(latency_values, 50), 1) if latency_values else None,
                "p90": round(percentile(latency_values, 90), 1) if latency_values else None,
                "p99": round(percentile(latency_values, 99), 1) if latency_values else None,
                "mean": round(sum(latency_values) / len(latency_values), 1) if latency_values else None,
                "max": max(latency_values) if latency_values else None,
            },
            "latency_samples": audit["latency"],
        },
        "voxatest": voxatest_categories(report_paths),
        "verdict": {
            "wake_word_violations": len(violations),
            "result": "PASS" if not violations else "FAIL",
            "violations": violations,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    verdict = report["verdict"]
    audit = report["barge"]["wake_audit"]
    latency = report["barge"]["latency_ms"]
    lines = [
        "# Voxa scorecard",
        "",
        f"- Generated: {report['generated']}",
        f"- Wake word: `{report['settings']['wake_word']}`, follow-up window: {report['settings']['window_seconds']} s",
        f"- Inputs: `{report['inputs']['actions']}`, `{report['inputs']['barge']}`",
        "",
        "## Verdict",
        "",
        f"Wake-word violations: {verdict['wake_word_violations']} -> **{verdict['result']}**",
        "",
    ]
    if verdict["violations"]:
        lines.append("Each violation (time, text):")
        lines.append("")
        for violation in verdict["violations"]:
            kind = "long speech/narration inside the window" if violation["category"] == VIOLATION_LONG_CATEGORY \
                else "no wake word and no window"
            lines.append(f"- {violation['stamp']} [{kind}] {violation['text']}")
        lines.append("")

    lines += ["## Requests per route (actions.jsonl)", ""]
    lines.append("| route | requests | failed |")
    lines.append("| --- | --- | --- |")
    for route, stats in report["actions"]["by_route"].items():
        lines.append(f"| {route} | {stats['requests']} | {stats['failed']} |")
    lines.append("")

    lines += ["## Failures by tool (with the heard text)", ""]
    if report["actions"]["failures"]:
        lines.append("| time | tool | heard | detail |")
        lines.append("| --- | --- | --- | --- |")
        for failure in report["actions"]["failures"]:
            lines.append(f"| {failure['time']} | {failure['tool']} | {failure['heard']} | {failure['detail']} |")
    else:
        lines.append("No failures.")
    lines.append("")

    lines += [
        "## Latency: end of speech -> first spoken reply (speak-start turn_ms)",
        "",
        f"- Requests heard: {report['barge']['requests_heard']}, with a spoken reply: {latency['count']}, "
        f"without: {latency['requests_without_reply']}",
        f"- p50: {latency['p50']} ms, p90: {latency['p90']} ms, p99: {latency['p99']} ms, "
        f"mean: {latency['mean']} ms, max: {latency['max']} ms",
        "",
    ]

    act = report["actions"]["act_ms"]
    lines += ["## Tool act_ms", ""]
    lines.append("| tool | count | mean | p50 | p90 | max |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, stats in act["by_tool"].items():
        lines.append(f"| {name} | {stats['count']} | {stats['mean_ms']} | {stats['p50_ms']} | {stats['p90_ms']} | {stats['max_ms']} |")
    overall = act["overall"]
    lines.append(f"| ALL | {overall['count']} | {overall['mean_ms']} | {overall['p50_ms']} | {overall['p90_ms']} | {overall['max_ms']} |")
    lines.append("")

    lines += ["## Refusal-like replies", ""]
    refusals = report["actions"]["refusal_like"]
    if refusals:
        for refusal in refusals:
            lines.append(f"- {refusal['time']} [{refusal['route']}] heard: {refusal['heard']} -> {refusal['speech']}")
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Duplicate requests", ""]
    dupes = report["actions"]["duplicates"]
    if dupes:
        for dupe in dupes[:30]:
            routes = ", ".join(dupe["routes"])
            lines.append(f"- x{dupe['count']} [{routes}] {dupe['heard']}")
        if len(dupes) > 30:
            lines.append(f"- ... {len(dupes) - 30} more")
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Wake-word audit (requests taken without the exact wake word)", ""]
    lines.append("| category | count |")
    lines.append("| --- | --- |")
    labels = {
        WAKE_CATEGORY: "wake word (exact)",
        MISHEARD_CATEGORY: "misheard wake word (counted separately)",
        DICTATION_CATEGORY: "dictation mode",
        DICTATION_CONTROL_CATEGORY: "dictation control (start/stop)",
        FOLLOWUP_CATEGORY: "short follow-up inside the window (allowed)",
        VIOLATION_LONG_CATEGORY: "long speech or narration inside the window (VIOLATION)",
        VIOLATION_NOWINDOW_CATEGORY: "no wake word and no window (VIOLATION)",
    }
    for key, label in labels.items():
        lines.append(f"| {label} | {audit.get(key, 0)} |")
    lines.append("")

    voxatest = report["voxatest"]
    if voxatest["reports"]:
        lines += ["## VoxaTest pass rate per category", ""]
        lines.append("| category | passed/total | rate |")
        lines.append("| --- | --- | --- |")
        for category, stats in voxatest["by_category"].items():
            lines.append(f"| {category} | {stats['passed']}/{stats['total']} | {stats['rate']:.1%} |")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Voxa scorecard from actions.jsonl, barge.log and VoxaTest reports.")
    parser.add_argument("actions", type=Path, help="actions.jsonl path")
    parser.add_argument("barge", type=Path, help="barge.log path")
    parser.add_argument("reports", nargs="*", type=Path, help="VoxaTest run report JSON files")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_SECONDS, help="follow-up window seconds (default 10)")
    parser.add_argument("--wake", default=DEFAULT_WAKE_WORD, help="wake word (default voxa)")
    parser.add_argument("--json", type=Path, default=None, help="write the JSON report to this path")
    args = parser.parse_args(argv)
    report = build_report(args.actions, args.barge, args.reports, wake_word=args.wake, window_seconds=args.window)
    print(render_markdown(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["verdict"]["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())