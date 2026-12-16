from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import comprehension

PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\] (PASS|FAIL|ERROR)\b")


EVENT_PREFIX = "@@VOXATEST "


def emit_event(kind: str, **data: Any) -> None:
    """Print one machine-readable line for the desktop app to draw from."""
    print(EVENT_PREFIX + json.dumps({"event": kind, **data}, ensure_ascii=False), flush=True)


def parse_event_line(line: str) -> dict[str, Any] | None:
    """The event carried by a line printed with :func:`emit_event`, else None."""
    line = line.strip()
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        payload = json.loads(line[len(EVENT_PREFIX):])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) and "event" in payload else None


def parse_progress_line(line: str) -> tuple[int, int, str] | None:
    """Parse a ``[done/total] STATUS ...`` progress line printed by the harness.

    Returns ``(done, total, status)`` or ``None`` when the line is not a progress line.
    """
    match = PROGRESS_RE.match(line.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), match.group(3)


def _result_dicts(results: list[Any]) -> list[dict[str, Any]]:
    """Run results as plain dictionaries, whether they are ``RunResult`` objects or report rows."""
    return [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in results]


def summarize(results: list[Any]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result.grade.passed)
    failed = total - passed
    errors = sum(1 for result in results if result.error)

    by_category: dict[str, dict[str, int]] = {}
    for result in results:
        category = result.category or "general"
        stats = by_category.setdefault(category, {"total": 0, "passed": 0, "failed": 0})
        stats["total"] += 1
        if result.grade.passed:
            stats["passed"] += 1
        else:
            stats["failed"] += 1

    average_score = sum(result.grade.score for result in results) / total if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "average_score": round(average_score, 2),
        # Issue #72, task vfix12: 'reference-missing' episodes the window logged across the run.
        "reference_missing": sum(int(getattr(result, "reference_missing", 0) or 0) for result in results),
        "by_category": by_category,
    }


def format_results(results: list[Any], *, complete: bool = True, wake_word: str | None = None,
                   offline: dict[str, Any] | None = None) -> str:
    if not results:
        return "No test cases were run."

    summary = summarize(results)
    rows = _result_dicts(results)
    lines = []
    if not complete:
        lines.append("PARTIAL RUN (interrupted or still running)")
    lines.extend(
        [
            f"Total: {summary['total']}",
            f"Passed: {summary['passed']}",
            f"Failed: {summary['failed']}",
            f"Errors: {summary['errors']}",
            f"Average score: {summary['average_score']}",
        ]
    )
    if summary.get("reference_missing"):
        lines.append(f"Reference missing episodes: {summary['reference_missing']}")
    lines.append("")

    for result, row in zip(results, rows, strict=True):
        status = "PASS" if result.grade.passed else "FAIL"
        transcript = result.transcript or "no transcript"
        duration = getattr(result, "duration_seconds", 0)
        lines.append(
            f"{status} [{result.category}] {result.case_id}: score {result.grade.score} "
            f"({duration:.1f}s) - {transcript}"
        )
        heard = getattr(result, "heard", "")
        if heard:
            lines.append(f"  Voxa heard: {heard}")
        lines.append(f"  {comprehension.case_line(row, wake_word)}")
        block = getattr(result, "offline", None)
        if isinstance(block, dict):
            lines.append(
                f"  offline: variant {block.get('variant')} engine {block.get('engine')}"
                f" rate {block.get('rate')} noise {block.get('noise_kind')}"
                f" wall {block.get('wall_seconds')} s (reply grading n/a)"
            )
        if result.grade.notes:
            lines.append(f"  notes: {result.grade.notes}")
        if result.error:
            lines.append(f"  error: {result.error}")
        action_record = getattr(result, "action_record", None)
        if action_record is not None:
            lines.append(f"  action: {json.dumps(action_record, ensure_ascii=False, sort_keys=True)}")

    lines.append("")
    lines.extend(comprehension.format_comprehension(comprehension.score_run(rows, wake_word)))
    if offline:
        lines.append("")
        from . import offline as offline_module

        lines.extend(offline_module.format_offline(offline, comprehension.score_run(rows, wake_word)))

    return "\n".join(lines)


def format_failure_report(results: list[Any], *, complete: bool = True, wake_word: str | None = None) -> str:
    """Return a deterministic Markdown snapshot containing only failed cases."""
    summary = summarize(results)
    rows = _result_dicts(results)
    failures = [result for result in results if not result.grade.passed]
    lines = [
        "# VoxaTest Failure Report",
        "",
        "<!-- Generated by VoxaTest. Re-run the harness instead of editing by hand. -->",
        "",
    ]
    if not complete:
        lines.append("- Status: partial run")
    lines.extend(
        [
            f"- Cases run: {summary['total']}",
            f"- Passed: {summary['passed']}",
            f"- Failed: {summary['failed']}",
            f"- Runtime errors: {summary['errors']}",
            "",
        ]
    )

    lines.extend(comprehension.format_comprehension_markdown(comprehension.score_run(rows, wake_word)))
    lines.append("")

    if not failures:
        lines.append("No failures were reported in the latest run.")
        return "\n".join(lines)

    for result in failures:
        lines.extend(
            [
                f"## {result.case_id}",
                "",
                f"- Category: `{result.category or 'general'}`",
                f"- Score: {result.grade.score}",
                f"- Grading method: `{result.grade.method}`",
                "",
                "### Prompt",
                "",
                _markdown_quote(result.prompt),
                "",
                "### Voxa response",
                "",
                _markdown_quote(result.transcript or "(no transcript)"),
                "",
                "### Failure notes",
                "",
                _markdown_quote(result.grade.notes or "(none)"),
            ]
        )
        if result.error:
            lines.extend(["", "### Runtime error", "", _markdown_quote(result.error)])
        action_record = getattr(result, "action_record", None)
        if action_record is not None:
            lines.extend(["", "### Action evidence", "", "```json", json.dumps(action_record, indent=2, ensure_ascii=False, sort_keys=True), "```"])
        lines.append("")

    return "\n".join(lines).rstrip()


def write_failure_report(results: list[Any], path: Path, *, complete: bool = True, wake_word: str | None = None) -> Path:
    """Atomically replace the Git-friendly latest-failures snapshot."""
    return _atomic_write_text(Path(path), format_failure_report(results, complete=complete, wake_word=wake_word) + "\n")


def _markdown_quote(value: Any) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(f"> {line}" if line else ">" for line in text.split("\n"))


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write text through a temporary file so readers never see a half-written report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def report_paths(
    reports_dir: Path,
    json_path: Path | None = None,
    text_path: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve the JSON and text report paths for a run, defaulting to unique run-id names."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_id = f"{timestamp}_{os.getpid()}_{uuid4().hex[:8]}"
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if json_path is None:
        json_path = reports_dir / f"run_{run_id}.json"
    if text_path is None:
        text_path = reports_dir / f"run_{run_id}.txt"

    return Path(json_path), Path(text_path)


def write_reports(
    results: list[Any],
    reports_dir: Path,
    *,
    json_path: Path | None = None,
    text_path: Path | None = None,
    failure_path: Path | None = None,
    complete: bool = True,
    wake_word: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    json_path, text_path = report_paths(reports_dir, json_path=json_path, text_path=text_path)

    payload = {
        "timestamp": datetime.now().isoformat(),
        "complete": complete,
        "summary": summarize(results),
        "comprehension": comprehension.score_run(_result_dicts(results), wake_word),
        "results": [result.to_dict() for result in results],
    }
    payload.update(extra or {})
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(
        text_path,
        format_results(results, complete=complete, wake_word=wake_word,
                       offline=(extra or {}).get("offline")) + "\n",
    )
    if failure_path is not None:
        failure_path = write_failure_report(results, failure_path, complete=complete, wake_word=wake_word)

    return {
        "json_path": json_path,
        "text_path": text_path,
        "failure_path": failure_path,
        "summary": summarize(results),
    }
