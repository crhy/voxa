"""Review-loop improvement data from crhy/voxa#116 §6 (task f622).

The background reviewer already writes every real disagreement to a JSONL log
(`brainreview.ReviewCaseLog`) and every turn to the opt-in turn log
(`turnlog.TurnLog`). This module reads those rows back and turns them into
VoxaTest cases and a periodic report: the data half of the improvement loop.

Pure stdlib over injected row lists: no model, no network, no audio. The loop
never auto-runs the big brain, never edits escalation prompts or rules, and
never touches the shipped voxatest/data case files - it only produces the new
`review_cases_generated.json` (see tools/review_loop.py). #116 §7 keeps the
big-brain model choice, the GPU split and the sampling rate open; nothing here
measures or chooses any of them.

One definition per metric, pinned in tests/test_f622_review_loop.py:
- escalation accuracy and little-brain error rate are `turnlog.summarize`'s own
  numbers (escalation.accuracy, review.hit_rate), reused verbatim, never a
  second computation;
- `logged_disagreements` is the raw row count of the review-case log, a count
  beside the rate, not a second rate;
- the latency trend is the median time to first spoken word per day, using the
  same inclusion rule (ms > 0) and the same median as `turnlog.summarize`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from voxa.agent.turnlog import _median_ms, summarize
from voxatest.cases import TestCase

__all__ = [
    "DEFAULT_CATEGORY",
    "cases_from_reviews",
    "read_jsonl",
    "render_report",
    "review_report",
]

# The logged rows carry no kind field (ReviewCaseLog writes exactly
# question/small/better/time), and a reviewed answer is a knowledge turn, so the
# fixed mapping lands every row in the knowledge bucket. If a future row does
# carry a kind, this table maps it; anything else falls back to the default.
DEFAULT_CATEGORY = "software_help_and_knowledge"
_KIND_CATEGORY = {
    "model": DEFAULT_CATEGORY,
    "chat": DEFAULT_CATEGORY,
}

# Expectations derived from the better answer, capped: the first few words as one
# contiguous phrase, and the first few stable terms as keywords (generate_cases'
# own guidance: 1-3 semantic terms, not every word).
_MAX_CONTAINS_WORDS = 6
_MAX_KEYWORDS = 3
_MIN_KEYWORD_LEN = 4
_SNIPPET_CHARS = 120

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_WORDS = re.compile(r"[^0-9A-Za-z]+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The dict rows of a JSONL file. A missing, unreadable or corrupt file is []."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def cases_from_reviews(rows: list[dict[str, Any]]) -> list[TestCase]:
    """Each logged disagreement as a VoxaTest case; malformed rows are skipped.

    A row is usable only when it is a dict with a non-empty string ``question``
    and ``better`` (the corrected answer the case checks against). ``small`` is
    optional and only feeds the stable id, so the same question and wrong answer
    always map to the same case: re-runs dedupe instead of growing the file.
    """
    cases: list[TestCase] = []
    seen: set[str] = set()
    for row in rows:
        case = _case_from_row(row)
        if case is None or case.id in seen:
            continue
        seen.add(case.id)
        cases.append(case)
    return cases


def _case_from_row(row: Any) -> TestCase | None:
    if not isinstance(row, dict):
        return None
    question = _flat(row.get("question"))
    better = _flat(row.get("better"))
    small = _flat(row.get("small"))
    if not question or not better:
        return None
    case_id = "review-" + hashlib.sha256(f"{question}\x00{small}".encode()).hexdigest()[:12]
    contains, keywords = _expectations(better)
    return TestCase(
        id=case_id,
        category=_category(row),
        prompt=question,
        expected_contains=contains,
        expected_keywords=keywords,
        rubric=(
            "Logged review disagreement (#116 §6): the big brain corrected the "
            f"little brain's answer. The reply must convey: {better[:_SNIPPET_CHARS]}"
        ),
        # A logged row carries no tool information and a reviewed answer is a
        # knowledge question, so no tool is ever derivable; the field stays "".
        expected_tool="",
    )


def _flat(value: Any) -> str:
    return " ".join(str(value).split()) if isinstance(value, str) else ""


def _category(row: dict[str, Any]) -> str:
    kind = str(row.get("kind") or "").strip().lower()
    return _KIND_CATEGORY.get(kind, DEFAULT_CATEGORY)


def _expectations(better: str) -> tuple[list[str], list[str]]:
    tokens = [token for token in _WORDS.split(better.casefold()) if token]
    keywords = list(dict.fromkeys(token for token in tokens if len(token) >= _MIN_KEYWORD_LEN))
    contains = [" ".join(tokens[:_MAX_CONTAINS_WORDS])] if tokens else []
    return contains, keywords[:_MAX_KEYWORDS]


def review_report(turn_rows: list[dict[str, Any]], review_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Escalation accuracy, little-brain error rate and the latency trend.

    ``turn_rows`` are turn-log records; ``review_rows`` are the logged review
    cases. Non-dict rows are not turns and are skipped, never raised on. The
    escalation and review blocks are `summarize`'s own, reused verbatim.
    """
    turns = [row for row in turn_rows if isinstance(row, dict)]
    summary = summarize(turns)
    return {
        "turns": summary["total"],
        "logged_disagreements": sum(1 for row in review_rows if isinstance(row, dict)),
        "escalation": summary["escalation"],
        "review": summary["review"],
        "latency_trend": _latency_trend(turns),
    }


def _latency_trend(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median ms to first spoken word per day, same rule as summarize: ms > 0."""
    by_day: dict[str, list[int]] = {}
    for row in turns:
        day = str(row.get("time", ""))[:10]
        if not _DAY.match(day):
            continue
        try:
            ms = int(row.get("first_spoken_ms", 0) or 0)
        except (TypeError, ValueError):
            ms = 0
        if ms > 0:
            by_day.setdefault(day, []).append(ms)
    return [
        {"day": day, "median_ms": _median_ms(by_day[day]), "turns": len(by_day[day])}
        for day in sorted(by_day)
    ]


def render_report(report: dict[str, Any]) -> str:
    """The report as plain text, one metric per line."""
    escalation = report["escalation"]
    review = report["review"]
    accuracy = "no data" if escalation["accuracy"] is None else f"{escalation['accuracy']:.3f}"
    rate = "no data" if review["hit_rate"] is None else f"{review['hit_rate']:.3f}"
    lines = [
        "Review-loop report (#116 §6)",
        f"turns logged: {report['turns']}",
        f"logged disagreements: {report['logged_disagreements']}",
        (
            f"escalation accuracy: {accuracy} "
            f"({escalation['confirmed']} confirmed / {escalation['missed']} missed "
            f"over {escalation['decisions']} decisions)"
        ),
        (
            f"little-brain error rate: {rate} "
            f"({review['disagreed']} disagreements over {review['reviewed']} reviewed turns)"
        ),
        "median ms to first spoken word per day:",
    ]
    for bucket in report["latency_trend"]:
        lines.append(f"  {bucket['day']}: {bucket['median_ms']} ms ({bucket['turns']} turns)")
    if not report["latency_trend"]:
        lines.append("  no spoken turns logged")
    return "\n".join(lines)