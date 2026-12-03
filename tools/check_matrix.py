#!/usr/bin/env python3
"""Gate for docs/COMPETITOR_MATRIX.md.

Fails (exit 1) unless the matrix has at least 50 capability rows, every
non-missing "Voxa tool" cell is a tool name the live registry actually
registers, and every missing row carries an open issue number (#<n>) or a
seed. Prints "rows: N missing: M seeds: S".
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MIN_ROWS = 50
ISSUE_RE = re.compile(r"#\d+")


def table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 7:
            continue
        if all(set(c) <= set("-: ") and c for c in cells):
            continue
        if cells[0].lower() == "capability":
            continue
        rows.append(cells)
    return rows


def main() -> int:
    from voxa.agent.tools import default_registry

    registry_names = set(default_registry().names())
    doc = ROOT / "docs" / "COMPETITOR_MATRIX.md"
    if not doc.is_file():
        print("FAIL no docs/COMPETITOR_MATRIX.md")
        return 1

    rows = table_rows(doc.read_text())
    problems: list[str] = []
    missing = 0
    seeds = 0
    for cap, _siri, _alexa, _gemini, _chatgpt, tool, issue in rows:
        if tool == "missing":
            missing += 1
            has_issue = bool(ISSUE_RE.search(issue))
            is_seed = issue.lower().startswith("seed:")
            if is_seed:
                seeds += 1
            if not (has_issue or is_seed):
                problems.append(f"missing row has no #<issue> and no seed: {cap!r}")
        elif tool.startswith("built-in:"):
            # A capability of Voxa's own pipeline (barge-in, follow-up window, ...), not a registered tool.
            if not (ROOT / tool.split(":", 1)[1].strip()).exists():
                problems.append(f"built-in path does not exist: {tool!r} (row {cap!r})")
        elif tool not in registry_names:
            problems.append(f"unknown Voxa tool: {tool!r} (row {cap!r})")

    if len(rows) < MIN_ROWS:
        problems.append(f"only {len(rows)} rows, need >= {MIN_ROWS}")

    print(f"rows: {len(rows)} missing: {missing} seeds: {seeds}")
    for problem in problems:
        print("FAIL", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
