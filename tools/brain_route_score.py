#!/usr/bin/env python3
"""Score the brain router (voxa/agent/brains.py) against its fixture.

Prints two lines:

    accuracy: 0.NN     share of tests/fixtures/brain_route.jsonl rows the rules get right
    per_call_us: N     microseconds per choose_brain call, averaged over 10 000 calls

    python3 tools/brain_route_score.py [FIXTURE]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.agent.brains import choose_brain  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "brain_route.jsonl"


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    correct = sum(
        1
        for row in rows
        if choose_brain(row["text"], tool_hit=row["tool_hit"], last_brain=row["last_brain"]) == row["want"]
    )
    started = time.perf_counter()
    for _ in range(100):
        for row in rows:
            choose_brain(row["text"], tool_hit=row["tool_hit"], last_brain=row["last_brain"])
    per_call_us = int((time.perf_counter() - started) * 1_000_000 // (100 * len(rows)))
    print(f"accuracy: {correct / len(rows):.2f}")
    print(f"per_call_us: {per_call_us}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
