"""Turn the logged review disagreements into VoxaTest cases and print the report.

The manual/periodic data tool of crhy/voxa#116 §6: reads the review-case log and
the turn log (overridable by argv), writes the converted cases to
voxatest/data/review_cases_generated.json - a new file, never one of the
shipped case files - and prints the §6 report. Nothing here is wired into the
live query path, and no model, network or audio is touched: empty or missing
inputs give an empty conversion and a zero report, never a crash.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from voxa.agent.brainreview import default_review_case_path
from voxa.agent.reviewloop import cases_from_reviews, read_jsonl, render_report, review_report
from voxa.agent.turnlog import default_path
from voxatest.cases import save_cases

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "voxatest" / "data" / "review_cases_generated.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reviews", type=Path, default=default_review_case_path(), help="the review-case JSONL log")
    parser.add_argument("--turns", type=Path, default=default_path(), help="the turn-log JSONL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the generated cases are written")
    args = parser.parse_args(argv)

    review_rows = read_jsonl(args.reviews)
    turn_rows = read_jsonl(args.turns)
    cases = cases_from_reviews(review_rows)
    save_cases(args.out, cases)
    print(render_report(review_report(turn_rows, review_rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())