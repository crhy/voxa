#!/usr/bin/env python3
"""Release gate for the paused-mode suite (crhy/voxa#136): zero false actions or no release.

While paused, nothing may reach a Voxa but an addressed wake word. The VoxaTest
paused suite (``voxatest/data/test_cases_paused.json``, judged through the real
hearing pipeline by ``voxatest/paused.py``) measures that: every background-speech
case that woke her or made her act is a false action. The release workflow runs
this on tags and main (``.github/workflows/build.yml``) and fails the build when
the count is not 0, printing each false action.

Standard library only, so it runs anywhere CI does:

    python3 tools/paused_release_gate.py                 # run the suite, then gate it
    python3 tools/paused_release_gate.py --report R.json # gate an existing run report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAUSED_CASES = "voxatest/data/test_cases_paused.json"


def false_actions(report: dict[str, Any]) -> list[dict[str, str]]:
    """Each false action of a VoxaTest run report: a background-speech case that a
    paused Voxa woke or acted on. One entry per case, with what she actually heard."""
    actions: list[dict[str, str]] = []
    for result in report.get("results") or []:
        if not isinstance(result, dict):
            continue
        offline = result.get("offline")
        paused = offline.get("paused") if isinstance(offline, dict) else None
        if not isinstance(paused, dict) or paused.get("wake") or not paused.get("acted"):
            continue
        heard = " / ".join(
            str(row.get("heard", "")) for row in paused.get("rows") or []
            if isinstance(row, dict) and row.get("acted") and str(row.get("heard", "")).strip()
        )
        actions.append({"case_id": str(result.get("case_id", "")), "heard": heard})
    return actions


def paused_case_count(report: dict[str, Any]) -> int:
    """How many paused cases the report measured (0 means the suite did not run)."""
    return sum(
        1 for result in report.get("results") or []
        if isinstance(result, dict) and isinstance(result.get("offline"), dict)
        and isinstance(result["offline"].get("paused"), dict)
    )


def run_suite(report_path: Path) -> int:
    """Run the paused suite offline (espeak rendering, Whisper, no speakers, no mic)."""
    command = [
        sys.executable, "-m", "voxatest", "run", "--offline-audio",
        "--cases", PAUSED_CASES, "--json-report", str(report_path),
    ]
    return subprocess.call(command, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path,
                        help="gate an existing VoxaTest run report instead of running the suite")
    args = parser.parse_args(argv)

    if args.report is not None:
        report_path = args.report
    else:
        report_path = ROOT / ".voxa-bench" / "paused-release-gate.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        status = run_suite(report_path)
        if status != 0:
            print(f"Paused suite run failed (exit {status}).", file=sys.stderr)
            return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    measured = paused_case_count(report)
    if measured == 0:
        print(f"No paused cases measured in {report_path}: the suite did not run.", file=sys.stderr)
        return 1
    actions = false_actions(report)
    if actions:
        print(f"Paused release gate FAILED: {len(actions)} false action(s) of {measured} cases:")
        for action in actions:
            print(f"  false action {action['case_id']}: heard {action['heard']!r}")
        return 1
    print(f"Paused release gate passed: 0 false actions of {measured} paused cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())