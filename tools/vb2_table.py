#!/usr/bin/env python3
"""The vb2 before/after table: the metrics issue #72 task vb2 names, over a bench run's own clips.

    python3 tools/vb2_table.py <run-a.json> <run-b.json> [--clips]

``<run>`` is a bench report (``.voxa-bench/vb2-before.json``). The per-clip facts are rebuilt from
the run's ``.voxa-bench/<suite>/<clip>/events.jsonl`` and the clip's ``truth.json`` with the repo's
own ``voxa.bench.metrics.clip_facts``, then ``metrics.compute`` reads them exactly as the report
does - so ``stop_latency_p90_ms`` and ``false_stop_rate``, which did not exist when the ``main``
baseline was recorded, are measured the same way for both runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voxa.bench import metrics as M  # noqa: E402

ROWS = (
    ("stop_latency_p50_ms", "lower"),
    ("stop_latency_p90_ms", "lower"),
    ("missed_bargein_rate", "lower"),
    ("false_stop_rate", "lower"),
    ("backchannel_resume_rate", "higher"),
    ("dt_wer_penalty_pts", "lower"),
    ("echo_leak_word_rate", "lower"),
    ("user_recall_nst", "higher"),
)


def facts_of(report_path: Path, data_root: Path) -> tuple[list[dict], dict]:
    """The report and the per-clip facts behind it: the events live next to the report."""
    report = json.loads(report_path.read_text())
    facts = []
    for clip in report["clips"]:
        events_path = report_path.parent / report["suite"] / clip["id"] / "events.jsonl"
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        truth = json.loads((data_root / report["suite"] / clip["id"] / "truth.json").read_text())
        facts.append(M.clip_facts(truth, events, clip))
    return facts, report


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    data_root = Path("/home/rhy/voxa-bench-data")
    runs = []
    for path in args:
        facts, _report = facts_of(Path(path), data_root)
        runs.append((Path(path).stem, M.compute(facts, seed=0), facts))
    (na, a, fa), (nb, b, fb) = runs[0], runs[1]
    print(f"| metric | {na} | {nb} |")
    print("|---|---|---|")
    for name, direction in ROWS:
        x = (a.get(name) or {}).get("value")
        y = (b.get(name) or {}).get("value")
        mark = ""
        if x is not None and y is not None and x != y:
            mark = " better" if (y < x) == (direction == "lower") else " WORSE"
        print(f"| {name} | {fmt(x)} | {fmt(y)}{mark} |")
    if "--clips" in argv:
        for label, facts in ((na, fa), (nb, fb)):
            print(f"\n### {label}: stops against the user's span")
            for fact in facts:
                onset, offset = M._user_span(fact)
                stops = [float(event["t_s"]) for event in fact["stops"]]
                user = "-" if fact["user"] is None else f"{onset:.2f}-{offset:.2f}"
                print(f"- {fact['id']} expect={fact['expect']} user={user} "
                      f"stops={[f'{s:.2f}' for s in stops]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))