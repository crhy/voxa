#!/usr/bin/env python3
"""Score Voxa router candidates on data/router/eval.jsonl (vx18).

    python3 tools/router_eval.py [--eval PATH] --mode MODE [--json OUT]

Modes
  voxa              the CURRENT Voxa router: intents.route -> planner browser ->
                    planner command -> forced lookup -> brains.choose_brain
  ollama:MODEL      an untuned model served by Ollama (127.0.0.1:11434), with
                    the label list in the system prompt
  run:COMMAND       any fine-tuned router: one utterance per stdin line, one
                    label per stdout line (also how the vx18 tests fake a model)

Reported for every mode: accuracy per label + overall, a confusion matrix, and
p50/p95 per-call wall latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from router_make_dataset import LABELS, SYSTEM, label_voxa  # noqa: E402

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def parse_label(text: str) -> str:
    """The first label word a model said, tolerating chatter around it."""
    folded = text.strip().casefold()
    hits = [(folded.find(label), label) for label in LABELS if label in folded]
    if not hits:
        return ""
    return min(hits)[1]


def predict_ollama(model: str, text: str) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        reply = json.loads(resp.read().decode("utf-8"))
    return parse_label(reply.get("message", {}).get("content", ""))


def predict_command(command: str, text: str) -> str:
    proc = subprocess.run(
        command, shell=True, input=text + "\n",
        capture_output=True, text=True, timeout=600, check=False,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[0] if lines else ""


def make_predictor(mode: str):
    """One callable: utterance in, label out."""
    if mode == "voxa":
        return label_voxa
    if mode.startswith("ollama:"):
        model = mode.split(":", 1)[1]
        return lambda text: predict_ollama(model, text)
    if mode.startswith("run:"):
        command = mode.split(":", 1)[1]
        return lambda text: predict_command(command, text)
    raise SystemExit(f"unknown mode {mode!r} (want voxa | ollama:MODEL | run:COMMAND)")


def evaluate(rows: list[dict], predict) -> dict:
    truth = [r["messages"][2]["content"] for r in rows]
    texts = [r["messages"][1]["content"] for r in rows]
    latencies: list[float] = []
    correct = Counter()
    seen = Counter()
    confusion: Counter = Counter()
    for text, want in zip(texts, truth, strict=True):
        t0 = time.perf_counter()
        got = parse_label(str(predict(text)))
        latencies.append((time.perf_counter() - t0) * 1000)
        seen[want] += 1
        confusion[(want, got)] += 1
        if want == got:
            correct[want] += 1
    labels = [label for label in LABELS if seen[label]]
    report = {
        "rows": len(rows),
        "overall": sum(correct.values()) / max(1, len(rows)),
        "per_label": {
            label: {
                "n": seen[label],
                "accuracy": correct[label] / seen[label] if seen[label] else None,
            }
            for label in labels
        },
        "confusion": {f"{w}->{g}": n for (w, g), n in sorted(confusion.items())},
        "latency_ms": {
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[max(0, round(len(latencies) * 0.95) - 1)],
        },
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=ROOT / "data/router/eval.jsonl")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.eval.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = evaluate(rows, make_predictor(args.mode))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"mode: {args.mode}   rows: {report['rows']}   overall: {report['overall']:.3f}")
    for label, stats in report["per_label"].items():
        acc = "  -  " if stats["accuracy"] is None else f"{stats['accuracy']:.3f}"
        print(f"  {label:10} n={stats['n']:3}  acc={acc}")
    lat = report["latency_ms"]
    print(f"  latency ms  p50={lat['p50']:.3f}  p95={lat['p95']:.3f}")
    print("confusion (want->got):")
    for key, n in report["confusion"].items():
        print(f"  {key:16} {n}")


if __name__ == "__main__":
    main()
