#!/usr/bin/env python3
"""Task vj01: Smart Turn v3.1 (Voxa's shipped end-of-turn model) vs Qwen-Audio-3.1-Jev-Tiny.

Runs every clip of tests/fixtures/turn_end/ through both classifiers and reports
accuracy, the false-"finished" rate (cutting a speaker off - the costly error)
and the false-incomplete rate, plus per-decision latency on CPU with a single
thread, and peak RAM. Jev-Tiny is also asked as a Choice over [finished, not
finished]; Smart Turn's verdict is its published probability > 0.5 threshold.

Run from the repo root with the bench venv (torch + transformers + the Jev SDK
+ onnxruntime):

    OMP_NUM_THREADS=1 .venv-jev/bin/python tools/turn_end_ab.py \
        [--fixtures tests/fixtures/turn_end] [--out .voxa-bench/out/turn_end_ab]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_FIXTURES = REPO / "tests" / "fixtures" / "turn_end"
DEFAULT_JEV_CKPT = REPO / ".voxa-bench" / "models" / "Qwen-Audio-3.1-Jev-Tiny"
DEFAULT_BENCH_DATA = "/home/rhy/voxa-bench-data"

# The Smart Turn noul wording the Jev-Tiny checkpoint was trained on (the SDK's
# turn_completion demo request); the task's own phrasing is kept as the false
# criterion to keep the proposition pair explicit.
JEV_NOUN_QUESTION = "Has the speaker finished their current conversational turn by the end of this audio?"
JEV_CRITERIA = {"true": "The speaker has finished their turn.",
                "false": "The speaker has not finished their turn."}
JEV_CHOICE = {"finished": "The speaker has finished their turn.",
              "not_finished": "The speaker has not finished their turn."}


def read_pcm16(path: Path) -> bytes:
    import wave

    with wave.open(str(path)) as wav:
        if wav.getframerate() != 16000 or wav.getnchannels() != 1:
            raise ValueError(f"{path} is not 16 kHz mono")
        return wav.readframes(wav.getnframes())


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"median_ms": round(statistics.median(ordered) * 1000, 1),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))] * 1000, 1),
            "min_ms": round(ordered[0] * 1000, 1), "max_ms": round(ordered[-1] * 1000, 1)}


def confusion(labels: list[str], decisions: list[bool]) -> tuple[float, float, float]:
    """(accuracy, false finished on incomplete, false incomplete on complete)."""
    correct = sum(1 for lab, decided in zip(labels, decisions, strict=False) if (lab == "complete") == decided)
    incomplete = [d for lab, d in zip(labels, decisions, strict=False) if lab == "incomplete"]
    complete = [d for lab, d in zip(labels, decisions, strict=False) if lab == "complete"]
    false_finished = sum(incomplete) / len(incomplete) if incomplete else float("nan")
    false_incomplete = sum(not d for d in complete) / len(complete) if complete else float("nan")
    return correct / len(labels), false_finished, false_incomplete


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    ap.add_argument("--out", type=Path, default=REPO / ".voxa-bench" / "out" / "turn_end_ab")
    ap.add_argument("--jev-checkpoint", type=Path, default=DEFAULT_JEV_CKPT)
    ap.add_argument("--no-jev", action="store_true")
    ap.add_argument("--no-smart-turn", action="store_true")
    args = ap.parse_args()

    labels_doc = json.loads((args.fixtures / "labels.json").read_text())
    clips = [(item, read_pcm16(args.fixtures / item["file"])) for item in labels_doc]
    labels = [item["label"] for item in labels_doc]

    rows: list[dict] = []
    load_info: dict[str, float] = {}
    threads = 1

    smart_rows: dict[str, list[float | None]] = {}
    if not args.no_smart_turn:
        from voxa.endpoint import SMART_TURN_THRESHOLD, SmartTurn, smart_turn_model_path

        model_path = smart_turn_model_path(data_root=DEFAULT_BENCH_DATA)
        if not model_path:
            raise SystemExit("smart turn model not found (VOXA_BENCH_DATA)")
        engine = SmartTurn.shared(model_path)
        if not engine.available:
            raise SystemExit(f"smart turn unusable: {engine.error}")
        for item, pcm in clips:
            engine.probability(pcm)  # warm-up run (first call builds the mel basis)
            lat, probs = [], []
            for _ in range(2):
                t0 = time.perf_counter()
                prob = engine.probability(pcm)
                lat.append(time.perf_counter() - t0)
                probs.append(prob)
            smart_rows[item["file"]] = [float(np.median(probs)), float(np.median(lat))]
        rows.append({"method": "smart_turn_v3.1", "threshold": SMART_TURN_THRESHOLD, "rows": smart_rows})

    jev_noul: dict[str, float] = {}
    jev_choice: dict[str, float] = {}
    jev_lat: dict[str, float] = {}
    jev_choice_lat: dict[str, float] = {}
    if not args.no_jev:
        import torch

        torch.set_num_threads(threads)
        from qwen_audio_jev.hf import JevForAudioDecision
        from qwen_audio_jev.hf.processing_jev import JevProcessor
        from qwen_audio_jev.protocol import normalize_request

        ckpt = str(args.jev_checkpoint)
        t0 = time.perf_counter()
        processor = JevProcessor.from_pretrained(ckpt, max_length=2048)
        model = JevForAudioDecision.from_pretrained(ckpt, dtype=torch.bfloat16,
                                                    local_files_only=True,
                                                    attn_implementation="sdpa")
        model.eval()
        load_info["jev_load_s"] = round(time.perf_counter() - t0, 2)
        load_info["jev_params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

        def run_jev(item: dict, task: str) -> tuple[float, float]:
            request = {"task": task, "question_id": "q1", "question": JEV_NOUN_QUESTION,
                       "criteria": JEV_CRITERIA if task == "noul" else JEV_CHOICE,
                       "audio": [str(args.fixtures / item["file"])]}
            inputs = processor(normalize_request(request))
            with torch.inference_mode():
                output = model(**inputs)
            if task == "noul":
                return float(output.noul_logits[0].float().sigmoid().item())
            probs = output.choice_logits[0, :2].float().softmax(-1)
            return float(probs[0])

        for item, _pcm in clips:
            run_jev(item, "noul")   # warm-up with this clip's inputs
            run_jev(item, "choice")
            t0 = time.perf_counter()
            jev_noul[item["file"]] = run_jev(item, "noul")
            jev_lat[item["file"]] = time.perf_counter() - t0
            t0 = time.perf_counter()
            jev_choice[item["file"]] = run_jev(item, "choice")
            jev_choice_lat[item["file"]] = time.perf_counter() - t0

    # ---- verdicts and metrics -----------------------------------------------
    files = [item["file"] for item in labels_doc]
    per_clip: dict[str, dict] = {}

    methods: dict[str, dict] = {}
    if smart_rows:
        decided = [smart_rows[f][0] > 0.5 for f in files]
        methods["Smart Turn v3.1"] = {
            "prob": [smart_rows[f][0] for f in files],
            "decided": decided,
            "lat": [smart_rows[f][1] for f in files],
        }
    if jev_noul:
        methods["Jev-Tiny noul"] = {"prob": [jev_noul[f] for f in files],
                                    "decided": [jev_noul[f] > 0.5 for f in files],
                                    "lat": [jev_lat[f] for f in files]}
        methods["Jev-Tiny choice"] = {"prob": [jev_choice[f] for f in files],
                                      "decided": [jev_choice[f] > 0.5 for f in files],
                                      "lat": [jev_choice_lat[f] for f in files]}

    for m in methods.values():
        acc, ff, fi = confusion(labels, m["decided"])
        m["accuracy"] = acc
        m["false_finished"] = ff
        m["false_incomplete"] = fi
        m["latency"] = stats(m["lat"])

    for i, f in enumerate(files):
        per_clip[f] = {"label": labels[i],
                      **{f"{name}": {"prob": round(m["prob"][i], 4), "decided": m["decided"][i]}
                         for name, m in methods.items()}}

    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "n": len(files),
        "complete": labels.count("complete"),
        "incomplete": labels.count("incomplete"),
        "threads": threads,
        "device": "cpu",
        "load_s": load_info,
        "peak_rss_mb": round(peak_kb / 1024.0, 1),
        "methods": {name: {"accuracy": round(m["accuracy"], 4),
                           "false_finished_on_incomplete": round(m["false_finished"], 4),
                           "false_incomplete_on_complete": round(m["false_incomplete"], 4),
                           "latency": m["latency"]}
                    for name, m in methods.items()},
        "per_clip": per_clip,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.with_name(args.out.name + ".json")).write_text(json.dumps(result, indent=1))

    lines = ["# turn_end A/B: Smart Turn v3.1 vs Qwen-Audio-3.1-Jev-Tiny", ""]
    lines.append(f"clips: {result['n']} ({result['complete']} complete / "
                 f"{result['incomplete']} incomplete), device: cpu, "
                 f"threads: {threads}, model load: {load_info}")
    lines.append("")
    lines.append("| clip | label | " + " | ".join(f"{n} p" for n in methods) + " |")
    lines.append("|---|---|" + "---|" * len(methods))
    for i, f in enumerate(files):
        vals = " | ".join(f"{methods[name]['prob'][i]:.3f}{'*' if methods[name]['decided'][i] else ''}"
                          for name in methods)
        lines.append(f"| {f} | {labels[i]} | {vals} |")
    lines.append("")
    lines.append("| method | accuracy | false finished (on incomplete) | false incomplete (on complete) | median ms | p95 ms |")
    lines.append("|---|---|---|---|---|---|")
    for name, m in methods.items():
        lines.append(f"| {name} | {m['accuracy']*100:.1f}% | {m['false_finished']*100:.1f}% | "
                     f"{m['false_incomplete']*100:.1f}% | {m['latency']['median_ms']} | {m['latency']['p95_ms']} |")
    lines.append("")
    lines.append(f"peak RSS: {result['peak_rss_mb']} MB; load: {load_info}")
    text = "\n".join(lines) + "\n"
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
