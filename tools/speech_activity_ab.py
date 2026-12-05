#!/usr/bin/env python3
"""Task vj01: Silero VAD (Voxa's speech-activity detector) vs Qwen-Audio-3.1-Jev-Tiny.

Runs every clip of tests/fixtures/speech_activity/ (20 speech / 20 non-speech)
through both detectors and reports accuracy plus per-decision latency:
  * Silero VAD via voxa.voicedetect.VoiceDetector (the app path: 16 kHz PCM,
    32 ms windows, 0.5 threshold) - decision = mean window probability > 0.5;
  * Jev-Tiny Noul on the whole clip ("Does this audio contain at least 0.2
    seconds of spoken words?", the checkpoint's trained wording);
  * Jev-Tiny streaming (160 ms steps, the paper's claimed interface) - decision
    = mean of the step probabilities > 0.5.

Run from the repo root with the bench venv:

    OMP_NUM_THREADS=1 .venv-jev/bin/python tools/speech_activity_ab.py \
        [--fixtures tests/fixtures/speech_activity] [--out .voxa-bench/out/speech_activity]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

JEV_SPEECH_QUESTION = "Does this audio contain at least 0.2 seconds of spoken words?"
JEV_SPEECH_CRITERIA = {"true": "Yes.", "false": "No."}
JEV_STREAM_QUESTION = "Is human speech active now?"
CHUNK_SAMPLES = 2560  # Jev-Tiny streaming step: 160 ms at 16 kHz


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"median_ms": round(statistics.median(ordered) * 1000, 1),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))] * 1000, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path, default=REPO / "tests" / "fixtures" / "speech_activity")
    ap.add_argument("--out", type=Path, default=REPO / ".voxa-bench" / "out" / "speech_activity")
    ap.add_argument("--jev-checkpoint", type=Path,
                    default=REPO / ".voxa-bench" / "models" / "Qwen-Audio-3.1-Jev-Tiny")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(1)
    labels_doc = json.loads((args.fixtures / "labels.json").read_text())
    labels = [item["label"] for item in labels_doc]
    pcm_by_file = {}
    for item in labels_doc:
        with wave.open(str(args.fixtures / item["file"])) as wav:
            pcm_by_file[item["file"]] = wav.readframes(wav.getnframes())

    # ---- Silero (Voxa's shipped detector) ------------------------------------
    from voxa.voicedetect import VoiceDetector

    silero_prob: dict[str, float] = {}
    silero_voiced: dict[str, float] = {}
    silero_ms: dict[str, float] = {}
    silero_load = time.perf_counter()
    for item in labels_doc:
        det = VoiceDetector(threshold=args.threshold)
        pcm = pcm_by_file[item["file"]]
        t0 = time.perf_counter()
        for i in range(0, len(pcm), 320):
            det.feed(pcm[i:i + 320])
        silero_ms[item["file"]] = time.perf_counter() - t0
        silero_prob[item["file"]] = float(np.mean(det.probs))
        silero_voiced[item["file"]] = float(np.mean(np.array(det.probs) > args.threshold))
    silero_load = time.perf_counter() - silero_load

    # ---- Jev-Tiny: full-clip Noul and streaming -----------------------------
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import probabilities_for, streaming_inputs
    from qwen_audio_jev.protocol import normalize_request

    ckpt = str(args.jev_checkpoint)
    jev_load0 = time.perf_counter()
    processor = JevProcessor.from_pretrained(ckpt, max_length=2048)
    model = JevForAudioDecision.from_pretrained(ckpt, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="sdpa")
    model.eval()
    jev_load = time.perf_counter() - jev_load0

    noul_prob: dict[str, float] = {}
    noul_ms: dict[str, float] = {}
    stream_mean: dict[str, float] = {}
    stream_max: dict[str, float] = {}
    stream_ms: dict[str, float] = {}
    for item in labels_doc:
        path = str(args.fixtures / item["file"])
        request = {"task": "noul", "question_id": "q1", "question": JEV_SPEECH_QUESTION,
                   "criteria": JEV_SPEECH_CRITERIA, "audio": [path]}
        inputs = processor(normalize_request(request))
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model(**inputs)
        noul_ms[item["file"]] = time.perf_counter() - t0
        noul_prob[item["file"]] = float(output.noul_logits[0].float().sigmoid())

        inputs, samples = streaming_inputs(processor, {
            "task": "noul", "question_id": "q1", "question": JEV_STREAM_QUESTION, "audio": [path]},
            pad_final_chunk=True)
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model(**inputs)
        stream_ms[item["file"]] = time.perf_counter() - t0
        probs = probabilities_for(output, "noul", len(inputs["speech"]), streaming=True)
        probs = [float(p) for p in probs]
        stream_mean[item["file"]] = float(np.mean(probs))
        stream_max[item["file"]] = float(np.max(probs))

    methods = [
        ("Silero VAD 0.5", silero_prob, "mean_window_prob > 0.5", silero_ms),
        ("Jev-Tiny noul", noul_prob, "prob > 0.5", noul_ms),
        ("Jev-Tiny streaming mean", stream_mean, "mean step prob > 0.5", stream_ms),
        ("Jev-Tiny streaming max", stream_max, "max step prob > 0.5", stream_ms),
    ]
    summary = {}
    for name, probs, rule, lat in methods:
        decided = [probs[item["file"]] > args.threshold for item in labels_doc]
        acc = sum(1 for lab, dec in zip(labels, decided, strict=False) if (lab == "speech") == dec) / len(labels)
        fp = sum(dec for lab, dec in zip(labels, decided, strict=False) if lab == "non-speech") / 20
        fn = sum(not dec for lab, dec in zip(labels, decided, strict=False) if lab == "speech") / 20
        summary[name] = {"accuracy": round(acc, 4), "false_speech_on_nonspeech": round(fp, 4),
                         "missed_speech": round(fn, 4), "rule": rule,
                         "latency_ms_per_clip": stats([lat[item["file"]] for item in labels_doc])}

    result = {"n": len(labels_doc), "threshold": args.threshold,
              "silero_load_s": round(silero_load, 2), "jev_load_s": round(jev_load, 2),
              "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
              "summary": summary,
              "per_clip": [{"file": item["file"], "label": item["label"],
                            "kind": item["kind"],
                            "silero": round(silero_prob[item["file"]], 3),
                            "voiced_fraction": round(silero_voiced[item["file"]], 3),
                            "jev_noul": round(noul_prob[item["file"]], 3),
                            "jev_stream_mean": round(stream_mean[item["file"]], 3),
                            "jev_stream_max": round(stream_max[item["file"]], 3)}
                           for item in labels_doc]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.with_name(args.out.name + ".json")).write_text(json.dumps(result, indent=1))

    print(json.dumps(summary, indent=1))
    print("\n| clip | label | silero | voiced | jev noul | jev strm mean | jev strm max |")
    for row in result["per_clip"]:
        print(f"| {row['file']} | {row['label']} | {row['silero']:.3f} | "
              f"{row['voiced_fraction']:.2f} | {row['jev_noul']:.3f} | "
              f"{row['jev_stream_mean']:.3f} | {row['jev_stream_max']:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
