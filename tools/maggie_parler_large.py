#!/usr/bin/env python3
"""vx16b method B: design Maggie with Parler-TTS Large v1, descriptions that pin
gender/age/accent/quality (the task's own phrasing), then the clip is voiced by
the Chatterbox runtime (tools/maggie_samples.py) like every vx16 clip.

Licences (docs/notes/vx16-maggie.md): Parler-TTS code+weights Apache-2.0; Chatterbox MIT.
CPU only (Strata holds the GPUs). Every candidate keeps its exact description, seed
and prompt in the provenance JSON beside the clip.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

try:
    from tools.design_maggie import MONOLOGUE
except ImportError:  # script import (sys.path[0] == tools/)
    from design_maggie import MONOLOGUE

MODEL_ID = "parler-tts/parler-tts-large-v1"
MODEL_REVISION = "50cb4b874c83902f930d7c2e753224c15654f11e"
LICENCES = "Parler-TTS code+weights: Apache-2.0; runtime Chatterbox: MIT (see docs/notes/vx16-maggie.md)"
TARGET_SR = 24_000
MIN_SECONDS = 10.0
MAX_SECONDS = 20.0

# Task vx16b method B: descriptions pin gender, age, accent and recording quality.
# (vx16's failures: "all sounded like bad men"; these say young adult woman, explicitly.)
CANDIDATES: tuple[tuple[str, int], ...] = (
    (
        "A young adult woman, early twenties, with a warm Irish accent speaks in a friendly, "
        "expressive, slightly breathy voice. Very clear, close-up recording.",
        11,
    ),
    (
        "A young adult woman aged 21 to 26, with a clear Dublin Irish accent, speaks in a warm, "
        "friendly, medium-pitched voice that is expressive and natural. Very clear, close-up "
        "recording in a quiet room, her voice very close to the microphone.",
        17,
    ),
    (
        "A young adult woman in her mid twenties with a gentle Irish accent speaks at a moderate "
        "speed in a soft, warm, confident voice with a melodic lilt. Very clear, close-up "
        "recording, high audio quality, no background noise.",
        23,
    ),
)


def candidate_paths(outdir: Path, n: int) -> tuple[Path, Path]:
    return outdir / f"maggie-large-{n}.wav", outdir / f"maggie-large-{n}.json"


def write_candidate(outdir: Path, n: int, segments: list[dict], description: str, seed: int) -> Path:
    """Same 24 kHz mono PCM16 + provenance layout as tools/design_maggie.write_candidate."""
    import wave

    import numpy as np

    wav_path, json_path = candidate_paths(Path(outdir), n)
    clips = [np.asarray(seg["audio"], dtype=np.float32).reshape(-1) for seg in segments]
    clip = np.concatenate(clips) if clips else np.zeros(1, dtype=np.float32)
    if len(clip) > TARGET_SR * MAX_SECONDS:
        clip = clip[: int(TARGET_SR * MAX_SECONDS)]
    peak = float(np.max(np.abs(clip))) or 1.0
    clip = clip * (0.95 / peak)
    pcm = (clip * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(TARGET_SR)
        handle.writeframes(pcm.tobytes())
    provenance = {
        "voice": "maggie",
        "method": "parler-large-design",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "licences": LICENCES,
        "description": description,
        "prompt_text": MONOLOGUE,
        "seed": seed,
        "sampling_rate": TARGET_SR,
        "channels": 1,
        "seconds": round(len(clip) / TARGET_SR, 3),
        "segments": [
            {"kind": "segment", "text": seg.get("text", MONOLOGUE), "seed": seg["seed"],
             "seconds": round(len(np.asarray(seg["audio"]).reshape(-1)) / TARGET_SR, 3)}
            for seg in segments
        ],
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "designed_not_cloned": True,
        "note": "Designed from text with Parler-TTS Large v1; no real person's audio was ever model input.",
    }
    json_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return wav_path


def load_model(device: str):
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return model, tokenizer


def generate(device: str, outdir: Path, only: list[int] | None = None, max_segments: int = 3) -> list[Path]:
    import numpy as np
    import torch

    model, tokenizer = load_model(device)
    outdir.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    for n, (description, seed) in enumerate(CANDIDATES, start=1):
        if only and n not in only:
            continue
        segments: list[dict] = []
        seconds = 0.0
        seg_seed = seed
        while seconds < MIN_SECONDS and len(segments) < max_segments:
            torch.manual_seed(seg_seed)
            input_ids = tokenizer(description, return_tensors="pt").input_ids.to(device)
            prompt_input_ids = tokenizer(MONOLOGUE, return_tensors="pt").input_ids.to(device)
            generation = model.generate(
                input_ids=input_ids, prompt_input_ids=prompt_input_ids, max_new_tokens=1_536
            )
            audio = np.asarray(generation.cpu().numpy().squeeze(), dtype=np.float32).reshape(-1)
            segments.append({"audio": audio, "text": MONOLOGUE, "seed": seg_seed})
            seconds += len(audio) / TARGET_SR
            seg_seed += 1
            print(f"candidate {n}: {seconds:.1f} s so far", flush=True)
        while len(segments) > 1 and seconds > MAX_SECONDS:
            seconds -= len(segments[-1]["audio"]) / TARGET_SR
            segments.pop()
        path = write_candidate(outdir, n, segments, description, seed)
        print(f"candidate {n}: {seconds:.1f} s -> {path}", flush=True)
        made.append(path)
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="/media/rhy/data/voxa-voice/clips-large")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only", type=int, nargs="*", default=None)
    args = parser.parse_args(argv)
    generate(args.device, Path(args.out), args.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
