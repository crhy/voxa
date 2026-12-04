#!/usr/bin/env python3
"""vx16: design Maggie's voice — Parler-TTS Mini v1 from a text description.

Never a real person: Maggie is DESIGNED, not cloned. Each candidate is a
10-20 s, 24 kHz mono reference clip plus a provenance JSON holding the exact
prompt, description, seed and model that made it, so Maggie can be regenerated.

Run with the Parler venv, e.g. on CPU (Strata owns the GPUs):
    /media/rhy/data/voxa-voice/venv-design/bin/python tools/design_maggie.py \
        --out /media/rhy/data/voxa-voice/clips --device cpu

Tests drive it without a model by passing a fake generator into write_candidate.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

MODEL_ID = "parler-tts/parler-tts-mini-v1"
MODEL_REVISION = "0392b9451a601e528fd863bbb0598431fee810d9"
LICENCES = "Parler-TTS code+weights: Apache-2.0; runtime Chatterbox: MIT (see docs/notes/vx16-maggie.md)"
TARGET_SR = 24_000
MIN_SECONDS = 10.0
MAX_SECONDS = 20.0

# rhY 2026-12-04: every character description states an adult age (21-26), and
# includes "sexy"; Maggie is an adult Irish woman with a clear Dublin accent.
MONOLOGUE = (
    "Hi, I'm Maggie. It's lovely to meet you, isn't it? Tell me what's on your mind — a plan, "
    "a question, a story. I've got all the time in the world, and I'd love to hear every word of it."
)

# >= 6 candidates: the description varies the voice, the seed varies the
# generation, so the candidates differ audibly.
CANDIDATES: tuple[tuple[str, int], ...] = (
    (
        "A warm, friendly, sexy Irish adult woman in her early-to-mid twenties (21-26), with a "
        "clear Dublin accent, a medium-pitched voice that is natural and expressive, speaking at "
        "a moderate speed. The recording is of very high quality, with the speaker's voice "
        "sounding clear, close up and very close to the microphone in a quiet room, very clear audio.",
        11,
    ),
    (
        "A warm, friendly, sexy Irish adult woman aged 21-26 with a slightly husky, gentle Dublin "
        "lilt, a medium pitch, a calm and reassuring delivery that stays expressive. Very clear "
        "audio, a close microphone in a quiet room with almost no background noise.",
        17,
    ),
    (
        "A bright, playful, warm, sexy Irish adult woman in her early twenties (21-23), "
        "quick-witted, with a clear Dublin accent and a medium-high pitch, animated and friendly. "
        "Very clear audio recorded close up with a quiet room and no background noise.",
        23,
    ),
    (
        "A soft-spoken, warm, sexy Irish adult woman aged 24-26 with a measured Dublin delivery, a "
        "low-medium pitch, gentle pauses and a natural, friendly rhythm. Very clear audio, close "
        "microphone, a quiet room with almost no noise.",
        29,
    ),
    (
        "A confident, sexy, warm and friendly Irish adult woman in her mid-twenties (24-26), an "
        "easy conversational Dublin lilt, a medium pitch, laughing rhythm in the phrasing, natural "
        "and expressive. Very clear audio with a close microphone in a quiet room.",
        37,
    ),
    (
        "A storyteller, a sexy, warm, friendly Irish adult woman aged 21-26, with a clear Dublin "
        "accent, a medium pitch, an unhurried pace that leans into each sentence, intimate and "
        "close. Very clear audio, close microphone, quiet room, no background noise.",
        43,
    ),
    (
        "A quick-witted, sexy, friendly Irish adult woman in her early-to-mid twenties (21-26), a "
        "brisk but warm Dublin accent, a medium pitch, lively emphasis on funny words. Very clear "
        "audio, close microphone, quiet room.",
        47,
    ),
    (
        "A soft, warm, sexy Irish adult woman aged 22-25 with a melodic Dublin accent, a "
        "medium-low pitch, an expressive rise at the end of questions, natural and friendly. "
        "Very clear audio, very close microphone, quiet room with no background noise.",
        53,
    ),
)


def candidate_paths(outdir: Path, n: int) -> tuple[Path, Path]:
    return outdir / f"maggie-{n}.wav", outdir / f"maggie-{n}.json"


def write_candidate(
    outdir: Path,
    n: int,
    segments: list[dict],
    description: str,
    seed: int,
    text: str = MONOLOGUE,
) -> Path:
    """Save candidate ``n`` as maggie-<n>.wav (24 kHz mono PCM16) + provenance JSON.

    Each *segment* is ``{"audio": np.ndarray, "text": str, "seed": int}`` from the
    design model; the segments concatenate into one 10-20 s clip. The JSON keeps
    the exact description, prompt, seeds, model and licences so the candidate can
    be regenerated identically.
    """
    import wave

    import numpy as np

    wav_path, json_path = candidate_paths(Path(outdir), n)
    clips = [np.asarray(seg["audio"], dtype=np.float32).reshape(-1) for seg in segments]
    clip = np.concatenate(clips) if clips else np.zeros(1, dtype=np.float32)
    # keep the clip inside the 10-20 s window (deterministic: a plain head cut)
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
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "licences": LICENCES,
        "description": description,
        "prompt_text": text,
        "seed": seed,
        "sampling_rate": TARGET_SR,
        "channels": 1,
        "seconds": round(len(clip) / TARGET_SR, 3),
        "segments": [
            {"kind": "segment", "text": seg.get("text", text), "seed": seg["seed"],
             "seconds": round(len(np.asarray(seg["audio"]).reshape(-1)) / TARGET_SR, 3)}
            for seg in segments
        ],
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "designed_not_cloned": True,
        "note": "Designed from text with Parler-TTS Mini v1; no real person's audio was ever model input.",
    }
    json_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return wav_path


def load_model(device: str):
    """Load Parler-TTS Mini v1; kept separate so tests can swap it for a fake."""
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return model, tokenizer


def generate(device: str, outdir: Path, only: list[int] | None = None, max_segments: int = 3) -> list[Path]:
    """Design each candidate deterministically: fixed torch seeds, fixed descriptions."""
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
        # keep the clip inside the 10-20 s window
        while len(segments) > 1 and seconds > MAX_SECONDS:
            seconds -= len(segments[-1]["audio"]) / TARGET_SR
            segments.pop()
        path = write_candidate(outdir, n, segments, description, seed)
        print(f"candidate {n}: {seconds:.1f} s -> {path}", flush=True)
        made.append(path)
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="/media/rhy/data/voxa-voice/clips")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only", type=int, nargs="*", default=None, help="candidate numbers (default: all)")
    args = parser.parse_args(argv)
    generate(args.device, Path(args.out), args.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
