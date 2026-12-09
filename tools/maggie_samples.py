#!/usr/bin/env python3
"""vx16: run every Maggie candidate through Chatterbox (clone the designed clip).

For each designed clip in --clips (from tools/design_maggie.py), synthesize the
same 3 test sentences into --out/samples/maggie-<n>.wav for rhY to listen to and
pick a winner. The first two candidates also give the CPU timing numbers the doc
asks for: time to first audio and real-time factor over 6 sentences.

The reference clips are DESIGNED voices (Parler-TTS from text); the runtime never
receives a real person's audio. Run on the runtime venv; --device cpu here because
Strata serves both cards (pick cuda only when one has >= 4 GB free).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

TEST_SENTENCES = (
    "Good morning — I'm Maggie, and I'll be your voice from now on.",
    "Tell me what you'd like to do next, and I'll take care of it right away.",
    "That's a lovely idea; let's find somewhere quiet and have a look together, shall we?",
)


def load_model(device: str):
    from chatterbox.tts import ChatterboxTTS

    return ChatterboxTTS.from_pretrained(device=device)


def measure(model, ref: Path, sentences: list[str], out_path: Path, gap=0.35) -> dict:
    import numpy as np

    started = time.monotonic()
    first_audio_at = None
    parts = []
    audio_seconds = 0.0
    for sentence in sentences:
        wav = model.generate(sentence, audio_prompt_path=str(ref))
        if first_audio_at is None:
            first_audio_at = time.monotonic() - started
        data = wav.squeeze().cpu().numpy()
        audio_seconds += len(data) / model.sr
        parts.append(data)
        parts.append(np.zeros(int(gap * model.sr), dtype=data.dtype))
    total = time.monotonic() - started
    combined = np.concatenate(parts[:-1])
    peak = float(np.max(np.abs(combined))) or 1.0
    combined = combined * (0.95 / peak)
    with wave.open(str(out_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(model.sr)
        handle.writeframes((combined * 32767).astype(np.int16).tobytes())
    return {
        "reference": str(ref),
        "sentences": len(sentences),
        "first_audio_s": round(first_audio_at, 2),
        "total_s": round(total, 2),
        "audio_s": round(audio_seconds, 2),
        "rtf": round(total / audio_seconds, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", default="/media/rhy/data/voxa-voice/clips")
    parser.add_argument("--out", default="/media/rhy/data/voxa-voice")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    clips_dir = Path(args.clips)
    samples_dir = Path(args.out) / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.device)
    print(f"chatterbox ready on {args.device}, sr={model.sr}", flush=True)

    measures = []
    clips = sorted(clips_dir.glob("maggie-*.wav"), key=lambda p: int(p.stem.split("-")[1]))
    for ref in clips:
        n = ref.stem.split("-")[1]
        sentences = list(TEST_SENTENCES)
        out = samples_dir / f"maggie-{n}.wav"
        record = measure(model, ref, sentences, out)
        record["candidate"] = int(n)
        measures.append(record)
        print(json.dumps(record), flush=True)
    (samples_dir / "MEASURED.json").write_text(json.dumps(measures, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
