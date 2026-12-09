#!/usr/bin/env python3
"""vx16b method A: Qwen3-TTS VoiceDesign — design Maggie's voice from a text
instruct and speak the test sentences directly (the design model is the runtime).

Licence check (task step 2A): Qwen3-TTS-12Hz-1.7B-VoiceDesign carries
license:apache-2.0 on the model card (code + weights), and the qwen-tts package is
Apache-2.0, so commercial use of generated audio is allowed — this method runs.
CPU only (Strata holds the GPUs; the 12 Hz speech tokenizer decodes with the model).

The 3 test sentences (tools/maggie_samples.py) become one 24 kHz mono WAV plus a
settings/provenance JSON beside it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import wave
from pathlib import Path

try:
    from tools.maggie_samples import TEST_SENTENCES
except ImportError:  # script import (sys.path[0] == tools/)
    from maggie_samples import TEST_SENTENCES

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
LICENCES = "Qwen3-TTS model+weights: Apache-2.0 (model card license:apache-2.0); qwen-tts code: Apache-2.0"
GAP_S = 0.35

# Task: "a warm, friendly, sexy Irish adult woman in her early-to-mid twenties
# (21-26)". Designed by instruct only — no real person's audio ever enters a model.
INSTRUCT = (
    "A warm, friendly, sexy Irish adult woman in her early-to-mid twenties (21-26), a clear "
    "Dublin accent, medium pitch, expressive and natural, speaking at a moderate speed into a "
    "close microphone in a quiet room; very clear audio."
)


def load_model(device: str):
    import torch
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    return model


def generate(outdir: Path, only: list[str] | None = None, device: str = "cpu") -> list[Path]:
    import numpy as np

    model = load_model(device)
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    first_at, parts, audio_s = None, [], 0.0
    for sentence in TEST_SENTENCES:
        if only and sentence not in only and "all" not in only:
            continue
        wavs, sr = model.generate_voice_design(text=[sentence], instruct=[INSTRUCT], language=["English"])
        if first_at is None:
            first_at = time.monotonic() - started
        audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        audio_s += len(audio) / sr
        parts.append(audio)
        parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
    total = time.monotonic() - started
    combined = np.concatenate(parts[:-1])
    peak = float(np.max(np.abs(combined))) or 1.0
    combined = combined * (0.9 / peak)
    wav_path = outdir / "cand-qwen-design.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes((combined * 32767).astype(np.int16).tobytes())
    provenance = {
        "method": "qwen3-tts-voicedesign",
        "model": MODEL_ID,
        "licences": LICENCES,
        "instruct": INSTRUCT,
        "language": "English",
        "settings": {"non_streaming_mode": True, "device": device},
        "sentences": list(TEST_SENTENCES),
        "text": " ".join(TEST_SENTENCES),
        "sampling_rate": int(sr),
        "channels": 1,
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "designed_not_cloned": True,
        "note": "Voice designed by text instruct with Qwen3-TTS VoiceDesign; no real speaker's audio used.",
        "first_audio_s": round(first_at, 2),
        "total_s": round(total, 2),
        "audio_s": round(audio_s, 2),
        "rtf": round(total / audio_s, 3) if audio_s else None,
    }
    wav_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"wav": str(wav_path), **{k: provenance[k] for k in ("first_audio_s", "total_s", "rtf")}}), flush=True)
    return [wav_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="/media/rhy/data/voxa-voice/samples")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    generate(Path(args.out), device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
