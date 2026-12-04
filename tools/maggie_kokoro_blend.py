#!/usr/bin/env python3
"""vx16b method C: Maggie candidates from Kokoro-82M voice BLENDS.

Kokoro (https://huggingface.co/hexgrad/Kokoro-82M, Apache-2.0 model and code; the
onnx-community ONNX export is Apache-2.0 too) is fast on CPU. A blend is a weighted
mean of the female British/American style embeddings (af_* and bf_* only), so the
result is a new female voice that belongs to nobody — no reference clip, no
Chatterbox, no accent control (the task knows: screening plus ranking must hold it
to the adult-female F0 and clarity bars).

Every candidate is the same 3 test sentences (tools/maggie_samples.py) plus a
settings JSON beside it: blend, weights, model/revision, kokoro settings, and the
measured audio facts — so it can be regenerated exactly (Kokoro on ONNX is
deterministic for a fixed blend).

Run with the runtime venv:
    /media/rhy/data/voxa-voice/venv-runtime/bin/python tools/maggie_kokoro_blend.py \
        --out /media/rhy/data/voxa-voice/samples/cand-kokoro-N.wav
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import wave
from pathlib import Path

try:  # package import (tests) or script import (sys.path[0] == tools/)
    from tools.maggie_samples import TEST_SENTENCES
except ImportError:  # pragma: no cover
    from maggie_samples import TEST_SENTENCES

MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
MODEL_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
LICENCES = "Kokoro-82M model+code: Apache-2.0 (hexgrad/Kokoro-82M); ONNX export: Apache-2.0 (onnx-community)"
GAP_S = 0.35

# Female voice embeddings only (af_* American female, bf_* British female): the blend
# is always female, and named after its parts for the samples filename.
BLENDS: tuple[tuple[str, dict[str, float]], ...] = (
    ("emma-heart", {"bf_emma": 0.5, "af_heart": 0.5}),
    ("isabella-alice", {"bf_isabella": 0.5, "bf_alice": 0.5}),
    ("emma-isabella-lily", {"bf_emma": 0.34, "bf_isabella": 0.33, "bf_lily": 0.33}),
    ("heart-alice-lily-emma", {"af_heart": 0.25, "bf_alice": 0.25, "bf_lily": 0.25, "bf_emma": 0.25}),
    ("heart-emma", {"af_heart": 0.7, "bf_emma": 0.3}),
    ("sarah-heart-emma-alice", {"af_heart": 0.4, "af_sarah": 0.2, "bf_emma": 0.2, "bf_alice": 0.2}),
    ("nicole-heart", {"af_nicole": 0.5, "af_heart": 0.5}),
    ("lily-emma", {"bf_lily": 0.5, "bf_emma": 0.5}),
)

# kokoro settings that stay fixed across candidates (length=1.0 = model tempo).
SETTINGS = {"speed": 1.0, "lang": "en-us", "sentence_pause": 0.25, "clause_pause": 0.1}


def load_voice(voices_dir: Path, name: str):
    """One Kokoro style embedding: 510 rows x 256 float32 (the ONNX .bin layout)."""
    import numpy as np

    raw = (voices_dir / f"{name}.bin").read_bytes()
    return np.frombuffer(raw, dtype=np.float32).reshape(510, 1, 256)


def blend_style(voices_dir: Path, weights: dict[str, float]):
    """Weighted mean of female style embeddings — a new voice that is nobody's."""
    import numpy as np

    import numpy as np

    total = sum(weights.values())
    parts = [load_voice(voices_dir, name) * (w / total) for name, w in weights.items()]
    style = parts[0].copy()
    for part in parts[1:]:
        style += part
    return style


def write_sample(out_path: Path, style, kokoro, settings: dict) -> dict:
    """The 3 test sentences into one 24 kHz mono WAV; returns measured facts."""
    import time

    import numpy as np

    started = time.monotonic()
    first_at, parts, audio_s = None, [], 0.0
    for sentence in TEST_SENTENCES:
        audio, sr = kokoro.create(sentence, voice=style, speed=settings["speed"], lang=settings["lang"])
        if first_at is None:
            first_at = time.monotonic() - started
        audio_s += len(audio) / sr
        parts.append(audio)
        parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
    combined = np.concatenate(parts[:-1])
    peak = float(np.max(np.abs(combined))) or 1.0
    combined = combined * (0.9 / peak)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes((combined * 32767).astype(np.int16).tobytes())
    total = time.monotonic() - started
    return {"first_audio_s": round(first_at, 2), "total_s": round(total, 2), "audio_s": round(audio_s, 2),
            "rtf": round(total / audio_s, 3)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="/media/rhy/data/voxa-voice/cache/hf/hub/models--onnx-community--Kokoro-82M-v1.0-ONNX/snapshots/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model.onnx")
    parser.add_argument("--voices", default="/media/rhy/data/voxa-voice/cache/hf/hub/models--onnx-community--Kokoro-82M-v1.0-ONNX/snapshots/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices")
    parser.add_argument("--out", default="/media/rhy/data/voxa-voice/samples")
    parser.add_argument("--only", nargs="*", default=None, help="blend names (default: all)")
    args = parser.parse_args(argv)

    from kokoro_onnx import Kokoro

    # voices_path is only validated, never needed: the style arrays are passed directly.
    voices_dir = Path(args.voices)
    merged = voices_dir / "voices_merged.npz"
    import numpy as np

    np.savez(merged, **{name: load_voice(voices_dir, name) for name in
                        {v for _n, w in BLENDS for v in w}})
    kokoro = Kokoro(args.model, str(merged))
    outdir = Path(args.out)
    made = []
    for i, (name, weights) in enumerate(BLENDS, start=1):
        if args.only and name not in args.only:
            continue
        style = blend_style(voices_dir, weights)
        wav_path = outdir / f"cand-kokoro-{i}-{name}.wav"
        measured = write_sample(wav_path, style, kokoro, SETTINGS)
        provenance = {
            "method": "kokoro-blend",
            "blend_name": name,
            "voices": weights,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "licences": LICENCES,
            "settings": SETTINGS,
            "sentences": list(TEST_SENTENCES),
            "text": " ".join(TEST_SENTENCES),
            "sampling_rate": 24000,
            "channels": 1,
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "designed_not_cloned": True,
            "note": "Kokoro-82M weighted voice blend; a new female voice from embeddings only.",
            **measured,
        }
        wav_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(json.dumps({"blend": name, "wav": str(wav_path), **measured}), flush=True)
        made.append(wav_path)
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
