#!/usr/bin/env python3
"""vx17: measure how distinct the designed voices sound, before rhY hears them.

Every shipped voice (voice-server/voices/<name>.wav) gets one ECAPA-TDNN speaker
embedding (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0, CPU): cosine DISTANCE
between embeddings is the "sounds clearly different" number. The vx17 bar: every
pair is at least as far apart as Maggie vs Grace, the two voices rhY already
accepts as separate. (The task suggests resemblyzer or the Whisper encoder mean;
the Whisper encoder mean was measured first and cannot separate voices on this
same-text corpus - every pair scored < 0.01 - so the ECAPA embedding is used and
documented.)

Run with the runtime venv (it has speechbrain + torch):
    /media/rhy/data/voxa-voice/venv-runtime/bin/python tools/voice_distances.py
Exit 0 when every pair clears the threshold; the report (matrix + worst pairs)
also goes to docs/notes/vx17-distances.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import wave
from pathlib import Path

EMBEDDINGS = "speechbrain/spkrec-ecapa-voxceleb"
SAVEDIR = "/media/rhy/data/voxa-voice/cache/models/ecapa"
REFERENCE_PAIR = ("maggie", "grace")


def load_voice(name: str, wavs: dict[str, Path]):
    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(str(wavs[name])) as handle:
        sr = handle.getframerate()
        x = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    x = x.astype(np.float32) / 32768.0
    if sr != 16_000:
        x = resample_poly(x, 16_000, sr)
    return x


def embed(wavs: dict[str, Path]) -> dict[str, list[float]]:
    import torch

    torch.set_num_threads(6)
    from speechbrain.inference.speaker import EncoderClassifier

    model = EncoderClassifier.from_hparams(EMBEDDINGS, savedir=SAVEDIR, run_opts={"device": "cpu"})
    out: dict[str, list[float]] = {}
    for name in wavs:
        batch = torch.from_numpy(load_voice(name, wavs))[None]
        out[name] = model.encode_batch(batch).detach().numpy().reshape(-1).tolist()
    return out


def cosine_distance(a, b) -> float:
    import numpy as np

    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(1.0 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voices", default=str(Path(__file__).resolve().parent.parent
                                                / "voice-server" / "voices"))
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent.parent
                                                / "docs" / "notes" / "vx17-distances.json"))
    args = parser.parse_args(argv)
    voices = Path(args.voices)
    wavs = {p.stem: p for p in sorted(voices.glob("*.wav"))}
    if len(wavs) < 2:
        print(f"no voices found in {voices}", file=sys.stderr)
        return 2
    embeddings = embed(wavs)
    names = sorted(embeddings)
    matrix = {a: {b: round(cosine_distance(embeddings[a], embeddings[b]), 4)
                  for b in names} for a in names}
    threshold = matrix[REFERENCE_PAIR[0]][REFERENCE_PAIR[1]]
    pairs = sorted(((matrix[a][b], a, b) for a, b in itertools.combinations(names, 2)))
    below = [(d, a, b) for d, a, b in pairs if d < threshold]
    print(f"threshold = d({REFERENCE_PAIR[0]}, {REFERENCE_PAIR[1]}) = {threshold:.4f}")
    print(f"{len(names)} voices, {len(pairs)} pairs; closest 12:")
    for d, a, b in pairs[:12]:
        flag = "  BELOW" if d < threshold else ""
        print(f"  {a:12s} {b:12s} {d:.4f}{flag}")
    report = {"embeddings": EMBEDDINGS, "threshold_pair": list(REFERENCE_PAIR),
              "threshold": threshold, "names": names, "matrix": matrix,
              "pairs_sorted": [[d, a, b] for d, a, b in pairs], "below": below,
              "pass": not below}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    if below:
        print(f"FAIL: {len(below)} pair(s) closer than Maggie vs Grace")
        return 1
    print("PASS: every pair at least as distinct as Maggie vs Grace")
    return 0


if __name__ == "__main__":
    sys.exit(main())
