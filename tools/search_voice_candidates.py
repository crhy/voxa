#!/usr/bin/env python3
"""vx17: ECAPA-verified blend search for problem characters.

For each character, render every same-gender two-voice blend (plus a filtered single
when --anchor is given), embed the render with ECAPA-TDNN and score it by its WORST
cosine distance to every already-shipped voice. Prints the top blends; design_voices.py
then renders + screens + installs the chosen ones for real.

Run with the runtime venv:
    HF_HOME=/media/rhy/data/voxa-voice/cache/hf \
    /media/rhy/data/voxa-voice/venv-runtime/bin/python tools/search_voice_candidates.py \
        charlotte etienne layla --top 8
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import design_voices as dv  # noqa: E402
from voice_distances import cosine_distance, embed, load_voice  # noqa: E402

VOICES = Path(dv.__file__).resolve().parent.parent / "voice-server" / "voices"


def blend_space(gender: str, anchor: str | None) -> list[dict[str, float]]:
    """Same-gender two-voice blends; with an anchor, blends keeping it at >= 0.4."""
    names = sorted(p.stem for p in Path(dv.DEFAULT_EMBEDS).glob("*.bin") if p.stem[1] != ("m" if gender == "female" else "f"))
    seen: set[tuple] = set()
    space: list[dict[str, float]] = []
    for a, b in itertools.permutations(names, 2):
        for w in ((0.7, 0.3), (0.6, 0.4)):
            blend = {a: w[0], b: w[1]}
            key = tuple(sorted(blend.items()))
            if (anchor and blend.get(anchor, 0.0) < 0.4) or key in seen:
                continue
            seen.add(key)
            space.append(blend)
    return space


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("characters", nargs="+")
    parser.add_argument("--anchor", action="append", default=[],
                        help="character=voice: keep this voice at >= 0.4 in every blend")
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()

    import numpy as np
    import torch
    from kokoro_onnx import Kokoro
    from speechbrain.inference.speaker import EncoderClassifier

    torch.set_num_threads(6)
    model = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                           savedir="/media/rhy/data/voxa-voice/cache/models/ecapa",
                                           run_opts={"device": "cpu"})

    def embed_wav(path: Path) -> list[float]:
        batch = torch.from_numpy(load_voice(path.stem, {path.stem: path}))[None]
        return model.encode_batch(batch).detach().numpy().reshape(-1).tolist()

    embeds = dv.load_embeddings(Path(dv.DEFAULT_EMBEDS))
    skip = set(args.characters)
    wavs = {p.stem: p for p in sorted(VOICES.glob("*.wav")) if p.stem not in skip}
    fixed = embed(wavs)

    merge = Path(dv.DEFAULT_SAMPLES) / "merged_search.npz"
    np.savez(merge, **{name: embeds[name] for name in embeds})
    kokoro = Kokoro(dv.DEFAULT_MODEL, str(merge))
    search_dir = Path(dv.DEFAULT_SAMPLES) / "search"
    search_dir.mkdir(parents=True, exist_ok=True)

    for cid in args.characters:
        ch = dv.CHARACTERS[cid]
        anchor = next((a.split("=", 1)[1] for a in args.anchor if a.startswith(cid + "=")), None)
        scored = []
        for i, blend in enumerate(blend_space(ch.gender, anchor)):
            audio, sr = dv.render_sentences(kokoro, dv.blend_style(embeds, blend))
            wav = search_dir / f"{cid}-{i}.wav"
            dv.write_wav(wav, audio, sr)
            emb = embed_wav(wav)
            worst = min(cosine_distance(emb, other) for other in fixed.values())
            scored.append((worst, blend))
            print(f"  {cid} {i + 1} worst={worst:.4f}", flush=True)
        scored.sort(key=lambda t: -t[0])
        print(f"\n{cid} ({ch.gender}): worst-pair distance per blend vs {len(fixed)} shipped voices")
        for worst, blend in scored[: args.top]:
            print(f"  {worst:.4f}  " + ", ".join(f"{k} {v}" for k, v in blend.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
