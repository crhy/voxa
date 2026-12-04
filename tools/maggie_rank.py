#!/usr/bin/env python3
"""vx16b step 3: rank screened candidates and assemble maggie-v2-<rank>-<method>.wav.

Feeds every tools/voice_screen.py report JSON (--json output) found under --screens;
a candidate's settings live in the provenance JSON beside its WAV. Passing
candidates are ordered by tools.voice_screen.rank_candidates (WER, then F0
variability as the naturalness proxy on CPU), and up to --limit of them are copied
to --out as maggie-v2-<rank>-<method>.wav (same 3 sentences each), best first.
Prints the ranked table used by docs/notes/vx16b-maggie-screen.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

try:
    from tools import voice_screen as vs
except ImportError:  # script import (sys.path[0] == tools/)
    import voice_screen as vs


def load_candidate(screen_json: Path) -> dict | None:
    report = json.loads(screen_json.read_text())
    wav = Path(report["wav"])
    if not wav.is_file():  # screen JSON may sit in a different dir than the WAV
        alt = screen_json.parent.parent / wav.name
        wav = alt if alt.is_file() else wav
    if not wav.is_file():
        return None
    meta_path = wav.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    method = meta.get("method", "unknown")
    if method == "kokoro-blend":
        method = f"kokoro-{meta.get('blend_name', '?')}"
    return {"report": report, "wav": wav, "meta": meta, "method": method}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--screens", type=Path, required=True, help="dir of voice_screen --json reports")
    parser.add_argument("--out", type=Path, default=Path("/media/rhy/data/voxa-voice/samples"))
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args(argv)

    candidates = []
    for sj in sorted(args.screens.glob("*.json")):
        cand = load_candidate(sj)
        if cand is None:
            print(f"skip {sj}: WAV not found", file=sys.stderr)
            continue
        candidates.append(cand)

    ranked = vs.rank_candidates([{**c["report"], "i": i} for i, c in enumerate(candidates)])
    by_i = {i: c for i, c in enumerate(candidates)}
    out = []
    args.out.mkdir(parents=True, exist_ok=True)
    for rank, report in enumerate(ranked[: args.limit], start=1):
        cand = by_i[report["i"]]
        dest = args.out / f"maggie-v2-{rank}-{cand['method']}.wav"
        if dest.resolve() != cand["wav"].resolve():
            shutil.copyfile(cand["wav"], dest)
        out.append((rank, cand, report))

    print(f"{'rank':4} {'method':34} {'F0':>7} {'WER':>6} {'LUFS':>6} {'F0std':>6} {'TTFA':>6} {'RTF':>5}")
    for rank, cand, report in out:
        print(
            f"{rank:>3}  {cand['method'][:34]:34} {report['f0_median_hz']:7.1f} "
            f"{report['wer'] * 100:5.1f}% {report['lufs']:6.1f} {(report['f0_std_hz'] or 0):6.1f} "
            f"{cand['meta'].get('first_audio_s', float('nan')):>6} {cand['meta'].get('rtf', float('nan')):>5}"
        )
    failed = [c["report"] for c in candidates if not c["report"]["pass"]]
    print(f"candidates={len(candidates)} passing={len(ranked)} rejected={len(failed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
