#!/usr/bin/env python3
"""vx16: measure the voice server a user actually hits (task step 6).

Six sentences through the running Maggie voice server (HTTP -> Chatterbox clone
of the designed clip -> WAV). Reports time to first audio and real-time factor
and prints a JSON line usable by the docs. Stdlib only, CPU box or not.

  HF_HOME=/media/rhy/data/voxa-voice/cache/hf voice-server/run-voice-server.sh &
  python3 tools/maggie_benchmark.py --url http://127.0.0.1:8767
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import wave
from io import BytesIO

SENTENCES = (
    "Good morning — I'm Maggie, and I'll be your voice from now on.",
    "Tell me what you'd like to do next, and I'll take care of it right away.",
    "That's a lovely idea; let's find somewhere quiet and have a look together, shall we?",
    "I keep everything on this machine, so nothing of yours leaves it.",
    "If you'd rather not see me tonight, just say so and I'll rest.",
    "Ready when you are — one tap on the orb and we're away.",
)


def synthesize(url: str, text: str, voice: str) -> bytes:
    body = json.dumps({"text": text, "voice": voice}).encode()
    req = urllib.request.Request(
        f"{url}/synthesize", data=body,
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return resp.read()


def wav_seconds(data: bytes) -> float:
    with wave.open(BytesIO(data)) as handle:
        return handle.getnframes() / handle.getframerate()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8767")
    parser.add_argument("--voice", default="maggie")
    parser.add_argument("--json", default="", help="also write the record here")
    args = parser.parse_args(argv)

    started = time.monotonic()
    first_audio_s = None
    audio_s = 0.0
    per_sentence = []
    for sentence in SENTENCES:
        t0 = time.monotonic()
        data = synthesize(args.url, sentence, args.voice)
        took = round(time.monotonic() - t0, 2)
        if first_audio_s is None:
            first_audio_s = took
        seconds = wav_seconds(data)
        audio_s += seconds
        per_sentence.append({"sentence": sentence, "synth_s": took, "audio_s": round(seconds, 2)})

    total = round(time.monotonic() - started, 2)
    record = {
        "sentences": len(SENTENCES),
        "first_audio_s": first_audio_s,
        "total_s": total,
        "audio_s": round(audio_s, 2),
        "rtf": round(total / audio_s, 2),
        "per_sentence": per_sentence,
    }
    print(json.dumps(record))
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
