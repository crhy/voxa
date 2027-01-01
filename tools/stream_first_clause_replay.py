#!/usr/bin/env python3
"""Replay the fixture replies through the sentence feeder and time the pieces (task vs1, #147/#148).

The barge logs in ``docs/voxatest/`` and ``tests/fixtures/scorecard/`` hold real turns: a ``request``
opens one and the ``speak-start`` lines inside it carry the reply that was spoken. This tool replays
each unique reply through :class:`voxa.speakstream.SentenceFeeder` the way the brain streams it —
one 8-character chunk at a time — and measures what the feeder releases and when:

* ``first_piece``: how much of the reply must stream in before the first piece is released
  (chars and words). This is the text the first audible word waits for; the brain's first-token
  latency and the TTS synthesis are the same before and after, so the change shows up here alone.
* ``gap``: the largest stretch of reply text between two consecutive pieces. When the next piece's
  text has not arrived, that stretch is the mid-reply wait (#147).

Seconds use the repo's own measured rate for the small brain on a laptop CPU: 68.3 tok/s
(``docs/notes/voxa-3050-budget.md``), about 4 characters per token, so ~270 characters per second.
The rate is a stated model, not a measurement of this run; the char/word numbers are exact.

    /usr/bin/python3 tools/stream_first_clause_replay.py [--logs GLOB ...] [--chars-per-second N]
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.speakstream import SentenceFeeder  # noqa: E402

_REQUEST = re.compile(r" request .*text='(.*)'$")
_SPEAK_START = re.compile(r" speak-start path='(\w[\w-]*)'.*text=(?:'(.*)'|\"(.*)\")$")
# The measured CPU rate of the small brain (docs/notes/voxa-3050-budget.md), ~4 chars per token.
DEFAULT_CHARS_PER_SECOND = 270.0
CHUNK = 8  # one Ollama chunk carries about two tokens


def fixture_replies(logs: list[str]) -> list[str]:
    """The unique spoken replies of the fixture logs, in first-seen order."""
    texts: list[str] = []
    for pattern in logs:
        for path in sorted(glob.glob(pattern)):
            turned, pieces = False, []
            for line in Path(path).read_text(errors="replace").splitlines():
                if _REQUEST.search(line):
                    if turned and pieces:
                        texts.append(" ".join(pieces).strip())
                    turned, pieces = True, []
                    continue
                match = _SPEAK_START.search(line)
                if match and turned:
                    pieces.append(match.group(2) or match.group(3) or "")
            if turned and pieces:
                texts.append(" ".join(pieces).strip())
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        if text and text not in seen and len(text) > 15:
            seen.add(text)
            unique.append(text)
    return unique


def replay(reply: str) -> dict:
    """One reply through the feeder, chunked as the brain streams it."""
    feeder = SentenceFeeder()
    pieces: list[str] = []
    for start in range(0, len(reply), CHUNK):
        pieces.extend(feeder.feed(reply[start:start + CHUNK]))
    pieces.extend(feeder.finish())
    first = pieces[0] if pieces else ""
    # A piece after the first is released when its own text has streamed in: that text is the
    # wait between the previous piece and this one (the mid-reply gap, #147).
    later = [len(piece) for piece in pieces[1:]]
    return {
        "first_chars": len(first),
        "first_words": len(first.split()),
        "pieces": len(pieces),
        "max_gap_chars": max(later) if later else 0,
        "reply_chars": len(reply),
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", nargs="*", default=[
        "docs/voxatest/*/barge*.log", "tests/fixtures/scorecard/barge_sample.log",
    ])
    parser.add_argument("--chars-per-second", type=float, default=DEFAULT_CHARS_PER_SECOND)
    args = parser.parse_args()

    replies = fixture_replies(args.logs)
    rows = [replay(reply) for reply in replies]
    first_ms = [row["first_chars"] / args.chars_per_second * 1000.0 for row in rows]
    gap_ms = [row["max_gap_chars"] / args.chars_per_second * 1000.0 for row in rows]
    print(f"{len(replies)} fixture replies replayed at {args.chars_per_second:.0f} chars/s, {CHUNK}-char chunks")
    print(f"first piece: p50 {percentile(first_ms, 0.5):.0f} ms, p90 {percentile(first_ms, 0.9):.0f} ms, "
          f"max {max(first_ms):.0f} ms")
    print(f"  first piece chars: p50 {percentile([r['first_chars'] for r in rows], 0.5):.0f}, "
          f"p90 {percentile([r['first_chars'] for r in rows], 0.9):.0f}")
    print(f"  first piece words: p50 {percentile([float(r['first_words']) for r in rows], 0.5):.0f}, "
          f"p90 {percentile([float(r['first_words']) for r in rows], 0.9):.0f}")
    print(f"longest gap between pieces: p50 {percentile(gap_ms, 0.5):.0f} ms, p90 {percentile(gap_ms, 0.9):.0f} ms, "
          f"max {max(gap_ms):.0f} ms")
    for row in rows[:8]:
        print(f"  [{row['reply_chars']:3d} chars] first={row['first_chars']} chars/{row['first_words']} words, "
              f"{row['pieces']} pieces, max gap {row['max_gap_chars']} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())