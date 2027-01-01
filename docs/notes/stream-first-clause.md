# Streaming the first clause (task vs1, issues #147/#148)

Replies used to be synthesised sentence by sentence: the first word waited for the first full
stop, and a long sentence paused mid-reply (#147). The feeder now releases the first **clause**
as soon as it exists — a comma, semicolon or colon after at least four words, or ten words when
no such punctuation has arrived yet — and keeps batching the rest by sentence. A number ("3.5"),
a URL or an abbreviation ("e.g.") is one word and every cut sits at a space, so none is split.
The window already prepares the next piece while the current one plays, so no gap opens
between pieces.

## Measurement

`tools/stream_first_clause_replay.py` replays the 214 unique spoken replies of the fixture
barge logs (`docs/voxatest/*/barge*.log`, `tests/fixtures/scorecard/barge_sample.log`) through
the feeder, chunked 8 characters at a time the way the brain streams them. The first piece's
release position is exact; seconds use the repo's measured small-brain CPU rate of 68.3 tok/s
(`docs/notes/voxa-3050-budget.md`), about 270 characters per second — a stated model, not a
measurement of this run. The brain's first-token latency and the TTS synthesis are the same
before and after, so the change shows up in these numbers alone.

### First audible word (text that must stream in before the first piece)

| | p50 | p90 | max |
|---|---|---|---|
| before | 111 ms (30 chars, 5 words) | 185 ms (50 chars, 10 words) | 307 ms |
| after | 115 ms (31 chars, 6 words) | 167 ms (45 chars, 9 words) | 230 ms |

### Longest gap between pieces (mid-reply wait, #147)

| | p50 | p90 | max |
|---|---|---|---|
| before | 0 ms | 152 ms | 437 ms |
| after | 0 ms | 137 ms | 289 ms |

The p50 first piece is within noise (+4 ms): most fixture replies are short tool confirmations
released as one whole sentence either way. The wins are where the fix lands — the p90 and max
first word (-10 % / -25 %) and, above all, the longest mid-reply gap (-10 % p90, -34 % max):
a long comma-free sentence no longer waits for its full stop, it breathes at ten words.