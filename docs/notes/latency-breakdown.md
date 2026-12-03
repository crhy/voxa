# End-of-speech to first spoken word, per stage (vs01, crhy/voxa#69)

Measured with `tools/latency_breakdown.py`: ten fixed synthetic utterances
(espeak-ng clips in `tests/fixtures/latency/`, 16 kHz mono) replayed chunk by
chunk at live pace through the production stages - no microphone, no speakers,
no network for the audio legs:

- `endpoint_ms`: last voiced sample -> the segmenter releases the turn
  (production pause rules, `SpeechSegmenter` + settings defaults: silence 700 ms,
  early 300 ms, threshold 450, no Smart Turn - off by default in `Settings()`)
- `transcribe_ms`: the released segment -> the text `_run` uses (the production
  flow: the early tiny check, `early_final_pass False` reuse, the configured
  prompt model `base` loaded through the production device probe - cpu/int8 here)
- `reply_ms`: `intents.route` -> read-only local tool handler, or the small
  brain (`spaced:0.8b` on Ollama, `think:false`, temp 0.2) streamed through
  `SentenceFeeder` until the first speakable clause
- `tts_ms`: that clause -> first audio bytes from the espeak-ng offline
  fallback engine (`--stdout`)
- `first_audio_ms`: end of speech -> first byte of TTS audio (the whole walk)

3 reps x 10 fixtures per run (5 routed read-only commands, 5 free-form small-brain
questions), machine load 7-9 (the local Strata inference server shares the box;
loads measured back-to-back minutes apart, medians stable across the earlier
float32 passes too).

baseline_ms: 698 after_ms: 420

The biggest stage at baseline is `transcribe_ms`; the gate line compares its
median (ms). Baseline run `.bench/baseline3.json` (2026-12-03 00:57,
`--pause-transcribe off`), after run `.bench/after4.json` (01:04, hook on, the
committed fix):

| stage | baseline median | after median |
|---|---|---|
| endpoint_ms | 743 | 708 |
| transcribe_ms | 698 | 420 |
| reply_ms | 236 | 238 |
| tts_ms | 6 | 6 |
| first_audio_ms | 1805 | 1364 |

transcribe 698 -> 420 = -39.8% (gate: >= 15%). first_audio also -24%.

## The change (issue #69: transcribe while the pause waits)

`SpeechSegmenter` gained a `pause_transcribe` hook: once per pause, when the
silence reaches the early floor (300 ms), it hands the pending audio to a
prompt-model pass on its own thread. `ConversationController` wires it
(`_pause_transcribe` / `_take_pause_transcription`): when the turn ends at the
silence floor, the pass the pause started is the whole utterance plus at most
the trailing silence those pauses put on the segment - the cached text is
reused for that turn (prefix match, trailing slice capped at
`silence - early + 0.1 s`), and the worker waits for the pass instead of
running it again. A turn that kept more audio than that cap is a different
utterance and re-reads it. Dictation mode (`keep_prompt`) and a stopped
controller never start a pass; at most one partial pass is in flight per turn,
so a sentence with several 300 ms pauses never queues pass after pass on the
model's lock.

## What the numbers show

The head start is the silence floor minus the early floor (700-300 = 400 ms)
minus whatever the tiny early check blocks the segmenter thread before the hook
starts. Short, single-pause turns (fixtures 01, 03, 04, 06, 09) get the whole
stage: transcribe 240-440 -> 0-206 (the reuse means no post-endpoint pass at
all). Multi-pause free-form turns (02, 05, 07, 08, 10) see the check eat the
head start under this load, and their transcribe stays flat: 822 -> 907 etc.
Measured attempts to widen the overlap - starting the pass before the early
check, and whisper on forced cpu/float32 - both made first_audio worse (the
pass stole cores from the check, delaying the release 700 -> 3500 ms), so the
committed order is the serial one: check, then hook, then release.

Fixture 10 ("how far is the moon from earth") is a whisper base miss on both
runs (it mis-hears the synthetic clip: "H-h-h-h-h-h-h"), so its rows are noise
apart from the stage medians.

Machine state is part of these numbers: on a quiet box the check finishes
inside the pause and more turns land in the reused half.
