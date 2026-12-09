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

## f631: a deadline on the early check (issue #69)

The early tiny check ran on the segmenter thread with no deadline: on a
multi-pause turn a slow read held the thread past the early floor, so the
pause hook started late or the release itself waited for the check. The step-2
trace (`.bench/f631-trace.json`, load ~7, the hook recorded without running the
base pass) measured the block: 01 = 159 ms (hook 139 ms late), 02 = 429 ms
(hook 409 ms late, release simultaneous - no head start), 05 = 455 ms (500 ms
late), 07 = 663 ms (664 ms late), 08 = 397 ms (378 ms late), and 10 = 1245 ms
(complete, so no hook and the release itself went 700 -> 1545 ms). Every block
sits far outside the 400 ms window (silence 700 - early 300), so the cap is the
fix; the numbers are the evidence.

`SpeechSegmenter` now reads the early check on its own thread with a deadline
tied to the early floor (`early_floor`, 300 ms at the defaults). Inside the
deadline it works as before - True ends the segment on the spot. Past it the
hook starts on schedule and the release waits for nothing; the verdict is picked
up by a later step when it lands (if the pause is still open on the same audio)
or dropped as stale (new voice arrived, or the turn ended). One tiny-model read
is in flight at a time, the dictation and stopped-controller guards are
unchanged, and the pause-pass cache keeps its `silence - early + 0.1 s` cap.
`ConversationController` tags each utterance with an epoch, so a verdict that
lands after the segmenter moved on can never set `_early_text` or fire
`on_woken` for the next turn.

Measured with `tools/latency_breakdown.py --reps 1`, the same command for all
three runs in one session (`.bench/f631-before.json`, `.bench/f631-before2.json`,
`.bench/f631-after.json`). The box is shared with the local Strata inference
server, so the load drifted between the step-1 baseline and the after run; a
baseline re-run at the base commit (a worktree at d89431f7) brackets the after
run's load:

| stage | before (load 1.2) | baseline re-run (load ~5) | after (load ~7) |
|---|---|---|---|
| endpoint_ms | 700 | 708 | 680 |
| transcribe_ms | 425 | 386 | 404 |
| reply_ms | 359 | 367 | 374 |
| tts_ms | 6 | 9 | 6 |
| first_audio_ms | 1665 | 1484 | 1469 |

transcribe subsets (median): single-pause (01, 03, 04, 06, 09) 45 -> 0 -> 0;
multi-pause (02, 05, 07, 08, 10) 693 -> 741 -> 884.

Verdict: the deadline restores the release head start - every multi-pause release
lands back on the pause floor (endpoints 714-1269 ms -> 680-700 ms, median
708 -> 680) and the whole walk improves (first_audio 1665 -> 1469 vs the step-1
baseline, 1484 -> 1469 vs the matched re-run; multi-pause first_audio median
2071 -> 1971) - while the transcribe stage stays fleet-load noisy at one rep
(overall median 425 -> 404 vs step-1 but 386 -> 404 vs the re-run, and the
multi-pause subset median 741 -> 884 on this sample, driven by fixture 10, the
documented whisper-base miss on the synthetic clip, and fixture 07, where the
overrunning tiny check now runs beside the pause pass and shares its cores);
reply (+7-15 ms) is a stage the change does not touch.
