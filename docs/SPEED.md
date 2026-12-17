# Voxa speed measurements

## 2026-12-14 review

The existing rc11 `speak-start turn_ms` is endpoint/request → speech request,
**not** end-of-speech → first audible output. The queue quotes median 497 ms,
p90 916 ms and max 1767 ms from that series; those numbers exclude endpointing
and TTS startup and must not be used as the target baseline.

| Measurement | Before | After this patch |
| --- | --- | --- |
| Local PCM timestamps | Byte-format appsrc; unset PTS/duration | TIME format, sample-exact PTS/duration/offsets |
| Cancellation waiting for server chunks | Blocking queue get | Cancellation-aware bounded waits (50 ms polling; scheduling-dependent) |
| Unset-duration gap accounting | Could suppress gaps | Sentinel rejected; raw PCM observed before encoding |
| Echo-reference gaps | Could read future sentence samples | Scheduled gaps contain zeros |
| Physical end-of-speech → first audio | Not established | Not measured here |
| Cold/warm median and p90 on both machines | Not established | Still required |

Targets remain: median ≤600 ms including endpointing, p90 ≤900 ms, weather/news
first audio ≤900 ms, and no mid-reply gaps >300 ms in the offline case run.
These are acceptance targets, **not achieved results**. The software PCM probe
runs before sink synchronization and cannot establish physical audibility.

Next instrumentation must join VAD end, endpoint, STT completion, route/tool/model
completion, first delivered PCM, estimated sink playback and reply end by turn ID.
Report median and p90 per stage plus gaps, sample count, device/model choice and
cold/warm state. Compare physical loopback timing separately. Existing median/p95
reports alone are insufficient. Preserve longer endpoint waits for incomplete
utterances and dictation; optimize only after measuring stage costs.

See the [full assessment](research/voxa-hearing-latency-20261214.md) for every queued
task, existing optimizations, residual risks and live acceptance requirements.

## Stage accounting — 2026-12-14 (task vspeed1)

The instrumentation the review above asked for is implemented: the window joins
every spoken turn's stages under one turn ID and files them as `route="stage"`
records in actions.jsonl - VAD end -> endpoint -> STT done -> route/tool/model
done -> first PCM delivered -> estimated sink playback -> reply end, plus every
within-reply silence (sink-probe stalls above 120 ms and streamed-piece
transitions).

- `voxa/agent/stagejournal.py` joins the marks: first-wins per stage, and
  generation-guarded, so a barge-in drops the interrupted turn instead of
  filing its late end under the newer one.
- The sink probe runs on every voice path (local stream, Edge TTS stream, file
  sink), not just the local one. The first buffer fires the service's
  `on_first_pcm` hook with the pipeline's queried minimum latency as the
  estimated playback instant; a pipeline that will not answer the latency query
  leaves `sink_playback` unmarked. This is an estimate, not a measured audible
  instant: it still needs buffer PTS, segment running time and the configured
  sink clock/latency to account for scheduled playback.
- Reply end writes one record with the joined milliseconds, the raw silences and
  the meta: hardware (GPU/CPU), the whisper model, and the voice-server process
  state (up/down). Process presence does not establish that the model is warm;
  actual model readiness and first-inference state still need instrumentation.
- `voxatest latency` prints the stage table on top of the old report:
  median/p90/max and sample count per interval, mid-reply silence counts against
  the 250 ms report line and the 300 ms target, and the turn states.

**No latency numbers are claimed by this change.** It could not measure live
audio: the machine ran under load (load average 6.75 at writing time), physical
loopback acceptance needs an idle machine, and benchmarking the big brain is out
of scope. The targets therefore stay unmet and explicitly unmeasured on both
machines:

| Target | Status |
| --- | --- |
| end-of-speech -> first audible, median <=600 ms incl. endpointing | not measured |
| same, p90 <=900 ms | not measured |
| weather/news first audio <=900 ms | not measured |
| zero mid-reply gaps >300 ms (123-case offline run) | not measured |
| chunk transition <150 ms | not measured |

No optimization was applied: every candidate (first-clause delivery, neural-face
prepared files, buffer readiness, bounded weather/news caching) needs a measured
stage cost first, and the records above are what will decide them. Cancelling a
speech consumer is still never reported as cancelling an already-blocked HTTP
syscall.

## Scheduled-playback estimate, labels and model state — 2026-12-16 (task vspeed2r)

The vspeed1 report's `vad_sink_ms` ran on a coarse estimate: the first buffer's
delivery instant plus the pipeline's queried minimum latency. That ignores the
buffer's own scheduling and can be off by the whole queued amount. It is now the
same arithmetic the render tap has always used, shared as
`voxa.timeline.scheduled_audible_time`: the buffer's PTS through its segment's
running time, plus the pipeline's base time and configured latency, referenced to
the element's clock and anchored to the monotonic clock. The sink probe reads the
segment from the probe pad's sticky event; any piece unavailable (no segment, no
PTS, no clock, `CLOCK_TIME_NONE` latency) leaves `sink_playback` unmarked rather
than estimated from a guess.

The record now carries an explicit basis label (`meta.sink_basis`): every mark
this code produces is `"estimated"` - scheduled playback time from the pipeline's
own clocks. A `"measured"` label is reserved for a physical loopback capture, and
`voxatest latency` prints the counts so a report can never pass an estimate off
as audibility.

Model state is measured where the model runs, not merely the process up/down: the
voice server times each engine's cold load and the streamed first chunk, reports
both (`model_ready`, `model_load_ms`, `first_inference_ms`) on `GET /health`, and
the supervisor caches the last answer into the turn's stage record.

**Still no latency numbers are claimed.** The physical loopback acceptance could
not run: the secondary machine (rhy-IdeaPad, 192.168.88.253 / 100.64.0.2) was
offline and did not answer a wake-on-LAN attempt, and the big boy ran under load
(load average > 6 against the idle-machine rule). Every target above therefore
stays unmeasured on both machines.

## Regression validation — 2026-12-14

The full suite was compared against `ae7fd18fb0e32d62b561f2f337880ae95c3a3b06`
using the fleet gate's host Python, GTK/D-Bus environment and pytest options.
The final code tested was `57868bf02a25ce93864f8736d43f7f0aa09e399a`.
The completed baseline run was reused when rerunning the final branch revision.

| Run | Passed | Failed | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 6,783 | 1 | 5 | 1 |
| Final branch | 6,813 | 1 | 5 | 1 |

There are **no new failed test IDs**. Both runs fail only
`tests/test_gpu_devices.py::test_ollama_on_the_cpu_gets_no_gpu_flags_at_all`:
the host inherits `CUDA_VISIBLE_DEVICES`, which this test expects to be absent.
The baseline test passes in isolation with that variable unset. The finding and
proposed environment-isolation/launcher tests are recorded in
[issue #9](https://github.com/crhy/voxa/issues/9#issuecomment-7695072708).

Both runs deselect `test_per_block_latency_stays_under_the_frame_shift`, as the
existing fleet gate requires for its load-sensitive DTLN benchmark. Run that
benchmark separately on idle hardware. This comparison does not establish audio
performance targets.

All 68 focused audio tests pass. Ruff, conflict/scratch/whitespace checks and the
local website build pass. GitHub's GTK job passed for the tested code; the main
test job was still running when this record was written. The Cloudflare Workers
check reports failure without diagnostic output in GitHub and remains unresolved;
website source and deployment settings were not changed.
