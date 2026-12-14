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
