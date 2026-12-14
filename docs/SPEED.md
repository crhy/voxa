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
