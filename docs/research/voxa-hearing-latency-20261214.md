# Voxa hearing, response speed and Strata queue assessment — 2026-12-14

Reviewed against `ae7fd18fb0e32d62b561f2f337880ae95c3a3b06` on `origin/main`.
The review covers the queued work and the microphone → endpoint → transcription →
route/model → speech → echo-reference path. It is not a claim that every feature or
hardware combination has been audited, or that speech recognition can be perfect.

## Findings and fixes in this change

1. **The reference-silence diagnosis was not supported by the logged number.**
   `_note_reply_end` wrote linear mean-square power into `reference_db`, rounded to
   three decimals. Quiet but nonzero samples can therefore print `0.000`. It now
   converts power to dBFS, with the existing -140 dB floor for zero. In the committed
   `docs/voxatest/session-20261213-1737/barge-rhy-session.log`, 17:37:02 has an
   attached tap, 34,944 samples, peak 0.381 and `silent=False`; later peaks include
   0.406 and 0.434. The same session has unhealthy delay locking and held user
   interruptions. Correct logging does not itself fix those interruptions.
2. **The render tap asked for a nonexistent buffer API.** `Gst.Buffer` has PTS,
   not `get_running_time()`. The exception silently selected an approximate latency
   fallback. The fix converts PTS through the sample's TIME segment, adds pipeline
   base time and configured latency, and maps the pipeline clock into the timeline's
   monotonic clock. Invalid/unavailable timestamps still use the bounded fallback.
   Tests use real Gst samples, buffers and segments with an injected pipeline clock,
   plus a real automatic-latency pipeline. `get_configured_latency()` supplies the
   actual latency; `get_latency()` is only the requested setting and normally returns
   the automatic sentinel. Older GStreamer bindings retain the bounded fallback when
   an explicit latency is unavailable.
3. **Playback gaps were lost in the reference.** Explicit scheduled timestamps after
   the first chunk could be ignored. The ring also stores consecutive sample indices
   even when playback has a gap, so one contiguous read could return the next sentence
   during silence. Explicit timestamps now survive, and reference windows assemble
   overlapping scheduled chunks with zeros in gaps. This is relevant to echo
   attribution; it is not evidence that the live room-delay estimator now locks.
4. **Local streamed PCM lacked sample timestamps.** Appsrc now uses TIME segments
   with sample-count-derived PTS, duration and offsets. Network reads are reassembled
   into complete interleaved S16LE frames, because packet boundaries need not be audio
   frame boundaries. Stream headers have size/rate/channel bounds; truncated frames
   are reported instead of being played as corrupt samples.
5. **Cancellation could wait for another server chunk.** Consumer waits and producer
   queue writes now check cancellation and reply-generation replacement. The queue
   is bounded, and a consumer failure releases a producer waiting on it. An HTTP
   read already in progress can still wait for its existing socket timeout; cancellation releases the playback consumer, not the network syscall.
6. **Gap instrumentation accepted an unset duration as an enormous duration.**
   `CLOCK_TIME_NONE` is now rejected. Late probes from a replaced reply cannot update
   the current reply's metrics. The probe observes raw PCM before container encoding,
   so a WAV header rewrite at EOS is not mistaken for a speech pause. These are
   software delivery timestamps, not a physical speaker measurement.

GStreamer timing basis: [clocks and synchronization](https://gstreamer.freedesktop.org/documentation/application-development/advanced/clocks.html)
and [segment conversion](https://gstreamer.freedesktop.org/documentation/gstreamer/gstsegment.html),
and [configured versus requested pipeline latency](https://gstreamer.freedesktop.org/documentation/gstreamer/gstpipeline.html#gst_pipeline_get_configured_latency).

## What the broader voice-path review found

- Local Maggie/Kokoro PCM streaming, Edge streaming, early sentence/clause feeding,
  and local voice-server warmup already exist. A `whole-reply` trace label does not
  establish that the whole WAV was synthesized before playback. A neural-face
  `before_play` path can require a prepared file and has a separate latency tradeoff.
- Endpointing already has a 500 ms complete-command silence floor, early transcript
  work at about 300 ms, longer waits for dangling speech and dictation, and reuse of
  early transcription. Shortening every pause would risk cutting off users.
- Transcription already loads asynchronously, probes inference, selects a GPU with
  room, honors an explicit card choice and binds the CUDA device per worker thread.
  Hardware/model warm-start and cold-start latency still need end-to-end measurement.
- The existing `speak-start turn_ms` ends at a speech request before synthesis. It
  excludes endpoint silence and TTS startup. The queued median 497 ms / p90 916 ms
  therefore cannot be advertised as end-of-speech to first-audio latency.
- VoxaTest's existing latency summary reports median/p95, not the requested complete
  per-stage p90 timeline. Missing-reference health warnings, complete stage events,
  physical audibility and live interruption accuracy remain work to do.
- The unused `RenderTimeline.set_sample_rate` method starts an epoch without updating
  `sample_rate`. There are no call sites in this tree. Before wiring dynamic rates,
  fix that API and test ring capacity/timing together; this patch keeps the existing
  fixed reference rate. The proposed fix and regression requirements are tracked in
  [issue #150](https://github.com/crhy/voxa/issues/150).

## Every queued Voxa task

Positions were observed with the fleet cursor at 1148; positions are operational,
not a completion record. Queue entries remain scheduled, with task briefs narrowed
or corrected to reflect this submission.

| Task / observed position | Assessment and remaining work |
| --- | --- |
| `vfix12` / 1154 | Timing, gap preservation and power reporting implemented here. Retain live Flatpak/PipeWire delay-lock measurement, a once-per-episode missing-reference warning after 3 seconds with UI/report count, and real speech-over-playback replay proving the held command can qualify. Do not infer silence from historical `reference_db=0.000`. |
| `vspeed1` / 1155 | PCM timing, responsive cancellation and delivery-gap correctness implemented here. Retain complete stage events and median/p90 metrics, warm/cold runs, measured cache/speculation decisions, endpoint safety and live speed targets. Reuse existing streaming. |
| `vfix11` / 1156 | Interrupted UI, packaged icon, hardware-aware model suggestions and CPU explanations remain. Its pause investigation should consume the corrected measurements from this patch and vspeed1. |
| `vrep0` / 1160 | VoxaTest release/install integration remains. Verify published assets, signed remote and a clean-machine installation before claiming completion. |
| `vrep1` / 1161 | Previewed/redacted/encrypted reports remain. Production recipient key, delivery endpoints and separate collector deployment must be established; a test key must never become the production recipient. |
| `vrep2` / 1162 | Setup wizard remains, depending on release/install/reporting foundations and real microphone/speaker checks. |
| `f672` / 1164 | Named-field voice routing remains; tools already exist. The task's pinned old branch must be replaced by current main and adapted routing tests, preserving current dispatch behavior. |
| `f673` / 1165 | Current main already contains f645 `mail_triage`, with a read-only digest and attention summary. The parked f642 implementation must not overwrite it. First compare category classification against the remaining specification; implement only missing categories, preserving the current tool API, safety and tests. |

## Validation and acceptance limits

Focused coverage exercises segment/base/latency conversion, invalid-clock fallback,
reference gaps and echo travel, dBFS reporting, PCM timestamps, network frame splitting,
malformed streams, cancellation before and during playback, stale probes and real
GStreamer file-sink streaming. The existing streaming integration test remains intact.
All 68 focused tests pass. The final full suite has 6,813 passing tests and the
same one inherited-CUDA-environment failure as the baseline's 6,783 passing tests:
no new failed test IDs. Both runs have five skips and the fleet gate's one DTLN
timing-benchmark deselection. Exact revisions, comparison method and remaining
checks are recorded in [the validation record](../SPEED.md#regression-validation--2026-12-14)
and [PR #149](https://github.com/crhy/voxa/pull/149). Live queue edits are also
submitted in [strata-fleet PR #5](https://github.com/crhy/strata-fleet/pull/5).

Required live acceptance after integration: the installed Flatpak on both machines,
normal and loud speaker volume, speech during playback, short follow-ups, silence,
background speech, cold and warm model starts, weather/news and long replies. Record
reference RMS, delay confidence, false self-interruptions, accepted user interruptions,
and VAD-end → first physically audible output median/p90. Retain failures and recordings
with consent. No physical microphone/speaker measurements were made in this review.
