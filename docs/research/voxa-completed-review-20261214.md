# Completed-work verification, 2026-12-14

This review integrates `strata/vspeed1-voxa-as-fast-as-possible` (3b22a7f4)
and `strata/vfix11-voxa-ui-models-pauses` (de623315), on top of the earlier
review merged in PR #149. Main's workflow run 49324776961 passed its Python,
GTK and Flatpak jobs. That verifies the build, not live microphone quality.

## Corrected in this review

An interrupted reply's sink probe could look up the next reply's callbacks
and record old PCM or gaps under the new turn. Sink probes now retain the
callbacks for their own reply. First-PCM and silence callbacks carry the
journal generation, and stale generations are rejected under the journal lock.
Regression tests cover both stale callbacks and replacement service hooks.

## What is complete and what still needs evidence

| Work | Verified implementation | Remaining acceptance |
| --- | --- | --- |
| vspeed1 | Joined stage journal, PCM probes, gap reporting and latency report | Clock-scheduled playback estimates; real cold/warm readiness; physical loopback on both machines; measured optimization |
| vfix11 | Interrupted UI state/hint, desktop icon identifiers, CPU model recommendations | Installed desktop/light/dark checks; tiny-RAM/custom-catalog model selection; fresh installation of the suggested default model |
| vfix12 | Parked branch has reference-health implementation and tests | Correct factual count, salvage/review, reference freshness and live delay-lock verification |

The parked vfix12 branch is
`parked/vfix12-voxa-silent-playback-reference-084233`. Its refuter rejected the
claim of 11 HOLD events: the cited interval contains **10 timestamped HOLD
events**. The extra transcript occurrence is not an event. Keep this distinction
when recovering the implementation; do not silently discard the refuter's finding.
Also test a reference which starts audibly and subsequently stops: cumulative
sample/peak statistics alone cannot establish ongoing reference health.

The earlier log review counted 630 replies and 37 yields and found no recorded
chunk-wait or main-loop stall above 400 ms. Those observations do **not** rule
out TTS startup, delivery or sink gaps. A speech-request timestamp precedes audio
delivery. The old timing series and process-up state cannot establish physical
latency or warm inference. See [SPEED.md](../SPEED.md) for explicitly unmeasured
targets, including median 600 ms, p90 900 ms and the 123-case gap run.

`default_brain_first` can insert `spaced:0.8b` from the global catalog even when
the filtered custom catalog or RAM budget excluded it. The existing fallback
also chooses an entry when none fits. Preserve the ordinary default behavior,
but test budget/catalog eligibility at the recommendation call site and present
an explicit no-fit/download-unavailable result when necessary.

Remaining tasks are queued in strata-fleet after the rhYdesk Android/Windows
controller and installed-app release acceptance. Voxa must merge this review
before starting them. Reporting additionally needs a real maintainer recipient
and the separate collector provisioned; never ship a test recipient as production.

## Validation

Focused pre-change review: 83 tests passed across stage accounting, PCM delivery,
UI/model recommendations, reference handling and latency reports. Post-change
full-suite results are recorded in the PR after the run completes. No physical
loopback, Windows/Android installation, or secondary-machine audio claim is made.
