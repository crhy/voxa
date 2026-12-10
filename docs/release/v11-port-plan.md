# Port plan: the never-shipped v11 hearing chain (55 commits) onto 0.1.12

Task vx15-voxa-v11-port-plan, issue #72. Base: local branch `release/0.1.12`
(origin/main + 40 strata branches + spaced-palette + Whisper per-thread CUDA fix b02657a6; not on GitHub).
Chain: `origin/strata/v11d-voxa-render-anchor-and-finish` (49 commits in range) <
`origin/strata/v11e-voxa-wake-word-and-talkover-both-mics` <
`origin/strata/v11e1-voxa-wake-word-and-levels-code` (55 commits in range, 54 non-merge + 1 merge,
tip 22d4b428). None shipped: rhY's 0.1.11 and 0.1.12 both lack them.

## Method

- Patch level: `git cherry release/0.1.12 origin/strata/v11e1-...` marks **all 55 commits `+`** —
  no commit has a patch-equivalent in 0.1.12.
- Behaviour level: characteristic identifiers grepped against the 0.1.12 tree
  (`render_pilot`, `wide_anchor`, `lock_confident`, `start_only`, `miclevel`, `promptlevel`,
  `listening.json`, `talk_over`, `CLOCK_TIME_NONE`, `madvise`, `chirp`, `parked_delay`,
  `arrival_gap`, `mic_input_level`, `closed.loop` — all 0 hits). Where 0.1.12 has *related but
  different* machinery (GstSinkClock, barge.log, drop-oldest queue, agent/hearing.py hallucination
  drop), the line below says so; those are merge points, not duplicates.
- The v11 branch is based on ~0.1.9-era main; 0.1.12 diverged via 40 merged branches
  (window.py differs by ~4k diff lines, speech.py by ~1.3k). **Strategy: cherry-pick commit by
  commit in the order below onto 0.1.12, resolving conflicts against 0.1.12's newer files; never
  merge the v11 branches wholesale.** The merge commit a2a656b5 carries no content of its own —
  re-commit its two v10 parents instead of merging the parked branch.

## Commit inventory (chronological)

- 1ddf43b1 feat(listening) scripted start/stop-listening app actions + listening.json (#130, v10 step 2): new scripted listening module and app actions drive the Active button path. 0.1.12: none — voxa/listening.py absent. Files: voxa/application.py, voxa/listening.py, voxa/window.py.
- 52025495 feat(voxatest) live-run listening preflight, per-case recheck, doctor check (#130, v10 step 3): VoxaTest gains listening preflight/recheck/doctor. 0.1.12: none — voxatest/listening.py absent. Files: voxatest/__main__.py, voxatest/doctor.py, voxatest/listening.py, voxatest/window.py.
- d12c78a0 test(listening) actions drive the button path, refusal before play, recheck (#130, v10 step 4): four offline test files for the scripted path. 0.1.12: none — all four test files absent. Files: tests/test_voxa_application_actions.py, tests/test_voxa_listening_state.py, tests/test_voxatest_listening.py, tests/test_window_scripted_listening.py.
- 763f9264 docs(notes) live-run commands for scripted listening (#130, v10 step 4): how-to note for scripted live runs. 0.1.12: none — docs/notes/voxa-scripted-listening.md absent. Files: docs/notes/README.md, docs/notes/voxa-scripted-listening.md.
- 299e2e56 fix(hearing) degraded reference never abstains forever — turn-wide text veto interrupts (v11 step 3, #72): a degraded echo reference promotes a turn-wide text veto instead of abstaining. 0.1.12: none — bargectl.py has the degraded flag and _text_echo_veto from another branch, but no promote path. Files: tests/test_bargein_degraded_turn_promote.py, voxa/bargectl.py.
- 719cedde fix(hearing) held capture span never crosses a turn, capped at 15s (v11 step 4, #72): capture spans are turn-bounded. 0.1.12: none — capture.py has a ~5 s rolling window, no turn bound or 15 s cap. Files: tests/test_held_span_turn_boundaries.py, voxa/capture.py, voxa/conversation.py, voxa/window.py.
- 1899bfcd feat(hearing) barge.log logs each turn's stages with ms (v11 step 5, #72): per-turn stage marks (endpoint, stt-done, request heard, speak-start) in barge.log. 0.1.12: partial — window.py already writes barge.log lines (another branch), but has no stage marks. Files: voxa/window.py.
- 868dab66 feat(voxatest) --talk-over barges into long replies, settles in 1.0s (v11 step 6, #72): VoxaTest case that interrupts a long reply. 0.1.12: none — voxatest has barge_at/soak barge-log infra but no --talk-over. Files: tests/test_voxatest_talk_over.py, voxatest/__main__.py, voxatest/config.py, voxatest/runner.py.
- 6085250a feat(hearing) render tap reports its own loudness per reply (v11 step 2, #72): the render tap measures per-reply loudness. 0.1.12: none — timeline.py has GstSinkClock but no tap loudness reporting. Files: tests/test_render_tap_silent.py, voxa/timeline.py, voxa/window.py.
- a2a656b5 Merge parked/v10-voxa-scripted-active-for-live-tests into strata/v11-voxa-live-bargein-hearing-latency: merge only; content is the four v10 commits above. 0.1.12: n/a — re-commit the v10 parents, do not merge the parked branch. Files: (merge).
- 850046da feat(live) honest live reference check for the flatpak tap (v11 step 2, #72): standalone live reference-check tool. 0.1.12: none — tools/live_reference_check.py absent. Files: tools/live_reference_check.py, voxa/window.py.
- 496ef93a docs(release) rc6 local notes with honest live numbers (v11 #72): historical 0.1.9-rc6 note. 0.1.12: docs-only, superseded by the 0.1.12 release notes — port only for history. Files: docs/release/0.1.9-rc6-local.md.
- e7f6ce15 test align config default with settle 1.0, listening-path test hermetic: test hermeticity fix. 0.1.12: none — test_voxatest_listening.py absent; test_voxatest.py differs. Files: tests/test_voxatest.py, tests/test_voxatest_listening.py.
- e62efff0 voxa a reply reports its render tap even when its session moved on (v11b, #72): tap reporting survives session change. 0.1.12: none — test_render_tap_real_sink.py absent. Files: tests/test_render_tap_real_sink.py, voxa/window.py.
- 546154f8 voxa a live turn's reference never reads silent when the render map runs off (v11b, #72): turn-window render map keeps the reference alive. 0.1.12: none — timeline.py has no turn-window render map; test file absent. Files: tests/test_render_reference_turn_window_map.py, voxa/timeline.py.
- 9fa4c15f voxa a canceller that owns its delay is aligned, not unqualified (v11b step 8, #72): canceller qualification rule. 0.1.12: none — test_render_tap_real_sink.py absent. Files: tests/test_render_tap_real_sink.py, voxa/window.py.
- 22b76b8f Parked: v11b-voxa-live-tap-real-sink failed its gate: parked-branch marker + rc7 note. 0.1.12: docs-only, historical — port only for history. Files: docs/release/0.1.9-rc7-local.md, tools/live_reference_check.py.
- a5653c6a test render-tap window test skips without a display, runs with one (v11c step 2, #72): display-gated test. 0.1.12: none — test file absent. Files: tests/test_render_tap_real_sink.py.
- 354605ef fix opt out of numpy huge-page madvise before import; DTLN block work was 20x kernel-bound (v11c, #72): madvise opt-out speeds DTLN. 0.1.12: none — no madvise handling in voxa/__init__.py or conftest.py. Files: tests/conftest.py, voxa/__init__.py.
- 5ee6e9c1 feat one +-1500 ms wide cross-correlation anchor per reply, logged live as echo delay (v11c step 4, #72): wide-anchor echo-delay measurement. 0.1.12: none — audio.py has no wide anchor (wide_anchor: 0 hits). Files: voxa/audio.py.
- 6ff42162 feat degraded text veto compares phonetically, never promotes audio explained by the render envelope (v11c step 5, #72): phonetic degraded veto. 0.1.12: none — bargectl.py has no phonetic veto. Files: tests/test_bargein_degraded_turn_promote.py, voxa/bargectl.py.
- 37716de3 fix an epoch kept the DTLN stage instead of dropping the echo path to None (v11c step 4, #72): epoch root-cause fix. 0.1.12: none — test_device_epoch.py exists but is the pre-fix version. Files: tests/test_device_epoch.py, voxa/audio.py.
- 3e280911 fix the app's direct canceller now names its mode, so an epoch keeps DTLN (v11c step 4, #72): canceller mode naming. 0.1.12: none — test_device_epoch.py pre-fix. Files: tests/test_device_epoch.py, voxa/audio.py, voxa/window.py.
- 89831e1e diag one INFO naming the live echo backend and its reference (v11c step 4): backend INFO log. 0.1.12: none — no such line in window.py. Files: voxa/window.py.
- 226f4583 diag log the canceller reborn by an epoch, so live flapping is visible (v11c step 4): epoch-rebirth log. 0.1.12: none — audio.py has no reborn log. Files: voxa/audio.py.
- 87e5749a diag name a blank reference window with its stamp numbers (v11c step 3): blank-window diagnostic. 0.1.12: none — audio.py lacks it. Files: voxa/audio.py.
- 77aca447 fix the echo path's floor reading on a silent microphone never decides user (v11c step 5, #72): floor-reading attribution rule. 0.1.12: none — attribution.py has no floor rule. Files: tests/test_attribution.py, voxa/attribution.py.
- c7b381ac fix DTLN reads the render map at the exact-lock travel, like every other route (v11c step 3, #72): DTLN render-map travel. 0.1.12: none — test_device_epoch.py pre-fix. Files: tests/test_device_epoch.py, voxa/audio.py.
- 4ffc4863 fix no speech on the cleaned signal and no words never decides user; fresh capture re-measures latency (v11c step 5, #72): no-speech/no-words rule + capture latency re-measure. 0.1.12: none — attribution/audio lack it. Files: tests/test_attribution.py, voxa/attribution.py, voxa/audio.py.
- 8d984b13 fix stamp the render-tap audible anchor with the buffer's device-clock running time, query latency the way the sandbox gi answers it (v11d item 1, #72): running-time anchor stamping. 0.1.12: none — timeline.py stamps differently; test_render_tap_running_time_anchor.py absent. Files: tests/test_render_tap_running_time_anchor.py, voxa/timeline.py.
- ba2759bd fix a Whisper hallucination on noise never interrupts Voxa unless the cleaned signal has real speech (v11d item 2, #72): hallucination guard in the barge-in path. 0.1.12: partial overlap — voxa/agent/hearing.py drops repeated-word hallucinations (a different mechanism); the barge-in guard is absent (test file absent). Files: tests/test_bargein_whisper_hallucination_guard.py, voxa/attribution.py, voxa/bargectl.py, voxa/bargein.py.
- d6bd2dee fix GstSinkClock tries query_latency then the working Gst.Query (v11d item 1, #72): latency query fallback for sandbox gi. 0.1.12: partial — timeline.py GstSinkClock.latency() uses pipeline.query_latency() only (pre-fix shape); merge the Gst.Query fallback into 0.1.12's newer method. Files: voxa/timeline.py.
- faff5645 fix debounce the idle face state change to 300 ms (v11d item 3, #72): idle-face debounce. 0.1.12: none — ui/state.py has no debounce. Files: tests/test_idle_face_debounce.py, voxa/ui/state.py, voxa/window.py.
- fba7108e fix reject the GST_CLOCK_TIME_NONE sentinel in the render-tap anchor (v11d item 1, #72): sentinel rejection. 0.1.12: none — no CLOCK_TIME_NONE handling in timeline.py. Files: voxa/timeline.py.
- 5c0fd93c fix treat the GST_CLOCK_TIME_NONE max-latency as 'no answer' (v11d item 1, #72): sentinel max-latency fix. 0.1.12: none — same as above. Files: voxa/timeline.py.
- f728fd4b fix the debounced face commit traces to barge.log (v11d item 3, #72): face-change trace. 0.1.12: none — window.py lacks it. Files: voxa/window.py.
- da05a00d three attribution fixes from the 18:35 audit + signed echo travel (v11d, #72): large multi-module attribution/align/transcription fixes. 0.1.12: none — align.py has ExactAligner/ExactDelayLock but not the signed-travel fixes; 5 test files absent. Files: tests/test_align_exact.py, tests/test_attribution.py, tests/test_bargein_text_echo_veto.py, tests/test_bargein_whisper_hallucination_guard.py, tests/test_transcription.py, voxa/align.py, voxa/attribution.py, voxa/audio.py, voxa/bargectl.py, voxa/bargein.py, voxa/conversation.py, voxa/refmask.py, voxa/transcription.py, voxa/window.py.
- f7fb6940 echo-health trace gains the exact lock state (lock_ms/lock_confident/lock_degraded) (v11d, #72): lock-state tracing. 0.1.12: none — lock_confident: 0 hits. Files: voxa/window.py.
- 3077592b park the echo reference before the first reply: pilot chirp + converged wide anchor (v11d, #72): pilot-chirp parking of the echo reference. 0.1.12: none — chirp: 0 hits; speech.py diverged ~1.3k lines. Files: tests/test_audio_wide_anchor_travel.py, voxa/audio.py, voxa/speech.py, voxa/window.py.
- b4d38b66 test scaffold FakeAudio/FakeSpeech mirror the shipped echo-delay API (v11d): test fakes for the echo-delay API. 0.1.12: none — test_render_tap_real_sink.py absent. Files: tests/test_render_tap_real_sink.py.
- e6108072 attribution a PARKED (unproven) echo delay may not carry a second source alone (v11d, #72): parked-delay rule. 0.1.12: none — parked_delay: 0 hits. Files: tests/test_attribution.py, voxa/attribution.py, voxa/window.py.
- 66a3adac hallucination guard: unproven delay + known phrase still holds; guard runs after attribution (v11d 22-char): guard ordering fix. 0.1.12: none — no barge-in guard ordering. Files: tests/test_bargein_whisper_hallucination_guard.py, voxa/bargectl.py, voxa/bargein.py.
- 7ecda5d6 attribution a live render tap reading silent at a pre-echo span is the arrival gap, not a silent tap (v11d aiyana): arrival-gap rule. 0.1.12: none — arrival_gap: 0 hits. Files: tests/test_attribution.py, voxa/attribution.py, voxa/window.py.
- cf3023b2 hearing turn events ride an unbounded control queue, never drop-oldest (root cause: 1695 hearing-drops) (v11d): unbounded control queue replaces drop-oldest. 0.1.12: CONFLICT — hearing.py has the bounded drop-oldest queue (maxsize) this commit replaces; port as a deliberate replacement, re-run the drop-count tests. Files: tests/test_bargein_worker.py, voxa/hearing.py, voxa/window.py.
- cdabe18b hallucination guard a cross-script invention never interrupts (sakura live): cross-script guard. 0.1.12: none — no such rule in the barge-in path. Files: tests/test_bargein_whisper_hallucination_guard.py, voxa/bargectl.py, voxa/bargein.py.
- 91976d93 echo delay the pilot chirp SEEDS the lock (rhY's 21:48 note): pilot seeds the delay lock. 0.1.12: none — align.py has no pilot seeding. Files: tests/test_align_exact.py, tests/test_audio_wide_anchor_travel.py, voxa/align.py, voxa/anccal.py, voxa/audio.py, voxa/window.py.
- 464cec1b echo delay a resolved pilot always NARROWS the lock window (confidence is the gate): lock-window narrowing. 0.1.12: none — no narrowing in align/audio. Files: voxa/align.py, voxa/audio.py, voxa/window.py.
- 906548a2 v11d pilot correlated against the KNOWN chirp, not the map (probe method): probe-method fix. 0.1.12: none — flatpak yml differs; test file absent. Files: io.github.crhy.voxa.yml, tests/test_audio_wide_anchor_travel.py, voxa/audio.py.
- c526cf8e v11d rc9-local release notes — 22-char live gate met: historical rc9 note. 0.1.12: docs-only, superseded by the 0.1.12 release notes — port only for history. Files: docs/release/0.1.9-rc9-local.md.
- 5e6ed33f v11e wake word — phonetic start-only matcher + Whisper hotwords for Voxa: start-only phonetic wake matcher + hotwords. 0.1.12: none — transcription.py has no hotwords (only tools/wake_replay.py uses them offline); conversation.py strip_wake_word/_fuzzy_strip is the pre-v11e matcher. Files: tests/test_conversation.py, tests/test_dictation.py, tests/test_interpreter_mode.py, tests/test_rtf_guard.py, tests/test_transcription.py, voxa/conversation.py, voxa/transcription.py.
- e0a2e33a v11e a short pause never cuts the wake word off its request: short-pause rule. 0.1.12: none — conversation.py lacks it. Files: tests/test_conversation.py, voxa/conversation.py.
- 7f4eda35 v11e her own mic input level — per-microphone calibration: new per-mic level module. 0.1.12: none — voxa/miclevel.py absent. Files: tests/test_mic_input_level.py, voxa/config.py, voxa/miclevel.py.
- d35316dd v11e wake matcher kept loose — the strict gate is pausepolicy's job: loose/strict wake split. 0.1.12: none as such — pausepolicy.py EXISTS in 0.1.12 from another branch; this is the integration point, not a duplicate. Files: tests/test_conversation.py, voxa/conversation.py.
- 8b1dc32f v11e VoxaTest closed-loop prompt level: closed-loop prompt-level measurement. 0.1.12: partial — tools/voxatest_volume_check.py exists (this commit adds --loop to it); voxatest/promptlevel.py absent. Files: tests/test_voxatest_prompt_level.py, tools/voxatest_volume_check.py, voxatest/promptlevel.py.
- 22d4b428 v11e wake the early-check model and the live bench get the same Voxa hotword bias: hotword bias for early-check model + bench. 0.1.12: none — voxa/bench/runner.py exists but has no hotword bias. Files: tests/test_conversation.py, voxa/bench/runner.py, voxa/conversation.py.

## Port tasks (ordered, each with an offline gate)

Gate convention for every task: run the listed test files offline with
`dbus-run-session -- xvfb-run -a /media/rhy/data/voxa-testvenv/bin/python -m pytest -q -p no:cacheprovider tests/<files>`,
then the full suite; failures must not exceed the 68 pre-existing environment failures of the
release/0.1.12 base and no currently-passing test may fail. Live-audio verification is OUT of
scope for every port task (needs rhY's OK; offline replays only). Never benchmark the big brain
inside a task.

- Port 1 — scripted listening foundation (#130 v10): 1ddf43b1, 52025495, d12c78a0, 763f9264 (+ re-commit a2a656b5's v10 parents instead of merging the parked branch). Self-contained new module (voxa/listening.py); lowest conflict risk; everything else builds on window.py/application.py which it touches. Gate: tests/test_voxa_listening_state.py, tests/test_voxa_application_actions.py, tests/test_voxatest_listening.py, tests/test_window_scripted_listening.py.
- Port 2 — barge-in robustness + talk-over (v11 steps 2-6): 299e2e56, 719cedde, 1899bfcd, 868dab66, e7f6ce15 (496ef93a docs-only, optional). Builds on Port 1's window.py/application.py state; bargectl.py and capture.py changes are small and independent of the echo-delay stack. Gate: tests/test_bargein_degraded_turn_promote.py, tests/test_held_span_turn_boundaries.py, tests/test_voxatest_talk_over.py.
- Port 3 — render-tap reference correctness (v11 step 2 + v11b): 6085250a, 850046da, e62efff0, 546154f8, 9fa4c15f, a5653c6a (22b76b8f docs-only, optional). timeline.py is the merge point: 0.1.12's GstSinkClock came from another branch and differs — resolve each hunk against 0.1.12, not the v11 base. Gate: tests/test_render_tap_silent.py, tests/test_render_tap_real_sink.py (xvfb), tests/test_render_reference_turn_window_map.py.
- Port 4 — echo path: epoch, DTLN, wide anchor, attribution floors (v11c): 354605ef, 5ee6e9c1, 6ff42162, 37716de3, 3e280911, 89831e1e, 226f4583, 87e5749a, 77aca447, c7b381ac, 4ffc4863. Depends on Port 3's timeline.py/render-map work; all epoch fixes land in test_device_epoch.py which exists in 0.1.12 in pre-fix form — port the whole file set together. Gate: tests/test_device_epoch.py, tests/test_attribution.py, tests/test_transcription.py, tests/test_bargein_degraded_turn_promote.py.
- Port 5 — render-tap anchor, hallucination guard, pilot lock, control queue (v11d): 8d984b13, ba2759bd, d6bd2dee, faff5645, fba7108e, 5c0fd93c, f728fd4b, da05a00d, f7fb6940, 3077592b, b4d38b66, e6108072, 66a3adac, 7ecda5d6, cf3023b2, cdabe18b, 91976d93, 464cec1b, 906548a2, c526cf8e (docs-only, optional). Largest task (20 commits, one live-debug day); cf3023b2 replaces 0.1.12's drop-oldest queue — flag it for rhY. If too big for one PR, split 5a = anchor/sentinel/debounce (8d984b13, d6bd2dee, fba7108e, 5c0fd93c, faff5645, f728fd4b) then 5b = guards/pilot/queue (the rest). Gate: tests/test_render_tap_running_time_anchor.py, tests/test_bargein_whisper_hallucination_guard.py, tests/test_idle_face_debounce.py, tests/test_align_exact.py, tests/test_audio_wide_anchor_travel.py, tests/test_bargein_worker.py, tests/test_bargein_text_echo_veto.py.
- Port 6 — wake word, mic level, VoxaTest closed loop (v11e): 5e6ed33f, e0a2e33a, 7f4eda35, d35316dd, 8b1dc32f, 22d4b428. Last because it rewrites the wake matcher in conversation.py/transcription.py (conflicts with Port 2/4/5 edits to the same files) and integrates with 0.1.12's existing pausepolicy.py; miclevel.py and promptlevel.py are new files. Gate: tests/test_conversation.py, tests/test_transcription.py, tests/test_mic_input_level.py, tests/test_voxatest_prompt_level.py, tests/test_dictation.py, tests/test_rtf_guard.py, tests/test_interpreter_mode.py.

## Conflict map (files the task flagged)

- voxa/window.py: touched by 30+ commits; every port task merges against 0.1.12's diverged version (~4k diff lines). Expect the most conflict resolution here.
- voxa/align.py, voxa/conversation.py, voxa/bargectl.py, voxa/transcription.py: edited by both the v11c/v11d stack and v11e — keep Port 4/5 before Port 6.
- voxatest/__main__.py: Port 1, Port 2 and Port 6 all touch it — sequential only.
- tests/test_device_epoch.py: three v11c fixes; port as a set in Port 4.
- voxa/hearing.py: cf3023b2 (Port 5) replaces 0.1.12's bounded queue — the only deliberate behaviour replacement in the plan.
- voxa/timeline.py: 0.1.12's GstSinkClock is a different lineage; Ports 3 and 5 merge hunk-by-hunk.

## Open questions for rhY/Claude

- The 22-char live gate (c526cf8e) and the "talk-over on both mics" behaviour were validated live on rhY's machine; offline gates prove code, not ear. Decide who runs the live confirmation after the ports land.
- Whether the three docs-only commits (496ef93a, 22b76b8f, c526cf8e) should be ported at all, or left as history in the parked branches.
- cf3023b2's unbounded control queue changes drop semantics that 0.1.12's bench reports as transport drops — confirm the bench accounting still matches after the swap.