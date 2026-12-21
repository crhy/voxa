# Voxa 0.1.13-rc1 — release notes (DRAFT, not published)

Prepared 2026-12-20 from branch `strata/vrel27-voxa-release-0113-prep` (fleet task vrel27,
issue #180). Updated 2026-12-20 on branch `strata/vrel31-voxa-rc13-build` (fleet task vrel31,
issue #197): the #197 review fixes (vrel28-vrel30) are merged into this branch. Rebuilt
2026-12-20 as 0.1.13-rc14 on branch `strata/vrel31b-voxa-rc14-build` (fleet task vrel31b,
issue #197): the vrel28b/vrel30b verification tasks confirmed the dictation-safety (#197
findings 1-3) and report (findings 5-8) fixes already in rc13 — no code changed since rc13.
Rebuilt 2026-12-21 as 0.1.13-rc15 on branch `strata/vrel31c-voxa-rc15-build` (fleet task
vrel31c): rc14 plus the conversational follow-up fixes (vconv1) from rhY's 2026-12-20 field
report, on top of main (which by then also carried the timeline sample-rate fix, #150).
**Nothing is tagged, published or installed by this task**: the live VoxaTest
run rhY approves comes first, and Claude does the tag/release after it.

## What changed

The full list is the single `## 0.1.13-rc1 — 2026-12-18 (pre-release)` entry in
`CHANGELOG.md`, which folds in the vrel1–vrel26 fixes (issues #154–#183, #132, #143, #144,
#147, #148) plus the rc-cycle features. In short:

- **Hearing/echo pipeline stability** (vrel1–vrel4, vrel9–vrel12): bounded reference-mask
  history and DTLN buffers, GCC-PHAT off the capture thread, canceller built before it is
  published, swallowed AEC3/reference failures surfaced, AEC3 never discards a partial
  frame, one reference window per mic chunk, DeviceWatcher wake-event polling.
- **Worker lifecycle** (vrel5, vrel8): TTS finish gated on generation currency, prepared-file
  leaks stopped, hearing/dictation/conversation worker restarts can no longer double the
  thread, control queue bounded.
- **Safety and secrets** (vrel6, vrel13–vrel16): declared tool risk and timeout enforced with
  a spoken yes, secrets ride stdin never argv, action log masks speech and meta, keyring
  migration keeps 0600, backup redaction fails closed, face/voice bundle manifest SHA-256
  pinned with a safe tarfile filter.
- **Endpointing and interruption** (vrel7, vrel23, vrel24, vrel25): bounded TTS stream waits,
  INTERRUPTED reachable from every state adjacent to speaking, the acoustic verdict vetoes
  the early endpoint cut, live dictation typing chunked with xdotool-timeout reconciliation.
- **Sizing and slow machines** (vrel21, vrel22): Spaced 0.8b leads the GGUF brain
  suggestions, card-less machines sized against their RAM share, redundant Whisper passes
  per turn bounded.
- **Release engineering** (vrel18–vrel20, vrel26): CI hardened (SHA-pinned actions,
  timeouts, draft releases), tests run against a throwaway HOME/XDG, `release_check.py`
  requires the changelog entry, timeline RLock + atomic profile writes, NVML sources
  verified, p2p seeds https-only.
- **New rc-cycle features** per the CHANGELOG entry: the bundled local Kokoro default voice,
  Maggie (#188), browser field-fill routing (f672, #63),
  email triage categories (f673, #56), subscription recognition and bill reminders (#60),
  the graphics-card picker (#9, #113), receipt logging (#62), IMAP inbox reading (#56),
  meeting notes (#65), exchange-backed Bitcoin answers (#46), and more.
- **#197 review fixes, merged 2026-12-20 (vrel29 directly; vrel28 and vrel30 from their parked
  branches)** — all eight findings of Astra's 0.1.13-rc1 review: dictation never erases
  pre-existing text on a typing timeout (finding 1, #174), never types into the wrong window
  (finding 2), repeated Undo stays consistent with the document (finding 3); a cancelled or
  failed Ollama update leaves the working server alone (finding 4, #185); report log trimming
  keeps the newest suffix that fits and always makes progress (finding 5), the report
  description is part of one previewed/saved/delivered snapshot (finding 6), the built wheel
  ships the report configuration (finding 7), and a failed report delivery restores Send
  without duplicate in-flight requests (finding 8). Details and tests per finding are in the
  CHANGELOG entry.
- **Conversational follow-ups fixed 2026-12-21 (vconv1, rhY's 2026-12-20 field report on
  rc14)** — in-window follow-ups are transcribed by the full ASR model, not the wake model;
  "tell me / explain / describe" count as follow-ups without the wake word; a follow-up that
  began inside the window is heard even when the window expires mid-sentence (pause, media
  and lock still close it for good); and the READY standby text says when "Voxa" is required.
  Each defect was reproduced with a failing test first
  (`tests/test_vconv1_followups.py`). Details in the CHANGELOG entry.

## Gate (offline, this branch)

- `python3 -m ruff check voxa tests`: clean (ruff 0.17.0).
- Full offline suite on this branch (vrel31, with the #197 fixes merged), bare system
  interpreter under `xvfb-run`: **71 failed, 7207 passed, 33 skipped** in 486.82 s
  (`timeout 1800 xvfb-run -a python3 -m pytest -q -p no:cacheprovider tests`; log
  `.tmp-validation/full.txt`). All 71 failures reproduce as the identical test set on a
  clean `origin/main` worktree — zero merge-caused failures (they are the pre-existing
  environment failures documented from vrel27 onward). The earlier vrel27 gate run
  (7276 passed, 5 skipped, 0 failed, via the `/Voxa/.venv` PYTHONPATH that no longer
  exists) was on the pre-#197 tree.
- Full offline suite on the rc14 rebuild (vrel31b), same command and bare interpreter:
  **71 failed, 7207 passed, 33 skipped** in 480.90 s (log `.tmp-validation/full.txt`,
  failing ids `.tmp-validation/vrel31b-failed-ids.txt`). The 71 failing ids are identical
  to the rc13 record (`.tmp-validation/vrel31-failed-ids.txt`): the two merges were
  no-ops (both branches were already ancestors of HEAD) and the branch carries no code
  change over origin/main, so nothing here can be merge-caused.
- Gate on the rc15 branch (vrel31c), run verbatim and in the runner's stripped-env form:
  ruff clean, `local:maggie` in `voxa/config.py`, the rc15 Flatpak present, and
  **51 passed** (`timeout 900 xvfb-run -a python3 -m pytest -q -p no:cacheprovider
  tests/test_vconv1_followups.py tests/test_vrel28_typing_boundary.py
  tests/test_release_metadata.py`). The whole `tests/` suite was not re-run for rc15;
  the vconv1 branch's own record (its fleet notes) covers the surfaces it touched.
- Four test functions in `tests/test_bargein_worker.py` and `tests/test_window_tools.py`
  were timing/race-flaky under load and are de-flaked in commit `3a9a2759` (test-only
  changes, no product code): the barge-in worker test now counts only its own hearing
  workers (other tests leak live threads), the model-question log test asserts the
  deterministic pre-call record, and the dialog-placeholder and browser-cancel tests hold
  the transient state long enough to be observed deterministically.

## Scorecard (`tools/voxa_scorecard.py`, recorded evidence only)

- **rc11 recorded run** (`.tmp-validation/vrel27-scorecard-rc11.json`, from
  `docs/voxatest/live-rc11-20261213/`): **0 wake violations (PASS)**, 72 requests /
  65 replies, first-reply latency **p50 495 ms, p90 871 ms** (p99 1624 ms, mean 581.5 ms,
  max 1767 ms). VoxaTest 123/123.
- **session-20261213-1737**: 0 wake violations, p50 908 ms / p90 1087 ms.
- **Live state logs (2026-12-19, older installed app)**: 3 wake violations (FAIL) — all
  virtual-mic test utterances at 04:27/04:32/04:58, not real-room speech; p50 502 ms /
  p90 1261 ms.
- Versus the 0.1.12 baseline (p50 ~0.5 s, p90 ~1.0 s) the recorded rc11 numbers are at or
  slightly better. Caveat from `docs/SPEED.md`: these are recorded-evidence numbers, not a
  target baseline; the live targets (median ≤ 600 ms, p90 ≤ 900 ms) stay unmeasured until
  an idle-machine live run.

## Flatpak bundle

- `~/Voxa-0.1.13-rc1-local.flatpak`, built locally from `io.github.crhy.voxa.yml`
  (`flatpak-builder --user --state-dir=.flatpak-builder --repo=.build/repo .build/rel27
  io.github.crhy.voxa.yml`, then `flatpak build-bundle`). **Not installed, not started.**
- `~/Voxa-0.1.13-rc13-local.flatpak` (2026-12-20, fleet task vrel31): rebuilt from this
  branch with the #197 fixes merged, same commands (`FLATPAK_BUILDER_N_JOBS=6 flatpak-builder
  --user --disable-rofiles-fuse --force-clean --state-dir=.flatpak-builder --repo=.build/repo
  .build/rel27 io.github.crhy.voxa.yml`, then `flatpak build-bundle --arch=x86_64`):
  builder exit 0, bundle exit 0, 844,435,000 bytes. The build carries the pinned Kokoro
  voice (`share/voxa/models/kokoro/model.onnx` sha256 7d5df8ec... and `voices.bin` sha256
  bca610b8..., both matching the manifest pins). **Not installed, not started.**
- `~/Voxa-0.1.13-rc14-local.flatpak` (2026-12-20, fleet task vrel31b): rebuilt from
  `strata/vrel31b-voxa-rc14-build` with the same commands as rc13 (`FLATPAK_BUILDER_N_JOBS=6
  flatpak-builder --user --disable-rofiles-fuse --force-clean --state-dir=.flatpak-builder
  --repo=.build/repo .build/rel27 io.github.crhy.voxa.yml`, then `flatpak build-bundle
  --arch=x86_64`): builder exit 0, bundle exit 0, 844,434,720 bytes. The build carries the
  pinned Kokoro voice (`model.onnx` sha256 7d5df8ec... and `voices.bin` sha256 bca610b8...,
  both matching the manifest pins, sha256sum-verified from the repo commit the bundle was
  built from). **Not installed, not started.**
- `~/Voxa-0.1.13-rc15-local.flatpak` (2026-12-21, fleet task vrel31c): rebuilt from
  `strata/vrel31c-voxa-rc15-build`, based on `origin/strata/vconv1-voxa-conversational-
  followups` (tip 1acdb26f), with the same commands as rc14 (`FLATPAK_BUILDER_N_JOBS=6
  flatpak-builder --user --disable-rofiles-fuse --force-clean --state-dir=.flatpak-builder
  --repo=.build/repo .build/rel27 io.github.crhy.voxa.yml`, then `flatpak build-bundle
  --arch=x86_64`): builder exit 0, bundle exit 0, 844,437,008 bytes. Only the `voxa` module
  rebuilt (repo commit 2cd4fa0c589c...); the bundle carries the vconv1 code (verified from
  the repo commit it was built from) and the pinned Kokoro voice (`model.onnx` sha256
  7d5df8ec... and `voices.bin` sha256 bca610b8..., both sha256sum-verified). **Not
  installed, not started.**
- One manifest fix was needed: the pycryptodome 4.8.0 x86_64 wheel sha256 pin in
  `python3-requirements-flatpak.json` did not match what PyPI serves (commit `9d7299d7`;
  all 82 pinned sources re-verified against the PyPI JSON API).

## Known issues

From the CHANGELOG `### Still open`:

- The voice-server download bundle is not published yet: the `voice-server-1` tag that makes
  `voice-server-1.json` and the bundle downloadable has not been pushed, so the Preferences →
  Voice download row 404s until the owner pushes the tag (#188).
- `charlotte` has an empty Kokoro blend: the bundle ships the weights, but her voice needs a
  heavy (Chatterbox/Qwen3-TTS) design or has to be dropped from the roster (#188).
- Which big-brain model to run, how the GPU is split between the two brains, and the
  review sampling rate remain to be decided by measurement (#116 §7); the escalation prompt
  and the disagreement-to-VoxaTest-case improvement loop are not built yet.
- The High face download can arrive from more than one source; published checksums are
  checked either way (#117).
- Repo findings from this task: there is no `AGENTS.md` in voxa (the task says to read it);
  the existing tag `v0.1.13-rc1` points at `9db89e34` (2026-12-18) — whether to move it to
  this branch or cut an rc2 is a decision for rhY/Claude after the live run.
- **#197's further-improvement items are not fixed yet** (findings 1-8 above are): the
  speech-end-to-first-audible-response measurement and stage timings in optional diagnostics,
  microphone-calibration suggestions, endpoint detection adapted to individual speaking pauses;
  startup diagnostics, a Repair Voxa action, CI validation of installed release artifacts
  including package data, and a machine-readable Spaced Update interface; splitting window.py,
  consolidating the duplicate `AiServerManager._host_command`, and centralizing cancellation and
  worker shutdown.
- **The `strata/vrel28-voxa-dictation-typing-safety` and `strata/vrel30-voxa-report-fixes`
  branches do not exist on origin** (both tasks were parked: vrel28 because `python3 -m ruff`
  was missing at gate time, vrel30 refuted for a notes-accuracy issue only — the refuter
  re-verified its gate green). Their work is merged here from
  `parked/vrel28-voxa-dictation-typing-safety-154908` and
  `parked/vrel30-voxa-report-fixes-160540`; one vrel30 test
  (`test_multiple_logs_are_each_trimmed_newest_first`) passes on the pre-fix code too, so it
  pins behaviour rather than reproducing a defect.
- **The `strata/vrel28b-voxa-dictation-typing-safety-land` and
  `strata/vrel30b-voxa-report-fixes-notes` branches also do not exist on origin**: both tasks
  ended with no repo changes (vrel28b verified the parked dictation work; vrel30b corrected
  the vrel30 notes), and their tips — `eed209c0` and `c3916549`, the parked tips — were
  already ancestors of main, so the runner had nothing to push. The rc14 gate's merge-base
  check resolves them from remote-tracking refs recreated locally in the vrel31b checkout
  (nothing was pushed); rhY can push the two local branches if he wants them on origin.

## What this task did NOT do

No tag, no GitHub release, no issue closed, no push, no PR. No sound played, no mic
recorded, no system volume touched, no Flatpak installed, no Voxa instance started.