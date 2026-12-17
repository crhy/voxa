# Voxa / VoxaTest installed-app acceptance, 2026-12-17

Task `vverify1r-voxa-installed-acceptance`, issue [#152](https://github.com/crhy/voxa/issues/152).
This record integrates and verifies the follow-up chain on current `origin/main`
(`9534f2336ffe93694be8d9edcc0626057f8b71bb`), builds both Flatpaks from it, clean-installs
them, and exercises the installed experience. Anything without measured evidence is
recorded as pending, never as a pass.

## Prerequisites (verified, not redone)

- `bin/voxa-require-merged-fixes.sh` passes from the checkout: rhYdesk's
  `strata/rd31b-rhydesk-integration` is merged into rhYdesk main with
  `docs/INSTALLED-ACCEPTANCE.md`; Voxa PR #149 (merge `101fda85`) and PR #151
  (merge `a615311c`) are merged and present in this checkout.
- The step-0 base `origin/strata/f673-voxa-email-triage` does not exist on origin; the
  local branch of that name is at `101fda85` (the #149 merge) and is an ancestor of
  `origin/main`, so per the rerun instruction the work starts from current `origin/main`.
- The complete follow-up chain is already on main and was verified, not redone:
  vspeed1 + vfix11 via #151 (`a615311c`), the recovered vfix12 reference-health work,
  the default-model catalog/RAM fix (`eacdc063`) and the #9 GPU test isolation
  (`ab84570c`) via the #152 merge (`337b94f2`), plus the f667 (`e91797a5`) and
  f670 (`9534f233`) merges. `git merge-base --is-ancestor` confirms the parked
  `vx152a` branch and local `f673` are ancestors of `origin/main`.

## Deterministic verification (run from the checkout, 2026-12-17)

- `/Voxa/.venv/bin/ruff check voxa voxatest tests voxa.py`: all checks passed.
- `voxa/window.py`: 4789 lines (budget 4800).
- `python3 tools/release_check.py`: release metadata OK, version 0.1.12,
  bundle `Voxa-0.1.12-x86_64.flatpak`.
- `bin/voxa-no-new-failures.sh origin/main`: **NO_NEW_FAILURES** — base
  (`origin/main` worktree) 6917 passed, 5 skipped, 1 deselected, 0 failed in 470.53 s;
  the task tree is byte-identical to `origin/main` (`git diff origin/main...HEAD` empty),
  its run also reported 0 failures. The DTLN frame-shift latency benchmark stays
  deselected (timing test, needs an idle machine).
- CI on this exact commit: run [49704224597](https://github.com/crhy/voxa/actions/runs/49704224597)
  passed `test`, `gtk-tests` and `flatpak` (release/pages jobs are tag-only).
- #9 `CUDA_VISIBLE_DEVICES` isolation: resolved on main by `ab84570c` (test-only
  autouse fixture in `tests/test_gpu_devices.py`; CPU launcher semantics deliberately
  unchanged, #9's launcher-policy question stays open by design). Covered by the suite
  runs above; no further change was needed.
- Reference-health / delay-lock (deterministic half, merged with #152): the 11→10 HOLD
  recount, injected-clock stall/silence/cancellation/recovery tests, live-turn freshness
  and the real-Gst-buffer delay-lock test (`test_the_render_taps_reference_locks_the_known_travel`,
  locks the measured −34 ms travel) are present and pass in the suite. The **live**
  physical-room delay-lock measurement is still pending (below).
- Default brain fresh install (re-measured by vx152ar the same day): the release GGUF
  downloads at 684935520 bytes, sha256 `6d52334c0ba9a8f6f38e785b5b9c45997ea5ad537fd9776d8b665ff8d0384377`,
  matching the `smallbrain.SPACED_BRAIN` pins. The Ollama tag `spaced:0.8b` is not
  publicly pullable.

## Flatpak builds from this commit

Built locally with `flatpak-builder --user` against the GNOME 50 runtime (flatpak
1.18.6), warm module cache, from `9534f233`:

| App | Export commit |
| --- | --- |
| io.github.crhy.voxa | `6d6f9d0daa76a88af7173e7fe1157abfe06a72bbc857212a39798a1f9500bbff` |
| io.github.crhy.voxatest | `2bf89fbafcbdb8b176858f71276284e6f2ce6ed0f9fbffdd72b4486cd1631e9e` |

Release bundles (`flatpak build-bundle --arch=x86_64
--repo-url=https://crhy.github.io/voxa/flatpak-repo/`), kept in
`/media/rhy/data/fleet-tmp/vverify1r/bundles/`:

| Bundle | Bytes | sha256 |
| --- | --- | --- |
| Voxa-0.1.12-x86_64.flatpak | 507948216 | `393c73857f22e762c7bbde089993aacda054ca01509abacea538f31341da0e13` |
| VoxaTest-0.1.12-x86_64.flatpak | 381239744 | `a4d834a1bf0f9f7c796a22a9269e70785bc9abe12e6d41dc7c517f74dade91f9` |

The two pre-existing icon warnings ("Icon not matching app id … voxa") reproduce the
earlier recorded builds; they are known and cosmetic.

## Clean install and installed-app checks (BigBoy, 2026-12-17)

The previously installed builds were io.github.crhy.voxa `f6959d6f…` (2026-12-15 17:43)
and io.github.crhy.voxatest `a19d719b…` (2026-12-13 16:55). Their `~/.var/app` data
directories were backed up, both apps uninstalled, and the two bundles above installed
fresh from file (first-install-from-bundle path, per docs/RELEASING.md):

- `flatpak info` confirms the installed commits are exactly the two builds above;
  version 0.1.12 (Voxa) / 0.1.2 (VoxaTest).
- **Voxa opens** from the clean install: visible 900x650 window, config.json generated
  with sane defaults (wake word `voxa`, echo `dtln`, microphone auto-detected), the
  whisper-tiny asset download starts, and the TTS pipeline comes up (`audio-start …
  path=tts-stream`). With no AI backend configured yet it reports "cannot start the
  selected AI server" — the expected fresh-install state; the default brain itself was
  verified installable fresh above.
- **VoxaTest opens** from the clean install: visible 990x1050 window, no errors.
- `voxatest doctor --dry-run` inside the installed VoxaTest Flatpak: RESULT OK with
  1 WARN (drift estimate: no output sink reported in a dry run), the device/AEC/
  isolation/action-log/soak-plan checks PASS.
- Report save path: `voxatest run --offline --limit 2` inside the installed Flatpak
  passed 2/2 (average score 100.0) and persisted
  `~/Documents/VoxaTest/reports/run_20261217_072158_075158_3_1582cc4b.{json,txt}`
  plus `~/Documents/VoxaTest/VOXATEST_FAILURES.md`.
- After the checks, rhY's original `~/.var/app` data directories were restored and a
  final Voxa launch with them opened cleanly (900x660, no errors) and quit cleanly.
  All windows opened by this task were closed.

Flatpak environment note for anyone re-running these checks from a fleet shell: with
the fleet's private `XDG_DATA_HOME`/`XDG_CONFIG_HOME` exported, `flatpak run` did not
mount `xdg-documents` and the app's Documents writes landed in a throwaway overlay
(a report written that way vanished). Run with `env -u XDG_DATA_HOME -u XDG_CONFIG_HOME`
(the runner's environment already does); the install/update remotes are unaffected.

## Report consent/preview/save/send and the collector — pending, not implemented

- The installed apps have the local save path only (above). There is no report
  consent/preview/send UI and no send module on main yet: no `voxa/report.py`,
  no `voxatest/reportsend.py`, no recipient list. That is the queued `vrep1r` work.
- The collector is **not** provisioned: nothing in the repo or on this machine is a
  designated collector server, and no reports arrive anywhere yet. Per issue #152 and
  the 2026-12-14 review, production sending needs a real maintainer recipient and a
  separately provisioned collector; a test recipient must never ship. Send stays
  disabled with local save available until then.
- The VoxaTest publication/install button (`vrep0r`) and the setup wizard
  (`vrep2r`, beyond the existing `voxatest doctor`) are queued after this task.

## Field-fill / email workflows — partial

- The underlying tools exist and are covered by the suite: `voxa/agent/tools/forms.py`
  and `voxa/agent/tools/mailtriage.py` (13 triage tests in
  `tests/test_f645_email_triage.py`, all passing).
- Live email needs configured credentials (mail_host/mail_user/mail_password are empty
  on a fresh config); the named-field voice routing polish is the queued `f672r` task
  and the triage category completion is `f673r`. Neither is claimed here.

## Pending evidence (missing hardware/measurement — NOT a pass)

All of these stay open, with the exact commands recorded in
`tasks/notes-vx152ar-voxa-acceptance-after-merge.md`:

- Live physical-room playback/reference delay-lock measurement (the deterministic
  tests above do not replace it).
- BigBoy and secondary-machine physical loopback latency: end-of-speech → first
  audible median ≤600 ms including endpointing, p90 ≤900 ms, weather/news first audio
  ≤900 ms, zero mid-reply gaps >300 ms in the 123-case run, chunk transitions <150 ms
  (docs/SPEED.md targets, still "not measured" on both machines). This task ran on
  BigBoy under fleet load (Strata server active, load > 3), which the quiet-machine
  rule excludes for live audio measurement.
- The live 123-case VoxaTest run and cold/warm model-start coverage on real hardware.

## Environment

- BigBoy (this machine), Spaced Linux 12.26.2, NVIDIA GeForce RTX 4070 Ti SUPER
  (16376 MiB), Python 3.14.11, flatpak 1.18.6, GNOME 50 runtime, MATE/X11 session.
- Published release at the time of writing: tag `v0.1.12` (`a4e1ed40`, an ancestor of
  main) with its GitHub release bundle (2026-12-13); the update repository at
  `https://crhy.github.io/voxa/flatpak-repo/` answers (summary HTTP 200). Current main
  is ahead of that tag; no tag or publication was made by this task (release
  authorization is rhY/Claude's call).

## Outstanding limitations

- The installed-app acceptance covers install/open/diagnostics/report-save on BigBoy
  only; the secondary machine and the live latency targets remain pending as above.
- The fresh-install Voxa state was exercised without a configured AI backend; full
  voice acceptance needs the default brain installed (verified installable) and rhY's
  live session.
- The `voxa2-origin`/`voxatest-origin` remotes now point at the published Pages
  update repository (the bundle-recorded URL); the previous file:// remote directory
  no longer exists on this disk.