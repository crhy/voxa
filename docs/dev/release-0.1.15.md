# Voxa 0.1.15 — release candidate (not published)

Built from `strata/vr2-voxa-0115-candidate` at `a1b4759ad` (the version bump on top of
`origin/strata/vr1-voxa-merge-passed-fixes` `9a8078a30`). Not tagged, not pushed to main,
not published.

## The build

| What | Value |
| --- | --- |
| Bundle | `Voxa-0.1.15-x86_64.flatpak` |
| Bytes | 842,515,256 |
| sha256 | `99dc8515265012e284ee0469783fee8b8e8b31b33371c6303f09d67134da4aa1` |

Built the way the release CI builds it: `flatpak-builder --user --disable-rofiles-fuse
--force-clean --ccache` against `io.github.crhy.voxa.yml` on the GNOME 50 runtime
(flatpak 1.18.6), then `flatpak build-bundle --arch=x86_64
--repo-url=https://crhy.github.io/voxa/flatpak-repo/`. Same manifest, same bundle name
`tools/release_check.py` derives (`release metadata OK: version 0.1.15`).

## Smoke test (under xvfb)

The bundle was installed into a throwaway `XDG_DATA_HOME` (rhY's own install untouched)
and launched under `xvfb-run` with `VOXA_NO_WELCOME=1`: three Voxa windows appear
(`xdotool search --name Voxa`), the app stays up, no fatal errors in its log. The only
warnings are throwaway-session ones (document portal, session bus, MESA DRI3 software
rendering) that a bare xvfb run always shows.

## Tests in this build

- Suite: `PYTHONPATH=/Voxa/.venv/lib/python3.14/site-packages xvfb-run -a /usr/bin/python3 -m pytest -q -p no:cacheprovider tests` → **8248 passed, 4 skipped**.
- `ruff check voxa voxatest tests voxa.py` → all checks passed.
- `tools/release_check.py` → `release metadata OK: version 0.1.15, bundles Voxa-0.1.15-x86_64.flatpak and VoxaTest-0.1.15-x86_64.flatpak`.

Note for anyone re-running the gate on this machine: `/Voxa/.venv` did not exist here.
The gate's PYTHONPATH dependencies (faster-whisper, aiohttp, yt-dlp, yt-dlp-ejs,
edge-tts, pygltflib, pywebrtc-audio, onnxruntime, anthropic, nostr-sdk, pycryptodome,
numpy) were installed fresh into `/Voxa/.venv/lib/python3.14/site-packages` so the suite
runs as the gate expects; without them 57 hearing/bench tests fail on the missing
`faster_whisper` and the CDP fake-server tests die on the missing `aiohttp`.

## What is new since v0.1.14

- **First-boot welcome checks the microphone** (#76): say something normally, a live meter
  shows your voice, Voxa sets the level and gives one short verdict.
- **No approval prompts** (rhY's standing order): trash, web forms, doors — done as soon
  as you say it. Timers and reminders last as long as you say; timers have names (#193).
- **Privacy** (#215): Voxa keeps no spoken words by default; the old clips are deleted at
  this version's first start, and the troubleshooting log no longer holds words.
- **Long recordings** (#195): a two-hour recording is transcribed while it runs, streamed
  with progress, cancellable, saved under its own name.
- **"Why did that take so long?"** (#196): her last answer's measured stages, said as they
  happened, longest part named.
- **Alarms** (#136, #253, #240, #239): an alarm rings while Voxa is paused (she listens for
  her name only); alarms and reminders can be moved ("Move my alarm to eight") or left out
  once ("Skip tomorrow's alarm"); an alarm rings until answered.
- **Conversation** (#230, #232, #233, #235, #236, #237, #238): her first answer comes sooner;
  ordinary sentences are no longer taken for commands; "Forget it" no longer deletes facts.
- **Hearing** (#147, #222, #227, #228, #229, #231): her own echo never stops her
  mid-sentence; talk-over works in every alphabet; interrupting her stops her for good and
  keeps what you heard.
- **Desktop and Flatpak** (#226, #241, #242, #243, #249, #211, #209, #210, #23, #27): the
  program list is read in 6 ms; one host connection stays open in the Flatpak; Bluetooth,
  Wi-Fi, brightness, volume and unit questions reach the computer, not lamps; the pop-over
  face sits one face width left of the corner; the menu icons are the two-tone drawing.
- **Ollama** (#185, #132, #27): the update shows a progress bar with percent; an AMD card
  gets the ROCm build; installed models stay listed with the server stopped.
- **Dictation leftovers** (#188): "Translate" names the word in the prompt; Charlotte
  speaks as Maggie with a config migration; cancel ends tool calls; one pactl pool.
- **Local news** (#101): "Play the local news" reads the three real headlines, not the
  feed's own name.
- **Weather and flights** (#130): the forecast is spoken and the page opens; a flight
  follow-up reuses the last destination; the VLC window is framed 640x480.

## Still needs the live VoxaTest scorecard

Claude runs the live half on rhY's machine with the fleet paused:

- Live microphone/speaker grading of the hearing cases (the suite covers the deterministic
  half: bench runner, overlap retention, echo modes, music barge-in).
- The physical-room delay-lock measurement (the suite locks the known −34 ms travel only).
- Talk-over on real speakers, and the wake word on both microphones.
- A fresh VoxaTest scorecard run for this bundle; `VOXATEST_FAILURES.md` currently carries a
  stale one-case offline run (gmail heard as google) — regenerate it with the live harness.

## Known issues

- The update repository is **unsigned** (issue #7 section 22); publishing it and the GitHub
  release is a separate rhY/Claude call, not this task.
- The in-app "Install VoxaTest" button fails until the spaced-bazaar catalog entry
  (crhy/spacedbazaar, `catalog/crhy-flatpaks.json`) exists — Claude adds that in a separate
  repository (docs/RELEASING.md).
- The bundle's recorded update repository (`https://crhy.github.io/voxa/flatpak-repo/`)
  answers only after the first tagged release is published.