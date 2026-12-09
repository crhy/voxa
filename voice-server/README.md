# Voxa Maggie voice server

Voxa's designed, fully local voice (vx16). Chatterbox (MIT) speaks from a reference
clip that was DESIGNED from text by Parler-TTS (Apache-2.0) — never cloned from a
real person, never Microsoft, no network at runtime. Research and decisions:
`docs/notes/vx16-maggie.md`.

## Layout

| File | Purpose |
| --- | --- |
| `voice_server.py` | HTTP server on 127.0.0.1: POST /synthesize {"text","voice"} -> WAV, GET /health |
| `run-voice-server.sh` | Starts it with the bundle's venv and weights (like run-face-server.sh) |
| `voices/maggie.wav` | The designed reference clip Voxa uses until rhY picks a winner (candidate 1) |
| `voices/maggie.json` | Provenance: model, revision, description, prompt, seeds, licences |
| `voices/DESCRIPTIONS.md` | One design description per Voxa character (vx17 feeds them to the design tool) |

## Device choice

`--device auto` picks cuda when any card has >= 4 GB free, otherwise cpu. This task
ran on the CPU because Strata serves both cards; the numbers are in the doc. The
server never stops or restarts Strata — it only shares the machine.

## Watermark

Chatterbox stamps its inaudible Perth watermark by default; `--no-watermark` turns
it off so Voxa's hearing chain hears exactly what it plays. (Installing: perth needs
`pkg_resources`, so the bundle venv keeps `setuptools<81`.)

## Install / start

`voxa/voiceinstall.py` fetches the signed release bundle into
`~/.local/share/voxa/voice-server` (weights + venv stay out of the Flatpak). Selecting
**Maggie** in Preferences starts `run-voice-server.sh` once (`voice_server_command()`
in `voxa/window.py`); if the server is down, speech falls back to Edge TTS and then
eSpeak NG exactly like any other voice.
