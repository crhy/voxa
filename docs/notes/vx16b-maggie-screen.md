# vx16b — screening Maggie's voice before rhY hears it

Task: `tasks/vx16b-voxa-maggie-voice-that-works.md`. vx16 made Maggie by
designing a Parler clip and cloning it with Chatterbox; rhY hated the result and
there was no way to stop the loop. This task adds an automatic screen
(`tools/voice_screen.py`) that every candidate must pass before anyone listens,
and three new ways to make a voice (A: Qwen3-TTS VoiceDesign, B: Parler-TTS
Large clip + Chatterbox runtime, C: Kokoro-82M voice blends).

## The screen (measures the 3-sentence sample, not the clip)

Fixed thresholds, pinned in `tests/test_vx16b_voice_screen.py`:

| check | threshold | tool |
| --- | --- | --- |
| F0 median | 165–255 Hz (adult-female) | parselmouth Praat |
| F0 variability (std) | ranked, not thresholded | parselmouth |
| WER vs intended text | <= 5% | faster-whisper large-v3-turbo |
| language | `en`, prob >= 0.9 | faster-whisper |
| clipping | no 3+ consecutive samples >= 0.999 FS | numpy |
| internal silence | <= 0.7 s largest gap | energy gate |
| loadness | -24..-14 LUFS | pyloudnorm |

faster-whisper's own WAV loader is broken on this box (av 19.0.2), so the
screen decodes WAVs itself and resamples with `scipy.signal.resample_poly`.
UTMOS/DNSMOS are not available offline here; intelligibility (WER) and the
physical checks cover what they would have.

## Step 0: the old Maggie fails (repro before anything else)

The eight vx16 samples (`samples/rejected-v1/`, moved out of the way) all fail:
F0 medians 117–151 Hz — a man's voice, exactly what rhY heard — plus two with
garbled intelligibility (WER 40.8% and 18.4%) and five with internal silences
0.77–0.94 s. Per-clip reports: `samples/rejected-v1/screen-v1/`.

## The candidates (12) and their screens

WER/F0 from `samples/screen-cand/*.json`; RTF/TTFA measured while generating.

| candidate | method | F0 med/std Hz | WER | LUFS | RTF | TTFA s | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro-8 lily+emma | C: Kokoro blend | 184.7/47.1 | 0.0% | -17.2 | 0.20 | 0.63 | **pass, rank 1** |
| qwen3-tts voicedesign | A: Qwen design | 184.1/38.2 | 0.0% | -15.8 | 11.03 | 76.9 | pass, rank 2 |
| kokoro-1 emma+heart | C: Kokoro blend | 185.9/37.0 | 0.0% | -18.5 | 0.21 | 0.67 | pass, rank 3 |
| kokoro-7 nicole+heart | C | 169.6/54.5 | 2.0% | -18.2 | 0.20 | 0.79 | pass |
| kokoro-6 sarah+heart+emma+alice | C | 193.5/47.4 | 2.0% | -19.8 | 0.21 | 0.70 | pass |
| kokoro-2 isabella+alice | C | 213.8/45.9 | 2.0% | -17.9 | 0.19 | 0.70 | pass |
| kokoro-3 emma+isabella+lily | C | 191.6/45.0 | 2.0% | -17.3 | 0.21 | 0.78 | pass |
| kokoro-5 heart+emma | C | 191.9/42.8 | 2.0% | -19.5 | 0.21 | 0.64 | pass |
| kokoro-4 heart+alice+lily+emma | C | 191.2/49.8 | 4.1% | -18.3 | 0.20 | 0.71 | pass |
| parler-1 (large v1 -> Chatterbox) | B | 184.4/63.2 | 8.2% | -17.9 | 3.13 | 19.6 | FAIL: WER |
| parler-1b (same clip, no 20 s trim) | B | 196.1/62.4 | 18.4% | -17.4 | 3.38 | 16.4 | FAIL: WER |
| parler-2 (second design) | B | 145.5/86.4 | 14.3% | -19.0 | 5.30 | 30.2 | FAIL: F0 + WER |

Method B reproduces rhY's complaint: the Parler-Large clips sound fine but
Chatterbox's clone of them slurs (8–18% of words wrong) and the second design
dropped to a 145 Hz voice. Method A speaks clearly but costs 77 s to make one
20 s reply on CPU — far too slow for a live conversation; its licence is
Apache-2.0 (model card `license:apache-2.0`, verified) so it stays available as
an offline/pre-recorded option. Method C (weighted mean of Kokoro female style
embeddings — no reference audio enters any model) is clean and real-time, so it
ships.

Ranking (`tools/maggie_rank.py`: WER ascending, then F0 std descending; fails
excluded) and assembled picks: `samples/maggie-v2-<rank>-<method>.wav`.
Top three runtimes: rank 1 and 3 share the server's Kokoro engine (measured
below); rank 2 is Qwen, measured above (not server-hostable at these speeds —
flagged in its provenance).

## The winner ships as Maggie

`voice-server/voices/maggie.json` now selects the kokoro engine: blend
`bf_lily 0.5 + bf_emma 0.5` (British female embeddings; no clip), the sample
`maggie.wav` (12.8 s render, 24 kHz mono) carries the screen result, and
`voice_server.py` serves it through `KokoroEngine` while Chatterbox remains
available for any clip voice.

Through the server exactly as the app hits it (`tools/maggie_benchmark.py`):
first audio 1.23 s (cold) then 0.60–0.95 s, RTF 0.24 over six sentences —
live-capable, where the vx16 Chatterbox path was ~3x off-line on CPU.

Kokoro runtime assets deploy beside the bundle
(`models/kokoro/model.onnx` + merged embeddings, `run-voice-server.sh` exports
`VOXA_KOKORO_MODEL`/`VOXA_KOKORO_VOICES`); everything stays off the root disk.
