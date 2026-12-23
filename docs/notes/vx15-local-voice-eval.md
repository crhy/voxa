# vx15: local voices (Kokoro, Piper) measured against edge-tts, on this CPU

rhY speaks Aoife with edge-tts `en-IE-EmilyNeural` at rate 230 (network: measured 0.50-0.87 s to
first audio) and falls back to eSpeak NG when the network is down. This task measured the closest
LOCAL voices - Kokoro-82M and Piper - on CPU only, so Voxa can speak without the network and
without a voice GPU. Nothing here changes `voxa/speech.py`; integration is a follow-up.

**Target setup (rhY 2026-12-04):** most users run no Strata: one GPU free for Voxa (small brain +
Whisper on it), big brain in the cloud. Judge for THAT first. rhY's Strata box (both GPUs taken,
Whisper + small brain + this bench all on the CPU) is the secondary case and must still work.

## What was measured

`tools/voice_bench.py` runs the 12 reply sentences in `tests/data/vx15_sentences.txt` (short, long,
numbers, names) through each engine, each in its own subprocess (peak RSS = that child's
`getrusage`; model load timed separately and never inside the per-sentence numbers):

| engine | voice | settings | model |
| --- | --- | --- | --- |
| edge-tts 7.4.2 | en-IE-EmilyNeural | rate `+21%` (= Voxa rate 230, `speech.py` mapping), WordBoundary | network |
| kokoro-onnx 0.6.1, fp32 ONNX | bf_emma, bf_isabella, bf_alice, bf_lily (en-gb), af_heart (en-us) | speed 1.2 (~ +20%, matching Emily's rate) | 311 MB, onnx-community export, reused from the vx16b cache |
| piper-tts 1.9.0 | en-GB-cori-high (the best en_GB female voice) | length_scale 1/1.2 | 109 MB onnx |

Machine: Ryzen 7 7800X3D (8 cores), no GPU, 2026-12-04. `idle` = only the bench process (the
proxy for the typical user: TTS on an otherwise free CPU). `load` = a load generator keeps 4 more
cores busy while measuring, approximating rhY's Strata box (Whisper + the small brain on the CPU;
`loadavg` was 6.6 idle and 11.4 under load, Strata serving this session included). Raw rows:
`/media/rhy/data/voxa-tts-eval/bench-results.tsv` (per-sentence medians; RTF = synthesis seconds /
audio seconds; the edge row's RTF is download-bound, not synthesis).

| mode | engine | voice | model load s | first-audio med s | total med s | RTF | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| idle | edge | emily (+21%) | - | 0.498 | 0.707 | 0.171 | 41 |
| idle | kokoro | bf_emma | 0.47 | 0.641 | 0.641 | 0.205 | 629 |
| idle | kokoro | bf_isabella | 0.48 | 0.624 | 0.624 | 0.187 | 628 |
| idle | kokoro | bf_alice | 0.47 | 0.716 | 0.716 | 0.193 | 638 |
| idle | kokoro | bf_lily | 0.49 | 0.607 | 0.607 | 0.188 | 629 |
| idle | kokoro | af_heart | 0.47 | 0.602 | 0.602 | 0.182 | 630 |
| idle | piper | en_GB-cori-high | 0.29 | 0.329 | 0.329 | 0.106 | 363 |
| load | edge | emily (+21%) | - | 0.520 | 0.718 | 0.384 | 40 |
| load | kokoro | bf_emma | 0.50 | 0.984 | 0.984 | 0.327 | 631 |
| load | kokoro | bf_isabella | 0.49 | 1.044 | 1.044 | 0.316 | 629 |
| load | kokoro | bf_alice | 0.50 | 1.234 | 1.234 | 0.334 | 633 |
| load | kokoro | bf_lily | 0.50 | 1.133 | 1.133 | 0.340 | 630 |
| load | kokoro | af_heart | 0.76 | 1.199 | 1.199 | 0.327 | 635 |
| load | piper | en_GB-cori-high | 0.32 | 0.566 | 0.566 | 0.164 | 366 |

Both locals stay far under RTF 1.0 everywhere, so synthesis never trails playback even with four
foreign cores busy: on a typical user's CPU-free machine every local is 3-5x faster than real
time; on rhY's loaded box it is still 3-6x faster. First-audio for a single sentence equals the
total (piper yields one chunk per sentence, and kokoro's `create_stream` delivered one chunk per
sentence in these 12; it splits only longer text at clause boundaries), so for multi-sentence
replies both engines hand back the first sentence early.

Listen: one WAV per engine and voice for the same first two sentences, plus Emily for reference,
in `/media/rhy/data/voxa-tts-eval/samples/` (`edge-en-IE-EmilyNeural-s1.wav`, `kokoro-<voice>-s1.wav`,
`piper-en_GB-cori-high-s1.wav`, `-s2` likewise).

## Licences (checked 2026-12-04)

| piece | licence |
| --- | --- |
| Kokoro-82M model + code (hexgrad) | Apache-2.0 |
| Kokoro ONNX export (onnx-community) | Apache-2.0 |
| kokoro-onnx runtime (thewh1teagle) | MIT (PyPI metadata also names an LGPL-3.0 espeak-ng loader dependency; Voxa already ships GPL-3 eSpeak NG) |
| piper-tts 1.9.0 on PyPI | **GPL-3.0** - this is the maintained piper1-gpl line; the PyPI name `piper-tts` moved to it |
| piper-tts 1.2.0 (older) | MIT, but its `piper-phonemize` dependency ships no manylinux wheel for Python 3.12 (macOS only), so it does not install on this box |
| piper voice en-GB-cori | MODEL_CARD: trained from LibriVox (public domain) recordings, ~24 h, single UK female speaker |
| Emily (en-IE-EmilyNeural) | Microsoft voice; network-only, never cloned or imitated (task tenet) |

Voxa was MIT when this was written (rhY License 1.0 since #224). A GPL-3.0 runtime (piper1-gpl) is a licensing decision for rhY, not a technical one;
Kokoro is clean end-to-end. That, plus the numbers below, drives the recommendation.

## Recommendation (integration is a follow-up; no speech code changed here)

- **Primary local voice: Kokoro `bf_emma`** (British English female, the nearest family to Aoife's
  Irish-English Emily). Apache-2.0 end to end. Idle: first-audio 0.64 s, RTF 0.205, 629 MB; under
  rhY's 4-core load: 0.98 s / 0.327 / 631 MB. bf_isabella/bf_lily measure the same and are in the
  samples for rhY's ear; the vx16b Maggie work already blends exactly these embeddings, so the
  server plumbing exists.
- **Fallback local voice: Piper `en-GB-cori-high`.** The fastest and smallest measured voice
  (first-audio 0.33 s idle / 0.57 s loaded, RTF 0.11/0.16, 363 MB) - the right shape for the
  offline-fallback slot on weak machines. GPL-3.0 runtime (above) is the one thing to decide;
  voice data is public-domain-derived. Short robotic prosody (2.2 s of padding on "Yes, that's
  done.") is expected of a fallback.
- eSpeak NG stays the last-resort offline voice; edge-tts Emily stays the network default. None
  of the four measured locals beats Emily's naturalness - they beat eSpeak NG, which is what the
  "sudden voice switch" rhY heard actually was.

## Voice cloning for an Irish accent (research only - nothing downloaded or run)

To give Aoife a real Irish accent from a reference recording (licensed, consented - never Emily,
never Microsoft audio):

| option | licence | runs where | notes |
| --- | --- | --- | --- |
| Chatterbox (ResembleAI) | MIT code + weights | CPU ok (vx16b measured 18.7 s first-audio, RTF 2.8 on this contended CPU), seconds on any free consumer GPU (>= 4 GB) | zero-shot `generate(text, audio_prompt_path=clip.wav)`; 23-language build, no Irish pack - the accent travels with the reference clip; built-in Perth watermark (can be off) |
| OpenVoice v2 (myshell) | MIT code + weights | CPU ok | ~1 GB, 16 kHz output, weaker prosody; fallback idea |
| Coqui XTTS-v2 | code MIT, weights CPML (non-commercial) | CPU ok | rejected: model licence |
| F5-TTS | code MIT, weights CC-BY-NC | CPU ok | rejected: non-commercial checkpoints |
| Parler-TTS-mini (vx16 design path) | Apache-2.0 | CPU (minutes per clip) | designs a voice from a text description, no reference clip at all; accent control is weak |

For a typical user's free GPU, Chatterbox is the practical Irish-accent path (sub-second on GPU);
on rhY's GPU-full box it is not a fallback - keep Kokoro/Piper for that case.

## Caveats

- Measured while Strata served this fleet session (idle loadavg 6.6), so the idle numbers are a
  pessimistic proxy for a typical user's free CPU; the load numbers are rhY's box. Re-run
  `tools/voice_bench.py` any time - it is deterministic.
- Kokoro ran fp32 (the vx16b cache, 311 MB); the int8 export would roughly halve the RSS. Not
  fetched: new downloads stayed at ~220 MB (piper voice + wheels), well under the 1 GB budget.
- Kokoro voices come from `voices_merged.npz` (vx16b); the bench loads the same ONNX model the
  voice server already runs.
