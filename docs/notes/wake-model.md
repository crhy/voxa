# Wake model: openWakeWord-style pipeline for "Voxa" (issue #136)

A reproducible training pipeline lives in `tools/wakeword/` (features, model, synthesis, dataset,
train, eval). It synthesises positives and adversarial negatives with Piper (12 speakers) and
eSpeak NG (the bench engine), augments with the bench's own noise/music generators and synthetic
room responses, trains a small CNN on CPU, exports a single-file ONNX, and evaluates recall on
held-out speakers plus false wakes per hour on two continuous streams: the bench's own non-addressed
mic audio, and a Piper adversarial stream of near-misses ("vodka", "Roxa", "boxer", "voks paused").

## Architecture

- Features: 16 kHz, 1.0 s window, 512-pt FFT, 160-hop, 64 log-mels (Slaney, 50 Hz–8 kHz), RMS
  normalised to 0.3. 97 frames per window.
- Model (`tools/wakeword/model.py`): conv 48/96/128 (k=5) + BatchNorm + ReLU, two max-pools,
  flatten (128×24 = 3072) → fc 128 → 1. 494 129 params, ONNX 1 987 834 bytes (< 5 MB gate).
- Training: CPU only (`torch.set_num_threads(16)`), 120 epochs, early-stop bookkeeping on val
  recall then val FPR. ~5 min per run.
- Inference: ONNX Runtime, 1 thread, 0.25 s hop. Measured `cpu_core_share` ≈ 0.03 (3 % of one
  core) on the 2 h bench stream — well under the < 1 core gate.

## Data

- Positives: Piper "Voxa" forms (bare name, polite form, sentence-openers) across 12 training
  speakers × 3 speeds, plus a dedicated bare-name pool placed at the window start (the position a
  wake word takes in a live stream), plus eSpeak NG renders of the same forms (the bench engine)
  at three rates. 970 positive clips → 4 850 augmented windows.
- Negatives: Piper adversarial near-misses and the misheard shapes from `voxa/pausewords.py`
  (box/fox/vox/voks + pause/paws/pours/paused/pass), ordinary sentences, continuous stream-context
  windows cut from consecutive confusable pairs, and 1.0 s cuts of the bench's 446 non-addressed
  mic clips. eSpeak NG renders of the bench's own sentences (the echo voice) as negatives.
- Held out: kathleen and joe (never seen in training) for recall; the bench stream for fwhr.
- Sources, licences and sha256 pins: `tools/wakeword/SOURCES.md`.

## Results (threshold 0.5, 2 h bench stream, 1 h adversarial stream)

| version | change | heldout recall | espeak recall | bench fwhr | adversarial fwhr | ONNX |
|---|---|---|---|---|---|---|
| v5 | 8 voices, single words + stream context | 0.750 | 0.80 | 208/hr | 100/hr | 789 KB |
| v6 | 12 voices, bench-stream pairs, espeak rates | 0.858 | 1.00 | 22.5/hr | 189/hr | 789 KB |
| v7 | 64 mels, bigger net (494 k), bare-name pool | 0.892 | 1.00 | 10.5/hr | 88/hr | 1.99 MB |
| v8 | + eSpeak negatives (whole pool, 2 voices) | 0.767 | 1.00 | 20.0/hr | 38/hr | 1.99 MB |

v9 (targeted eSpeak negatives: bench texts, echo voice only): see below.

## What the bench stream actually does

The false wakes are not random. On the v7 model, 21 wakes in 2 h, almost all on eSpeak NG reading
the bench's own templates: "The timer is paused, and I will tell you when it changes.", "The player
is closed…", "The library opens at nine in the morning.", plus LibriVox sentences ("She poured into
the dish…", "Oh, sir, don't mention it," said Mrs. Poison."). "Voxa" (/vɑksə/) rhymes with
"paused" (/pɔːzd/), "closed" (/kloʊzd/), "opens" (/ˈoʊpənz/) — the bench is full of them, in the
same engine the model uses as its positive anchor. Single isolated confusable words read 0.000;
in a continuous stream "roxa", "voxo", "boxer" fire at p > 0.9 (v4 finding), which is why stream-
context negatives exist.

## Gate status

- ONNX < 5 MB: met (1.99 MB). CPU < 1 core: met (0.03).
- Heldout recall ≥ 0.98: not met (best 0.892, v7). The bare "Voxa" on unseen speakers is the
  weak point (joe scored 0.0 at every speed in v6); sentence forms score 1.0.
- Bench fwhr < 0.1/hr: not met (best 10.5/hr, v7). The threshold sweep is flat — even at 0.9 the
  bench sits at 11.5/hr while recall falls to 0.68. A 1 s-window CNN on a rhyming wake word
  evaluated against a bench of eSpeak reading that rhyme cannot reach 0.1/hr with this data.

The model is placed under `models/wakeword/voxa.onnx` as the best available wake candidate; the
text path in `voxa/` remains the authority for addressing, and the wake model is a pre-filter, not
the decider.