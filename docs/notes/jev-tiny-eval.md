# Qwen-Audio-3.1-Jev-Tiny vs Voxa's end-of-turn and speech detectors (vj01)

Bench task: could Qwen's new "audio decision" model replace Voxa's Smart Turn
v3.1 end-of-turn classifier and/or Silero VAD? No product code was changed;
everything below is measurement. Fixtures: `tests/fixtures/turn_end/`
(41 clips) and `tests/fixtures/speech_activity/` (40 clips); tools:
`tools/turn_end_ab.py`, `tools/speech_activity_ab.py`, raw JSON in
`.voxa-bench/out/`.

## 1. What the model actually is (verified 2026-12-03)

Sources: <https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny>,
<https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev>, the SDK repo
<https://github.com/QwenAudio/Qwen-Audio-Jev> (qwen-audio-jev 0.1.0) and the
tech report arxiv:2610.21614.

- Family: **Qwen-Audio-3.1-Jev** = audio encoder (~636M) + Qwen3.5-35B-A3B MoE
  backbone (~35B total, ~3B active per token), **Qwen-Audio-3.1-Jev-Tiny** =
  audio encoder (~160M) + Qwen3.5-0.8B dense.
- Interfaces (official names): **Choice** (2-64 candidates -> option +
  probabilities), **Noul** (NOT "true/false": a proposition probability 0-1),
  **Score** (2-10 ordered levels -> expected level index). One decision
  forward pass each; no text generation, AR head removed in both releases.
- Input: mono 16 kHz. Streaming (Tiny only): one decision per 2560 samples
  (160 ms); the card states the 160 ms is the audio step, **not** measured
  wall-clock latency, and the reference session "recomputes the causal prefix
  and does not guarantee real-time latency".
- Setup: reference env Linux, Python 3.10-3.12, transformers 5.3.0, CUDA
  torch; the SDK's HF worker hard-requires exactly one visible CUDA GPU. We
  ran the documented direct-forwards path (`JevForAudioDecision` +
  `JevProcessor`) on **CPU bf16, 1 thread** instead; the SDK GPU path was not
  used (see limitations).
- Weights **CC BY-NC-SA 4.0** (non-commercial!), SDK code MIT, third-party
  encoders under Megatron-runtime licences.

Claims from rhY's post (2026-12-03) checked against the cards and
`docs/benchmarks.md`:

| claim | verdict |
|---|---|
| 35B total / ~3B active, 69.7 GB | confirmed (file list sums to 69.7 GB) |
| Tiny ~900M params, 1.88 GB BF16 | confirmed (926.9M params measured; 1.85 GB shard) |
| one forward pass, no token generation | confirmed (decision heads, no AR head) |
| Choice / true-false probability / Score | confirmed; the probability interface is named **Noul** |
| turn completion 95.49 / 96.39 % | confirmed; measured on the **Smart Turn v3.2** dataset (Voxa ships v3.1) |
| non-speech sounds 92.41 / 92.69 | confirmed (NonSpeech7k, Choice) |
| acoustic scene 78.24 / 79.16 | confirmed (CochlScene, Choice) |
| instruments 77.20 / 73.44 | confirmed (NSynth, Choice; Tiny beats the 35B here) |
| speech activity 91.30 / 93.70 | confirmed (AMI segment-level, Noul) |
| streaming = 1 decision / 160 ms, interval not latency | confirmed, stated verbatim |
| streaming speech 92.03 % acc, 97.35 % recall | confirmed (AISHELL-4 VAD; also F1 95.67, EER 18.35) |
| licence | not in the post: **CC BY-NC-SA 4.0 - non-commercial** |

## 2. End of turn: fixtures

`tests/fixtures/turn_end/labels.json` (3.5 MB total):

- 10 COMPLETE: the latency bench WAVs (manifest read-aloud questions).
- 10 INCOMPLETE: mid-sentence cuts at a word boundary synthesized with
  espeak-ng en-us (the task's example phrases included), peak-matched, 350 ms
  trailing silence so the probe sees the 250 ms VAD-silence trigger.
- 16 COMPLETE + 21 real clips total: `ds01..ds16` sampled from the **Smart
  Turn v3.2 TEST split** (pipecat-ai, CC-BY-4.0; short, non-filler rows) and
  `st01..st05` from the SDK's five published turn_completion tutorial records
  (same dataset, train split - Smart Turn's own training family).

A control probe (`probe_cut_real.py`) also cut the real WAVs mid-sentence:
Silero-style, both models then call even genuine mid-sentence cuts "finished"
at 0.8-0.95 s - a 1 s command fragment looks finished. Read the espeak column
with that caveat: robotic TTS confuses both classifiers in both directions.

Threshold 0.5, Smart Turn's shipped threshold. 41 clips:

| system | accuracy | false "finished" on incomplete | false "incomplete" on complete | median ms/decision |
|---|---|---|---|---|
| Smart Turn v3.1 (shipped) | **75.6 %** | 35.0 % | 14.3 % | **33.3** |
| Jev-Tiny noul | 68.3 % | 40.0 % | 23.8 % | 925.5 |
| Jev-Tiny choice | 70.7 % | 55.0 % | 4.8 % | 916.2 |

- Jev-Tiny is ~28x slower per decision than the ONNX Smart Turn on the same
  thread, while also being less accurate overall on this mix.
- Honest nuance: on the real-clip subset (ds/st anchors, not the espeak column)
  Jev noul flagged fewer real mid-sentence cuts as finished than Smart Turn did
  (ds01/ds09 vs ds02/ds07/ds09/ds12/st03), i.e. its errors are shaped
  differently, not strictly worse. It then misses some complete clips
  (ds13, ds16, latency 05/06/08/09). The robotic-TTS clips confound both
  models; the 0.8-0.95 s real-cut probe also fools both.

## 4. Speech vs non-speech (tests/fixtures/speech_activity/, 40 clips)

Windows for Silero = the shipped VoiceDetector path; Jev = noul on the full
clip, and streaming (2560-sample window) mean/max over the clip. Threshold
0.5.

| system | accuracy | false "speech" on non-speech | missed speech | median ms/decision |
|---|---|---|---|---|
| **Silero VAD 0.5 (shipped)** | **100 %** | 0 % | 0 % | **5.2** |
| Jev-Tiny noul | 57.5 % | 75 % | 10 % | 838.5 |
| Jev-Tiny streaming mean | 60.0 % | 30 % | 50 % | 4340 (whole clip) |
| Jev-Tiny streaming max | 62.5 % | 70 % | 5 % | 4340 (whole clip) |

- Jev-Tiny calls music (0.85-0.97), tones (0.34-0.91) and room noise
  (0.13-0.79) "spoken words" on this fixture; Silero sits at 0.00-0.08.
- Their published AMI/AISHELL-4 numbers are for *speech-accompanied* real
  recordings; on clean synthetic non-speech like ours, the shipped Silero is
  far ahead on this machine.

## 5. Limitations / not measured

- CPU-only here: reference env, SDK worker and the fleet box (Strata occupies
  GPU0) leave no CUDA torch; GPU latencies are unmeasured, not claimed.
- Streaming reference path (causal-prefix recompute) costs ~4.3 s per clip on
  CPU; the 160 ms figure is the audio step, as the card itself says.
- Fixtures mix real (v3.2 test split, latency WAVs) and synthetic (espeak-ng,
  generated tones/music) audio; synthetic clips confound both models.
- Jev-Tiny noul missed battery-question speech at 0.322 - a trained threshold
  below 0.5 might change the tradeoff; nothing in the cards suggests a
  threshold sweep, and streaming means a sweep does not fix false music.

## 6. Gate check and verdict

Task ADOPT gate: higher accuracy AND false-finished no worse than Smart Turn
AND <100 ms per decision on this machine. None of the three holds for
end-of-turn (68.3 % < 75.6 %, 40 % >= 35 %, 925 ms >> 100 ms), and the
speech-activity job is lost 100 % vs 57.5 %.

**VERDICT: SKIP.** Jev-Tiny cannot replace Smart Turn v3.1 or Silero VAD in
Voxa: same-or-worse accuracy on both jobs, ~28x-160x the per-decision CPU cost,
and the weights are **CC BY-NC-SA 4.0 (non-commercial)** so they cannot be
shipped in the open-source repo anyway. TRY-35B-LATER is not worth the GPU
budget either: the 35B model is 69.7 GB, slower, and carries the same licence;
its only edge would be the streaming 160 ms cadence, which is an update
interval, not a low latency, and is Tiny-only regardless. Keep Smart Turn v3.1
+ Silero.
