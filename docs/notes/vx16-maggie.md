# vx16 research: a designed, fully local voice for Maggie (2026-12-04)

Maggie must be **designed from text**, never cloned from a real person: no Microsoft, no network at
runtime, and no identifiable speaker's audio ever enters a model. Aoife keeps edge-tts
(en-IE-EmilyNeural) until rhY decides otherwise; the Emily lines synthesized below are ONLY for
rhY's listening comparison and are never model input.

## Voice-design models (text description -> brand-new speaker)

| Model | Licence (code + weights) | Size | CPU/GPU | Notes |
| --- | --- | --- | --- | --- |
| **Parler-TTS Mini v1** (https://huggingface.co/parler-tts/parler-tts-mini-v1, https://github.com/huggingface/parler-tts) | Apache-2.0 both | 0.9B params, F32, single 3.5 GB safetensors + tokenizer | runs on CPU (card optional); CPU generation is minutes per 15 s clip, fine for one-off design | trained on MLS-eng + LibriTTS-R (45K h); a text *description* conditions gender/pitch/rate/noise ("a female speaker with a moderate pitch... very close up"); outputs **24 kHz mono**; no watermark; whole training set (Data-Speech) is open |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign (https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | Apache-2.0 | 1.7B + 12 Hz tokenizer, multi-GB | CPU possible but the 1.7B LLM + speech tokenizer is heavy on CPU | the Qwen3-TTS family's own voice-design checkpoint; heavier than Parler on CPU and its 12 Hz stream needs the Qwen tokenizer to decode; accent control less documented |

## Zero-shot clone runtimes (designed clip -> Maggie speaks any text)

| Runtime | Licence (code + weights) | Size | CPU/GPU | Notes |
| --- | --- | --- | --- | --- |
| **Chatterbox** (https://huggingface.co/ResembleAI/chatterbox, https://github.com/resemble-ai/chatterbox) | **MIT** both | 0.5B; English set = s3gen 1.06 GB + t3_cfg 2.13 GB + ve 5.7 MB | `ChatterboxTTS.from_pretrained(device="cpu" or "cuda")`; English model is a good CPU citizen, though seconds-per-sentence slower than GPU | zero-shot: `generate(text, audio_prompt_path=clip.wav)`; 0.5M h data; the Multilingual build covers 23 languages (no Irish English pack — the accent travels with the reference clip); **built-in Perth neural watermark** (imperceptible, survives MP3; MIT still allows commercial redistribution of the audio) |
| Coqui XTTS-v2 | code MIT, **weights Coqui Public Model License (non-commercial)** | ~1.9 GB | CPU ok | rejected: model licence restricts use, blurring "commercial redistribution of generated audio" |
| F5-TTS (https://github.com/SWivid/F5-TTS) | code MIT, weights CC-BY-NC | ~1.2 GB | CPU ok | rejected: non-commercial checkpoints |
| OpenVoice v2 (https://github.com/myshell-ai/OpenVoice) | MIT both | ~1 GB | CPU ok | 16 kHz output and weaker prosody than Chatterbox; kept as fallback idea |

## Irish-English accent

Neither model is trained on Irish English: Parler's data (MLS-eng, LibriTTS-R) is US/UK audiobook;
Chatterbox's 23-language set has no Irish-English pack. Chatterbox is an accent-cloner, so the
Dublin accent can only be as good as the designed reference clip — and that clip is only ever as
Irish as Parler's description control makes it (its "accent" lever is weak; candidates are graded
by ear in the samples). If none sounds Irish enough, the fix is a better design model (vx17), not a
real recording: feeding Emily, or any real speaker, to any model is out of the question.

## Watermarking

Parler-TTS: none (clean 24 kHz WAV). Chatterbox: outputs carry Resemble's Perth watermark by
default; it is inaudible and does not restrict redistribution (MIT), and the runtime can run with
the watermark step disabled (`--no-watermark` in voice_server.py) so Voxa's speech chain hears
exactly what it plays.

## Speed (published / measured)

- Published: Chatterbox targets sub-200 ms latency on server GPUs (Resemble's model card); no
  official CPU figure.
- Measured on this machine (Strata owns both GPUs, so the runtime ran `--device cpu`; load
  average ~7 while Strata served), the shipped Maggie clip through `voice_server.py` over HTTP,
  six sentences, 2026-12-04 (`tools/maggie_benchmark.py`, raw record `/media/rhy/data/voxa-voice/benchmark.json`):
  - time to first audio of a sentence: **18.7 s** (per-sentence 15.3-20.6 s)
  - real-time factor (synth seconds / audio seconds): **2.81** (38.8 s of audio in 109.1 s)
  - the same model driven directly (no HTTP, per candidate, `samples/MEASURED.json`): RTF 2.64-3.22,
    first-audio 13.6-26.3 s; model load once at startup: 14.3 s on this CPU.
  - GPU estimate: published sub-200 ms first audio on server GPUs; on a consumer card with >= 4 GB
    free (the auto-select floor) expect roughly an order of magnitude faster than this CPU. Not
    benchmarked here — Strata owns both cards and the task forbids touching it.
- Parler-TTS-mini CPU design runs: all eight 10-20 s candidates in about **23 minutes**
  (about 3 minutes per candidate, same contended CPU); model load ~2 min once.

## Decision

- **Design model: Parler-TTS Mini v1.** Apache-2.0 end to end, conditions on a plain text
  description (exactly what "design, don't clone" needs), emits 24 kHz mono which the task wants,
  is small enough to run on CPU for the one-off clip generation, and adds no watermark to the
  designed clips that become Maggie's reference.
- **Runtime: Chatterbox (English model, MIT).** Zero-shot cloning from `audio_prompt_path` is the
  designed-clip -> Maggie pipeline; MIT code AND weights keep generated audio redistributable;
  `device="cpu"` and `device="cuda"` are both first-class, so the runtime picks cuda when a card
  has >= 4 GB free and falls back to cpu (this task ran cpu only — Strata holds both cards).
- Qwen3-TTS-VoiceDesign is the documented alternative if Parler's Dublin attempt is too weak;
  XTTS and F5-TTS are ruled out by their non-commercial weight licences.
