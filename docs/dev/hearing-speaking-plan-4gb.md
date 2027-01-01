# Voxa on a 4 GB laptop: hearing and speaking plan (after 0.1.15)

Goal (rhY, 2026-12-31): flawless on a laptop with a 4 GB graphics card, using
small models for her voice and her reasoning. This plan names her measured
weaknesses, what open-source work we can take to fix each, the budget it must
fit, and the gate that proves it.

## What she runs today (0.1.15)

| Part | Today | Where it runs |
|---|---|---|
| Wake word | no wake model: faster-whisper transcribes everything and `conversation.strip_wake_word` looks for "Voxa" in the text (with fuzzy spellings) | GPU or CPU, all the time |
| Speech to text | faster-whisper `base` | GPU (CUDA) or CPU |
| Voice activity | Silero VAD | CPU |
| End of turn | Pipecat smart-turn v3 (`voxa/endpoint.py`) | CPU (ONNX) |
| Echo removal | DTLN by default (`echo_mode="dtln"`); WebRTC AEC3, Speex and her own NLMS also on the bench | CPU |
| Voice | Kokoro-82M "Maggie", in-process ONNX inside the Flatpak; eSpeak NG as fallback | CPU |
| Brain | `spaced:0.8b-facts` on llama.cpp (Ollama optional) | GPU when it fits, else CPU |

## Her weaknesses, measured

1. **Her name is misheard.** There is no wake model: if Whisper `base` writes
   "Box of paws", she never hears "Voxa, pause". In the logs from 11-24 to
   12-11, 17 requests had no window, most of them misheard names. Transcribing
   everything to find one word also costs CPU or GPU all the time.
2. **Talking over her is understood badly.** On her own hearing bench (480
   clips) the word-error penalty while she speaks is 98.6 points with DTLN (the
   default) and 84.2 with WebRTC AEC3; with no canceller it is 54.5, because the
   cancellers also eat the user's voice (`docs/hearing/frontier.md`).
3. **She pauses mid-sentence** (#147) and **her first answer comes late on
   slow machines** (#148): sentences are synthesised whole, and on CPU the
   0.8B brain plus Whisper plus Kokoro compete for the same cores.
4. **Dictation is stuck on Whisper `base`** on a GPU laptop (#188): the small
   model would fit but is not picked.
5. **Desktop stalls** (#134): a 0.7 s block caught by the watchdog, cause not
   named yet.

## The 4 GB budget

| Part | Budget | Notes |
|---|---|---|
| Brain | 2.5 GB | a 4B model at Q4 with a 4K context, or a 2B at Q8 |
| Speech to text | 0.6 GB | Whisper `small` int8 (0.97 GB in fp16) or a streaming model |
| Wake word | 0 GB | CPU, under 1 % of a core |
| Voice | 0 GB | Kokoro on CPU (already) |
| Desktop and headroom | 0.9 GB | compositor, browser video, Voxa's face |

## What to take, part by part

| # | Fix | Take from | License | Size | Gate that proves it |
|---|---|---|---|---|---|
| 1 | A real wake model for "Voxa": a tiny always-on detector, so Whisper only runs after her name | [openWakeWord](https://github.com/dscripka/openWakeWord) (custom words trained from Piper TTS clips), or the newer [LiveKit WakeWord](https://github.com/livekit/livekit-wakeword) built on it, which reports far fewer false wakes | Apache 2.0 | a few MB, CPU | wake recall ≥ 98 % and under 1 false wake per 10 hours on the bench's non-addressed speech; misheard-name requests in real logs → 0 |
| 2 | Echo: make AEC3 the default where it is available, then attack the double-talk penalty | WebRTC AEC3 (`pywebrtc-audio`, already a dependency) and PipeWire's own `module-echo-cancel`; for talk-over, [DuplexTurn-Nano](https://docs.pipecat.ai/api-reference/server/extensions/duplexturn.md) (echo-proof barge-in, CPU ONNX; community project, verify) | BSD / MIT | < 1 MB / small ONNX | `dt_wer_penalty_pts` below 60 (today 98.6), user recall ≥ 0.95, ERLE median ≥ 25 dB |
| 3 | Speak while thinking: stream the brain's first clause into Kokoro instead of waiting for whole sentences | the design of Kyutai's [Unmute](https://kyutai.org/2025/05/22/unmute.html) (streaming TTS that starts on the first words, semantic end-of-turn) | MIT | none | first audible word p50 ≤ 0.6 s, p90 ≤ 0.9 s on the laptop; zero mid-reply gaps > 300 ms |
| 4 | A faster ear: Whisper `small` int8 on the GPU for the laptop, and a streaming model to try next | [Moonshine v2](https://arxiv.org/pdf/2602.12241) (tiny/small streaming, reported as accurate as models 6x its size); NVIDIA's [Nemotron Speech Streaming](https://arxiv.org/abs/2604.14493v2) is the strongest on-device English model in a 2026 study but needs ~2.5 GB, too much beside the brain | MIT / NVIDIA open | 0.1-0.6 GB | word error on the bench's clean speech at least as good as Whisper `base`, real-time factor ≤ 0.2 |
| 5 | A better small brain for tool calls | Qwen3.5-4B or Gemma 4 E4B at Q4 (both report strong tool calling under 4B; verify on her own route tests), Gemma 4 E2B (1.1 GB) as the floor | Apache 2.0 / Gemma | 1.1-2.5 GB | her intent and tool-call tests unchanged or better; reply p50 within budget on the laptop |
| 6 | Voice candidates for later | Kyutai Pocket TTS (100M, CPU), Qwen3-TTS 0.6B and CosyVoice 3 0.5B (streaming, voice cloning; check CosyVoice's model card terms) | Apache 2.0 | 0.1-0.6 GB | listeners prefer it to Maggie in a blind test; real-time on CPU |

## Order

1. Measure the laptop first (her scorecard from real use after rhY installs
   0.1.15): first audible word p50/p90, wake violations, misheard names, VRAM
   peak, idle CPU.
2. Wake model (#1): the biggest single gain in both accuracy and CPU.
3. Streaming speech (#3) and Whisper `small` on the laptop's GPU (#4, the quick
   half).
4. Echo default and double-talk (#2).
5. Brain trial (#5) and voices (#6).

Every step is judged on her existing hearing bench (`python -m voxa.bench`) and
the scorecard (`tools/voxa_scorecard.py`); a change that does not move its
number did not help.
