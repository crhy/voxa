# HARU-4B evaluation for Voxa (task vh01, issue #106)

Measured 2026-12-07 on rhY's machine. HARU-4B (higurashi-ai) is a local full-duplex speech-to-speech
model: it listens and speaks at the same time, 7.5 Hz (one 133 ms frame in, one out). This note records
what the sources claim, what was measured here, and the fit verdict for Voxa's cascade.

## Sources (exact repositories)

- Official weights: **https://huggingface.co/higurashi-ai/Haru-4B** (Apache-2.0; 5.27B params BF16,
  `model.safetensors` 10,540,113,510 bytes, rev `8d6e83bc`). Model card + technical blog
  https://blog.higurashi.ai/melte/haru4b/ (2026-11-13).
- Community GGUF: **https://huggingface.co/sakasegawa/Haru-4B-GGUF** (Apache-2.0; F16 10.56 GB,
  Q8_0 6.62 GB, Q6_K 5.61 GB, Q5_K 5.05 GB, Q4_K 4.52 GB; SHA-256 of Q8_0 verified
  `c372a527e63ca4251429a48863535b8bca03ebd6f414bbf31f28a9d175349934`). The two HF links cut off in
  rhY's video were these two repos.
- Code: https://github.com/higurashi-ai/Haru (Apache-2.0; PyTorch `haru/`, MLX `haru_mlx/`,
  vLLM-Omni plugin `haru_vllm/`, `haru_llama/` for the 122B only). Inference only - no training code.
- Runtime used here: https://github.com/nyosegawa/speech.cpp v0.12.0 (MIT), Linux x64 Vulkan build.
  The GGUFs run **only** in speech.cpp >= 0.11.0 - llama.cpp, LM Studio and Ollama cannot read them
  (sakasegawa's README, confirmed).
- Related: higurashi-ai/Haru-122B-A10B-Preview (2026-12-03, MoE 122B/10B active, "fine-tuned for
  stability") exists on HF with NVFP4/GGUF; out of scope here. Community issues on the Haru repo
  (Slovak test, French truncation, voice-reference adherence, training-code request) corroborate the
  base model's roughness.

## Licence

Weights and code: **Apache License 2.0** - commercial use and redistribution with Voxa are allowed
(keep the NOTICE/attribution). The audio codec's parameters are Microsoft's VibeVoice acoustic
tokenizer under **MIT** (the GGUF repo ships both licences; the Haru repo has THIRD_PARTY_NOTICES.md).
No field-of-use or non-commercial restriction found. Voice cloning: the card asks to use only voices
you have the right to use - relevant if Voxa ever conditions on rhY's voice.

## Claims: confirmed / not found / contradicted

| Claim | Source | Status |
|---|---|---|
| Official repo higurashi-ai/Haru-4B; code github.com/higurashi-ai/Haru | blog | **confirmed** (both exist, Apache-2.0) |
| Community GGUF under sakasegawa | blog (cut off) | **confirmed**: sakasegawa/Haru-4B-GGUF, speech.cpp-only |
| Native full-duplex 7.5 Hz: 133 ms frames, user audio + model audio + model text summed into one LM position | blog, card | **confirmed** |
| Built on Qwen3.5-4B (32 layers, hidden 2560); speech in -> speech out with a text side channel | card | **confirmed** |
| Codec: VibeVoice acoustic tokenizer, causal, 24 kHz, 3200 samples/latent; continuous 64-d latents, no discrete tokens | blog, card | **confirmed** |
| Single-step audio generation: 4-layer MLP head, MeanFlow, guidance 1.5 | blog, card | **confirmed** |
| ~65 ms end-to-end latency on a MacBook M1 Max (int8), breakdown in blog; +up to 133 ms framing | blog | **confirmed as a claim** (hardware: M1 Max, int8; not reproducible here) |
| GPU serving via vLLM-Omni, ~15 ms/step incl. audio encode/decode on a B300 | blog | **confirmed as a claim** (B300 datacentre GPU) |
| 40M hours real speech pretraining, 13M h separated full-duplex, 60-min conversations, 160+ languages, 9 primary | blog | **confirmed as a claim** (not independently verifiable) |
| 256 B200 GPUs x ~8 days, Megatron-LM | blog | **confirmed as a claim** |
| Character card + 3 s-3 min voice-reference control; ships without voice clips | card | **confirmed** |
| Fine-tune recipe for assistants | blog ("technical report and training code" planned) | **not found** - repo is inference-only; a community issue asks for the training code |
| Turn-taking accuracy numbers | - | **not found** - no numbers published; demo video only |
| Card's own limitation: "not a reliable source of facts, does not follow instructions the way an assistant does, breaks easily" | card | **confirmed by measurement** (below) |
| 4B GGUF needs a fork | sakasegawa README | **confirmed**: speech.cpp fork, not upstream llama.cpp |

## Measurements (this machine)

Setup: speech.cpp 0.12.0 Vulkan on **GPU1 (RTX 3050 OEM)**; Haru-4B **Q8_0** GGUF; card
`--language en --name Haru`; voice reference = the ten espeak fixtures concatenated (20.5 s, one
speaker); seed 42; `--max-seconds 30`. File mode: the reply is written end-to-end, aligned in time
with the input (one output frame per input frame), so "first audio" is measurable on the conversation
timeline. **GPU0 (Strata) was never touched**: it had 166 MiB free (< the task's 1.5 GB abort floor),
so everything ran on GPU1; Strata's 16,019 MiB stayed constant throughout. No mic, no speakers.

Machine facts:

| Measure | Value |
|---|---|
| Model load | 3.9-4.1 s warm; 7.2 s first run (Vulkan shader compile) |
| Step time (warm) | ~74-95 ms (suite RTFx 1.40-2.01; first conversation 620 ms/step incl. compile) |
| Frame budget | 133 ms - steps fit, so a live duplex loop keeps up on this GPU |
| VRAM peak (GPU1) | 6608 MiB of 8192 MiB (Q8_0 file 6.62 GB + small KV) |
| Reference points | RTX 2080 Vulkan: 34 ms/step Q8_0 (RTFx 3.94); M5 Metal: 60 ms Q8_0 (RTFx 2.20) - speech.cpp docs |

### Ten latency fixtures (tests/fixtures/latency/, espeak-ng, 16 kHz)

`first_audio_latency_ms` = user speech end -> first voiced reply frame (frame-quantised at 133 ms;
negative = the model started speaking **before** the user finished). Cascade baseline for comparison:
end-of-speech -> first audio **1364 ms** median (docs/notes/latency-breakdown.md, vs01; baseline 1805 ms),
measured under the same Strata contention.

| fixture | user end (s) | first audio (s) | latency (ms) | spoke (s) | text | keyword hit |
|---|---|---|---|---|---|---|
| 01 what time | 1.12 | 0.53 | -587 | 0.67 | "Nexus Nexus Nexus Nexus." | - (unanswerable) |
| 02 date | 1.44 | 0.53 | -907 | 0.67 | "Natcha," | - (unanswerable) |
| 03 23x7 | 2.20 | 0.53 | -1667 | 1.60 | "It's time for the third part of our mini series. It's" | 161: no |
| 04 10 miles | 2.16 | 0.53 | -1627 | 1.07 | "Yes, so, I mean, the" | 16.09/16: no |
| 05 battery | 1.64 | never | - | 0.0 | (silent) | - (unanswerable) |
| 06 Australia | 1.84 | 0.53 | -1307 | 0.67 | "Natcha," | canberra: no |
| 07 Everest | 1.72 | never | - | 0.0 | (silent) | 8848: no |
| 08 Hamlet | 1.60 | 0.53 | -1067 | 0.93 | "It is, but it's." | shakespeare: no |
| 09 France | 1.80 | 0.53 | -1267 | 0.67 | "Natcha," | paris: no |
| 10 moon | 1.76 | never | - | 0.0 | (silent) | 384400: no |

**Keyword hits: 0 of 7 answerable questions. Silent: 3 of 10. Premature speech: 7 of 10** (every
speaking run started at frame 4, ~0.53 s into the clip, while the user was still talking). Fixture 09
was also silent on seeds 1-3; behaviour is strongly seed/option-sensitive.

### Natural-speech probes (to separate "espeak is out of distribution" from model quality)

Real human question, Smart Turn v3.2 test split (CC-BY-4.0): ds14 "What causes waterfalls to form?"
(2.7 s) -> first audio 0.53 s (premature), text "Well good evening". With 5 s trailing silence (12.7 s
file, room to answer): "Well good evening well welcome to the". Without the voice reference:
"What's up everyone and welcome to another episode of the Black Girl Soap Dish." Russian question ds11
(`--language ru`): "Пр". Persona card ("helpful, concise voice assistant"): "This is the voice of God,
speaking to you." Temperature 0.3: silent. **Real speech does not rescue the base model** - the
incoherence is not an espeak artefact.

### Barge-in (3 clips built from fixtures)

Each clip: base question + a second user utterance overlaid at 0.93 s (where the model starts
replying per the solo runs) + 2 s tail. Measured: speech duration after the overlay, barge vs solo:

| clip | overlay | solo spoke after | barge spoke after | yield? |
|---|---|---|---|---|
| b1: 06 + 09 (France) | competing question | 0.40 s | 0.40 s | no (output identical to solo) |
| b2: 03 + 01 (time) | new question | 1.33 s | 3.47 s | no (spoke **more** through it) |
| b3: 08 + "Stop! Wait, don't do that." | stop command | 0.67 s | 3.73 s | no (kept talking) |

**No yielding in 3 of 3.** Caveat: file mode cannot reproduce the model hearing its own voice through
a microphone (that is Voxa's AEC job, and the official docs warn that in live mode "with speakers the
model hears itself"); what this tests is semantic barge-in - user speech over the model's reply window -
and the model did not react to it. The baseline itself is incoherent, so turn-yield skill cannot be
cleanly isolated either way.

### Comparison with the cascade

The cascade (Silero VAD + Smart Turn -> faster-whisper -> small/big brain -> streaming TTS) reaches
first audio in **1364 ms** median, predictably, with correct keywords on routed commands and tool
calling. HARU-4B has no endpoint stage at all - the model decides when to speak - and on this machine
it either speaks before the user finishes (7/10), says nothing (3/10), or rambles (0/7 keywords). Its
per-step compute **does** keep up with real time on a consumer GPU (RTFx 1.4-2.0 on the 3050), so the
133 ms duplex loop is feasible here as a runtime; the content is not.

## Fit for Voxa

**Replace the cascade? No.** Measured above. Voxa would lose: tool/intent routing, the two brains and
fact base, predictable latency (1.36 s vs a model that starts mid-utterance or never), echo handling
(Haru has no AEC - Voxa's DTLN/AEC3/ownspeech stack would still be required, and Haru would hear its
own playback), the transcript pipeline (its text side channel is incoherent), languages beyond the
nine, and character consistency. The one piece it could replace is TTS voice selection - Haru speaks
in a reference voice - which Voxa does not need.

**Beside the cascade for chit-chat? Not as shipped.** The base model would chit-chat incoherently
(measured). Its actual value is conversational *timing* (backchannels, interruptions, turn-taking from
40M h of real speech), and that value only lands after assistant fine-tuning - which higurashi-ai has
not published (blog: technical report and training code are future work; the 122B preview is
"fine-tuned for stability"; community members are asking for training code and fine-tuning rules).

**Inform design? Yes - this is the main takeaway.**
1. 133 ms full-duplex frames keep up in real time on consumer hardware (3050: 74-95 ms/step, 6.6 GB
   VRAM) - duplex timing is achievable on rhY's box, corroborating issue #106's premise that short
   turns on a normal LLM can feel simultaneous.
2. The continuous-latent design (7.5 Hz, 64-d, single-step MeanFlow, no discrete codec) is cheap to
   serve: 7.5 steps/s vs the 600 ms text-turn loop of a duplex cascade - two designs to weigh.
3. The text side channel (model emits text chunks without a separate ASR) is architecturally
   interesting for Voxa's transcript/own-voice pipeline.
4. The official docs confirm a full-duplex model does not remove the acoustic echo problem - the
   hearing-research handoff stands.
5. A pretrained duplex base model still needs assistant fine-tuning to be usable - the same conclusion
   as issue #106's video (prompting gets part of the way; fine-tuning the timing is the work).

**Fine-tune for Voxa's persona on this machine? Not feasible now.** No recipe or training code is
published (not found). Hardware: GPU0 belongs to Strata (must not be crowded), GPU1 has 8 GB - a
last-layers LoRA in the style of issue #106's video might fit, but there is no Haru training code, no
duplex-conversation data pipeline, and no published hyperparameters. Time estimate: unknown; blocked
on upstream releases, not on this machine.

## VERDICT: WATCH

One line: native full-duplex timing is real and keeps up on this GPU (74-95 ms/step, 6.6 GB VRAM), but
the shipped base model cannot hold a coherent assistant conversation (0/7 keyword hits, 3/10 silent, no
barge-in yield) and no fine-tune recipe is public.

Revisit triggers (any one):
1. higurashi-ai releases a fine-tuned assistant variant or the training code/recipe.
2. A small fine-tuned Haru (or the 122B preview's distillation) reaches usable answer quality.
3. Issue #106's duplex-cascade approach (LoRA on the existing text brain, 600 ms turns) lands and
   Haru's 133 ms frame design becomes the comparison point for a follow-up task.

No follow-up task proposed (WATCH, not ADOPT/PROTOTYPE). No product code changed. Bench artefacts
(scripts, results.json, reply WAVs) live in the gitignored `.voxa-bench/haru4b/`; the 6.6 GB weights
were deleted after the runs, as the task requires.