# Voxa on the RTX 3050: the measured GPU budget

Per-component peaks measured 2026-12-07 15:10; all four together measured 2026-12-07 17:23 by `tools/gpu_budget_probe.py` on rhY's machine while Strata held GPU 0.

## The machine

```
0, NVIDIA GeForce RTX 4070 Ti SUPER, 16150, 16376, 100
1, NVIDIA GeForce RTX 3050 OEM, 13, 8192, 0
```

Load average when the probe ran: 7.87 (Strata was serving this task),
so CPU-side figures are pessimistic; the GPU figures are what matters.

## Method

Each component was loaded alone on GPU 1, one at a time, with `nvidia-smi` `memory.used`
sampled every 0.5 s. Every component started exactly as Voxa starts it: the face server via
`run-face-server.sh --steps 5 --max-fps 15` with `CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID`;
Whisper as Faster Whisper `device=cuda, device_index=1, compute_type=default` on `turbo`;
the voice via `run-voice-server.sh` with `VOXA_VOICE_PORT=8791` and the same card pin;
the brain as a throwaway `ollama serve` on 127.0.0.1:11435 with the same pin
(and on 127.0.0.1:11436 with `num_gpu: 0` in the request options for the CPU pass).
Offline only: no audio was played and no microphone was used. The CPU passes used the same
request shapes (one Kokoro sentence; two generations for the brain's tok/s). The 'all four together'
pass (task vx33) loaded the face server, the voice server, the brain and Whisper onto GPU 1 at the
same time and sampled `memory.used` across the whole window, so its peak is the highest simultaneous
use with all four resident.

## Measured

| Component | Runs on | Video memory | Speed |
|---|---|---|---|
| High face server (Ditto) | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 3844 MiB (3.75 GiB) | warm-up 2.6 s; live utterance 7.6 fps; first frame 0.198 s |
| Whisper turbo | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 2190 MiB (2.14 GiB) | load 1.0 s; 12.8 s clip in 1.6 s |
| Maggie voice (Kokoro) | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 628 MiB (0.61 GiB) | first 2.49 s, warm 0.21 s |
| Maggie voice (Kokoro) | the processor | no card memory | first 2.05 s, warm 1.5 s |
| elated_rhodes/spaced:0.8b-facts | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 737 MiB (0.72 GiB) | load+first 2.0 s; 183.0 tok/s |
| elated_rhodes/spaced:0.8b-facts | the processor | GPU 1 stayed at 13 MiB (0.01 GiB) | 68.3 tok/s |
| All four together (face + Whisper + voice + brain) | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 7283 MiB (7.11 GiB) | all four resident; 909 MiB spare on the 8192 MiB card |

## The budget on 8 GB

Voxa's shares now come from the measured table (voxa/hardware.py MEASURED_VRAM_MIB): face 3.75 GB + Whisper 2.14 GB + voice 0.61 GB + the small brain about 0.79 GB.

Measured peaks, one component at a time: face 3844 MiB (3.75 GiB), Whisper 2190 MiB (2.14 GiB), voice 628 MiB (0.61 GiB), brain 737 MiB (0.72 GiB).

All four loaded together on GPU 1 peaked at 7283 MiB (7.11 GiB) (2026-12-07 17:23).

With the measured budget all four fit on the 8 GB card and run there - the order Voxa applies
(face and speech recognition first, then voice, then the small brain) keeps them all on the card;
the status line below agrees. A smaller card sends the overflow to the processor in that order.

## What runs where on rhY's machine (choice: Automatic, High face on)

> High face, speech recognition, voice and the small brain on RTX 3050 OEM

- High face: GPU 1 (NVIDIA GeForce RTX 3050 OEM),
- Speech recognition: GPU 1 (NVIDIA GeForce RTX 3050 OEM),
- Voice: GPU 1 (NVIDIA GeForce RTX 3050 OEM)
- Small brain: GPU 1 (NVIDIA GeForce RTX 3050 OEM)

rhY's current setting is `face_mode: still` (no face server); with High (`live`) the budget
above is what the 3050 has to hold. The card choice itself is one setting shared by the
Preferences row and the voice command (`Settings.gpu_device`, docs/notes/voxa-gpu-choice.md).

