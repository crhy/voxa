# Voxa on the RTX 3050: the measured GPU budget

Measured 2026-12-07 15:10 by `tools/gpu_budget_probe.py` on rhY's machine while Strata held GPU 0.

## The machine

```
0, NVIDIA GeForce RTX 4070 Ti SUPER, 16091, 16376, 100
1, NVIDIA GeForce RTX 3050 OEM, 13, 8192, 0
```

Load average when the probe ran: 5.22 (Strata was serving this task),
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
request shapes (one Kokoro sentence; two generations for the brain's tok/s).

## Measured

| Component | Runs on | Video memory | Speed |
|---|---|---|---|
| High face server (Ditto) | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 3844 MiB (3.75 GiB) | warm-up 2.6 s; live utterance 7.6 fps; first frame 0.198 s |
| Whisper turbo | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 2190 MiB (2.14 GiB) | load 1.0 s; 12.8 s clip in 1.6 s |
| Maggie voice (Kokoro) | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 628 MiB (0.61 GiB) | first 2.49 s, warm 0.21 s |
| Maggie voice (Kokoro) | the processor | no card memory | first 2.05 s, warm 1.5 s |
| elated_rhodes/spaced:0.8b-facts | GPU 1 (NVIDIA GeForce RTX 3050 OEM) | 737 MiB (0.72 GiB) | load+first 2.0 s; 183.0 tok/s |
| elated_rhodes/spaced:0.8b-facts | the processor | GPU 1 stayed at 13 MiB (0.01 GiB) | 68.3 tok/s |

## The budget on 8 GB

Voxa's shares (voxa/hardware.py): face 4.8 GB + Whisper 2.4 GB + voice 2.0 GB + the small brain about 1.6 GB.

Measured peaks: face 3844 MiB (3.75 GiB), Whisper 2190 MiB (2.14 GiB), voice 628 MiB (0.61 GiB), brain 737 MiB (0.72 GiB).

Face + Whisper fit on the 8 GB card; the voice and the brain do not, so both run on the
processor - the order Voxa already applies (face and speech recognition first, then voice,
then the small brain), with the status line saying why.

## What runs where on rhY's machine (choice: Automatic, High face on)

> High face and speech recognition on RTX 3050 OEM; voice and the small brain on the processor — the local voice needs about 2.0 GB of video memory and GPU 1 has 0.8 GB free, so it runs on the processor; the small brain needs about 1.6 GB of video memory and GPU 1 has 0.8 GB free, so it runs on the processor

- High face: GPU 1 (NVIDIA GeForce RTX 3050 OEM),
- Speech recognition: GPU 1 (NVIDIA GeForce RTX 3050 OEM),
- Voice: the processor (first 2.05 s, warm 1.5 s)
- Small brain: the processor (68.3 tok/s)

rhY's current setting is `face_mode: still` (no face server); with High (`live`) the budget
above is what the 3050 has to hold. The card choice itself is one setting shared by the
Preferences row and the voice command (`Settings.gpu_device`, docs/notes/voxa-gpu-choice.md).

