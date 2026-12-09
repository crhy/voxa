---
name: voxa-second-gpu-brain
description: How Voxa enumerates the machine's GPUs and puts her own brain on a card the other workload is not using (crhy/voxa#113).
metadata:
    type: project
---

Voxa's device layer (crhy/voxa#113, task f063) keeps the machine's graphics cards apart instead
of collapsing them into one number, so her small model can sit on a card while rhY's big coding
model works on another.

**How it works**

- `hardware.GpuDevice` is one card: `index`, `vendor`, `name`, `total_vram_gb`, `used_vram_gb`,
  `utilization_percent`, and a `device_id` such as `nvidia:1` or `amd:0`. The vendor is part of
  the id because GPU 0 on the Nvidia side and GPU 0 on the AMD side are different cards, and a
  saved choice has to survive a reboot into the other tool's listing.
- `hardware.detect_gpu_devices()` reads `nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu`,
  then `rocm-smi --showmeminfo vram --json`, then the sysfs `card*/device/{vendor,name,mem_info_vram_total,mem_info_vram_used}`
  tree. The old single-value probes (`detect_gpu_vram_gb`, `sample_gpu_usage`, `_sysfs_amdgpu_vram_gb`)
  now read the same listing, so the model suggestions and the window's gauge keep behaving as before.
  `detect_graphics_adapter` deliberately stays sysfs-only: it names the machine's adapter and must not
  depend on a GPU tool being installed.
- `pick_brain_device(devices, reserved_gb=..., busy=...)` returns the card plus a plain-language reason,
  and `resolve_brain_device(saved, devices, ...)` is the single place that says what Voxa will really do,
  so the launch and the spoken status cannot disagree.
- `Settings.gpu_device` is `"auto"`, `"cpu"` or a `device_id`. A malformed value becomes `"auto"` in
  `normalized()`; a card that is simply not in this machine today is left saved and falls back to
  automatic at launch, because hardware changes between launches.
- The launch mapping lives in `server.py:_command`, not in widgets: Ollama gets
  `CUDA_VISIBLE_DEVICES=<index>` (or `OLLAMA_NUM_GPU=0` for the processor), llama.cpp gets
  `--device cuda --main-gpu <index>` (`hip` for AMD, `vulkan` for Intel, only `--main-gpu` when the
  vendor is unknown). llama.cpp never gets `CUDA_VISIBLE_DEVICES` as well: that variable renumbers
  the cards a process can see, so the index would name the wrong card or none.
- `"cpu"` adds no device-pinning flags anywhere; in Voxa's own engine it is `-ngl 0`.
- `gpu_status` says which card Voxa is on, its vendor and VRAM, and the reason. `gpu_choose`
  (risk REVERSIBLE) saves a new choice for "put voxa on the other gpu" / "keep voxa on the cpu";
  the reply says the card applies when her AI server starts next, because a server that is already
  running keeps its card.

**Why:** rhY wants the large local model to keep coding on the main GPU while Voxa runs
continuous background tasks; a single "the GPU" number cannot express that.

**How to apply / what stays open**

- Nothing here has been measured on two real cards until task vx32: the live split and VRAM
  pressure are now measured in [[voxa-3050-budget]] (face, Whisper, voice and the small brain, one
  at a time, on the 3050 while the 4070 stayed full); whether Ollama and llama.cpp honour these
  flags as assumed is still rhY's to verify.
- `"auto"` sends no card at all, so the backend keeps its own pick; the split only happens once
  a card is chosen. `pick_brain_device` still reports the card Voxa would take, and says so.
- `busy_devices()` infers another workload from `used_vram_gb >= BUSY_VRAM_GB`; that reading also
  covers Voxa's own model once it is running, which is why moving her off a card treats her
  current card as free.
- Whisper's device choice (`transcription.py`) is steered by the same setting: "auto" keeps the
  card-with-most-room pick, a named card is tried only when it has room, and the fallback reason
  reaches the status line as a note (task vx32).
- There is a Preferences row for the choice: "Graphics card" lists Automatic, Processor only and
  every card by its real name with the memory free on it, and writes `settings.gpu_device` - the
  same key `gpu_choose` writes, so there is one setting, not two. A plain line under the row says
  what runs where now and why anything fell back to the processor; a change applies at the next
  start of each model, with no restart of Voxa itself (task vx32, crhy/voxa#9). Every piece of
  Voxa's GPU work - High face, Whisper, the voice server, the small brain - follows the one card,
  in that order, each falling back to the processor with a reason when the card lacks the room.
  Related: [[voxa-two-brains-plan]], [[voxa-gpu-choice]], [[voxa-3050-budget]].
