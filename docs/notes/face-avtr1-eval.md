# avtr-1 (avaturn-live) as a High face for Voxa — evaluation (task vf10, 2026-12-03)

Question: is [avaturn-live/avtr-1](https://huggingface.co/avaturn-live/avtr-1) a better
High face than Ditto? Evaluated read-only from the model card, the GitHub README
(https://github.com/avaturn-live/avtr-1) and HF API metadata; nothing was downloaded
(repo is gated, see below — 401 without a token on every file: `/raw/main/*`,
`/api/models/.../tree`). No product code changed.

## What avtr-1 is (authors' card, step 1)

| Item | What the sources say |
| --- | --- |
| What | "Open source real time avatar model… flow-matching autoregressive" motion generator; renders lip-synced speech **and active listening** from a **portrait image + dual-stream audio** (speech + listening track) at **25 fps on one GPU** |
| Input | one near-frontal portrait photo; dual-track audio; reference-frame avatars + backgrounds + pasteback mask ship with the repo (composited output) |
| Output | 25 fps; exact output resolution not stated |
| Pipeline | motion generator `avtr1.scripted.pt` (TorchScript) + fine-tuned `hubert-lbs-avtr1.onnx` + `modnet.onnx` matting + a TensorRT grid_sample plugin; renderer built on **LivePortrait**, whose ONNX checkpoints are pulled from `digital-avatar/ditto-talkinghead` — **the same repo Voxa's High face runs on today** |
| Parameters | not stated |
| VRAM | **not stated anywhere** (file sizes also not stated: the repo is gated; API tree listing 401s without a token) |
| Real-time claims | 5-frame chunks end-to-end; at 25 fps one chunk = 200 ms output. Latency/chunk and real-time factor: L40 84 ms 2.4×, A100 91 ms 2.2×, RTX 4060 Ti 166 ms 1.2×, RTX 3070 181 ms 1.1×, L4 202 ms 0.99×, RTX 3060 Ti 206 ms 0.97×, RTX 4060 232 ms 0.86×. A100 (sm80) is the measured baseline; consumer numbers are expected-slower |
| First-frame latency | not stated; the chunk model puts a ≥200 ms floor on a chunk and a second floor on setup/engine load |
| OS / requirements | CUDA 12.x + TensorRT 10.x, Ampere+ GPU, `pixi` envs; TensorRT engines are **built on the target box** (`build_engines.py`); Linux assumed |
| Gating | HF repo is `gated: auto` — accept the licence on the page, then downloads need a login/token. Without a token: model page HTML 200, **every file raw/`tree` API call 401** (measured 2026-12-03) |

## Licence (the part that decides shipping)

- **Weights + avatar assets (the HF repo):** *AVTR-1 Community License* (custom,
  `license_link: LICENSE`, gated Attachment A). Permits **commercial use under
  USD 10M annual revenue** (rhY is far below), with Use Restrictions (no
  non-consensual deepfakes/impersonation, harassment, exploitation of minors,
  automated legal-rights decisions, military use). Voxa's use as a talking assistant
  face is squarely within that. The LICENSE text itself is behind the gate (401),
  so the exact redistribution clauses could not be read.
- **Runtime download by an open-source app:** blocked in practice — every user must
  accept the licence on the HF page and use a token to fetch the files. Ditto's
  checkpoints are plain Apache-2.0 GitHub downloads; Voxa's whole High-face
  pipeline (download + checksum, #117) has no path for an HF-gated repo.
- **Inference pipeline code (GitHub `src/avtr1_renderer/`):** **PolyForm
  Noncommercial License 1.0.0 — noncommercial use only, regardless of revenue**;
  commercial use needs the separate Renderer Commercial License. `scripts/`
  (build/download tooling) is the Community License; the Streamer backend is also
  PolyForm Noncommercial.
- **Bundled dependency:** the pipeline uses **InsightFace SCRFD + 2D106 landmarks,
  research-only non-commercial**; commercial use needs an InsightFace commercial
  licence or a swap to MediaPipe (the authors promise the swap in a future release).
- Bundled HuBERT/MODNet/plugin are Apache-2.0; renderer lineage is LivePortrait
  (MIT) + Ditto-ONNX (Apache-2.0) — the same basis Voxa already ships.

So the weights are usable in a product below $10M revenue, but **the shipped
pipeline as it stands cannot ride into Voxa** without the Renderer Commercial
Licence and the InsightFace issue resolved, and **cannot be downloaded at run time
at all** under HF gating.

## Fit check against this machine (before any measurement)

- GPU0 (RTX 4070 Ti SUPER 16 GB) had 9.4 GB held by Strata and **6.5 GB free** at
  eval time (nvidia-smi 2026-12-03 01:21); GPU1 (RTX 3050 OEM) 1.1 GB free.
- The authors' own consumer table targets 16–18 GB cards (4060 Ti / 3070 class);
  stated VRAM is absent, so the task's "stated VRAM > 7 GB" check can't be run —
  and TensorRT engine builds need headroom this machine does not have while Strata
  runs.
- The files cannot be fetched here anyway: no HF token is set, and using any
  token found on the machine is forbidden by the task.

## Ditto vs avtr-1 — where measured

Nothing was measured for avtr-1 (gated; see above). Ditto columns are this
project's own measured numbers (face-server/README.md, probe.sh):

| Metric | Ditto (measured here) | avtr-1 (claimed / not measured) |
| --- | --- | --- |
| Render speed | ~32 ms/frame plain; **~22 ms/frame** fp16+torch.compile (GPU0) | latency/chunk 166–232 ms on 4060 Ti/4060 (≈33–46 ms/frame) — not on our GPU |
| Real-time headroom | 25 fps source, Voxa gates to 12 fps for the compositor | real-time factor 0.86–1.2× on consumer 8 GB cards per authors |
| Steps | 5 (of Ditto's default 50) | n/a (flow-matching, chunked) |
| Checkpoints | ~2 GB, Apache-2.0, ungated GitHub download | sizes unknown, gated HF, TRT engines built locally |
| VRAM | fits GPU0 alongside Strata today | not stated |
| Lip-sync / naturalness (face_stats.py: blink, gaze, head, brow, mouth) | not measured this task (`~/voxa-neural` is not installed on this machine) | not measured |

## What rhY must do before anyone can measure it (step 3, stopped here)

1. With his own account: open https://huggingface.co/avaturn-live/avtr-1 and accept
   the AVTR-1 Community Licence (gating is `auto`, instant approval).
2. Create a read token and `huggingface-cli login` (or `HF_TOKEN=...`).
3. `git clone https://github.com/avaturn-live/avtr-1 && pixi install &&
   pixi run python scripts/download_artifacts.py && pixi run -e build python
   scripts/build_engines.py` (CUDA 12.x + TensorRT 10.x) — in a spare folder, on a
   quiet machine with GPU0 free of Strata, aborting if `nvidia-smi` free < 1.5 GB.
4. Drive it with the reference portraits in `/Voxa/.voxa-spec/out/reference/photos`
   and the same test WAV the probes use (`~/voxa-neural/ditto-talkinghead/example/audio.wav`;
   install the face server with `face-server/install.sh` first — it is not installed
   on this machine), then compare with `face-server/sync_measure.py`,
   `live_probe.py` and `tools/face_stats.py`.
5. Before shipping: get Renderer Commercial Licensing (hello@avaturn.me) or the
   InsightFace-swap release, and solve the gated runtime-download problem.

VERDICT: TRY LATER (needs token or bigger GPU)

Reason: the licence itself would let Voxa's use stand (Community License, <$10M
revenue), but (a) the HF repo is gated — downloads 401 without a token, so nothing
could be run or measured, and an open-source app cannot auto-download it for users;
(b) the inference pipeline code is PolyForm Noncommercial and the bundled
InsightFace detector is research-only, so shipping today needs two more licences;
(c) VRAM is un-stated and GPU0 here has only ~6.5 GB free while Strata runs.
Retest when a token is set, VRAM is known, and either the promised MediaPipe swap
or a Renderer licence is in hand.
