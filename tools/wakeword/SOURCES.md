# Wake model sources (issue #136, 4 GB plan row 1)

Everything the wake pipeline downloads, pinned. The machine-readable pins live in
`tools/wakeword/sources.py` (`PINNED_SHA256`, `PACKAGES`); `synthesize.py` verifies each voice
against its sha256 before use.

## Piper voices

Source: [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) on Hugging Face
(`resolve/main`). Each file is the voice's `.onnx`; the `.onnx.json` config ships beside it.
Licences are recorded verbatim from each voice's MODEL_CARD. All twelve are downloaded into
`.voxa-bench/piper-voices/` (~750 MB total) by `tools/wakeword/synthesize.py`.

| voice | URL | licence | dataset | sha256 (.onnx) |
|---|---|---|---|---|
| lessac (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx | Blizzard 2013 LESSAC licence (https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html) | https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/ | `5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f` |
| amy (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx | MycroftAI mimic3-voices (https://github.com/MycroftAI/mimic3-voices, licence as stated there) | https://github.com/MycroftAI/mimic3-voices | `cf9ccdec59f05adee47173f6fb4d89e8b0c5f30c178748d2572fe4efd1d2724c` |
| alan (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx | Mycroft AI apope: All rights reserved, not licensed for commercial use | https://github.com/MycroftAI/mimic3-voices/blob/master/voices/en_UK/apope_low | `149984ff0aedb53d9d5a0051f5ce5d0532bca5237d7a8f16ec624d4d98904dd1` |
| ryan (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/medium/en_US-ryan-medium.onnx | CC BY-NC-SA 4.0 | https://www.kaggle.com/datasets/roholazandie/ryanspeech | `33b53106e049f68a51f014e4fa10bf5a04e0f7d6668692dc05228cc4554c1d71` |
| kathleen (holdout) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/kathleen/medium/en_US-kathleen-medium.onnx | CC0 | https://github.com/OHF-Voice/voice-datasets | `173115e17ff8efb7aa895a4957fb0bccf7c6d9048d82f8c5821902a68f959cc3` |
| joe (holdout) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/joe/medium/en_US-joe-medium.onnx | CC0 | https://github.com/OHF-Voice/voice-datasets | `abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2` |
| mike (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/mike/medium/en_US-mike-medium.onnx | CC0 | https://github.com/OHF-Voice/voice-datasets | `6876866e3dfadc7f044bc5e4fbac16c47b5a1e79eaec04e3bb0c2c6e9da8a857` |
| norman (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/norman/medium/en_US-norman-medium.onnx | Public domain (LibriVox) | https://librivox.org | `b9739443232a80a59c7d18810dd856899bf16a7964725f5ab81ea49b1351cb71` |
| bryce (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/bryce/medium/en_US-bryce-medium.onnx | Public domain | https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/bryce | `dc9caa6c313199ffb5ac698b6e542fa6cba388aeaf2731e25262e33b9810aef1` |
| alba (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alba/medium/en_GB-alba-medium.onnx | CC BY 4.0 | https://datashare.ed.ac.uk/handle/10283/3270 | `1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7` |
| john (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/john/medium/en_US-john-medium.onnx | Public domain (LibriVox recordings) | https://librivox.org | `789c6c875726e627ddee93d51d8727859abe9c091c3d141591f4b83c2072e988` |
| sam (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/sam/medium/en_US-sam-medium.onnx | Apache-2.0 (Sam Accenture non-binary voice files) | https://github.com/Sam-Accenture-Non-Binary-Voice/non-binary-voice-files | `c89f55564302e0d0e7e5baa0f45ab21d932018a334cfe6622abe46cc5713ac00` |
| cori (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/cori/medium/en_GB-cori-medium.onnx | CC BY 4.0 (Hi-Fi Multi-Speaker English TTS Dataset, NVIDIA) | https://www.openslr.org/109/ | `2e0a55e140de672aa19b182602b407607bd2e6c35fc6020c0b1516053c02e995` |
| semaine (train) | https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/semaine/medium/en_GB-semaine-medium.onnx | CC BY-NC-SA 4.0 (DFKI Semaine) | https://github.com/marytts/dfki-semaine-data | `6d6f6fe18d06a0901a1a06f870166ea322632b488e220704c252187f308a2f47` |

Training uses lessac, amy, alan, ryan, mike, norman, bryce, alba, john, sam, cori and semaine
(twelve speakers); recall is measured on kathleen and joe, which the training never sees (voices,
speeds and pitches all differ). Piper renders at 22 050 Hz; the pipeline resamples to 16 kHz
(linear interpolation, `synthesize.py`).

## Python packages (installed into /home/rhy/voxa-bench-venv, 2026-12-31)

| package | version | source | licence |
|---|---|---|---|
| piper-tts | 1.9.3 | https://pypi.org/simple/piper-tts/ | Apache-2.0 |
| torch | 2.16.0+cpu | https://download.pytorch.org/whl/cpu | BSD-3-Clause |
| onnxscript | 0.7.2 (for torch's ONNX export) | https://pypi.org/simple/onnxscript/ | Apache-2.0 |
| onnx | 1.24.0 | https://pypi.org/simple/onnx/ | Apache-2.0 |
| numpy | 2.4.6 (already present) | https://pypi.org/simple/numpy/ | BSD-3-Clause |
| onnxruntime | 1.32.0 (already present) | https://pypi.org/simple/onnxruntime/ | MIT |

The GPU is not touched: training runs on CPU threads (`torch.set_num_threads(16)`), because the
fleet's model server owns the GPU.

## Bench data (no download)

The false-wake stream is rhY's own hearing bench output, read in place:
`/home/rhy/voxa-bench-data/full/*/mic.wav` + `truth.json` (seed 0, the same clips
`voxa/bench` renders). Clips whose user or playback text carries a wake alias (voxa, vox a,
vaxa, voxo, boxa) are excluded: 446 of 520 clips remain. The noise and music used for
augmentation come from the bench's own generators (`voxa/bench/render.py` `noise_signal` /
`music_signal`) - no new download. Room impulse responses are synthesised in numpy
(`dataset.py make_rir`), not downloaded.

## Disk use

`.voxa-bench/piper-voices/` ~750 MB (12 voices); `.voxa-bench/wakeword/dataset/` ~330 MB
(X.npy + y.npy + manifest); `.voxa-bench/wakeword/` model ONNX < 5 MB and eval JSON; torch/piper
wheels ~400 MB inside the venv's site-packages. Everything is under `.voxa-bench/` (gitignored),
never /tmp.