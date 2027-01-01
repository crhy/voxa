"""Provenance pins for everything the wake pipeline downloads. SOURCES.md is the human-readable
record of these pins (URL, licence, sha256); this module is the machine-readable one the
pipeline verifies against at runtime."""

from __future__ import annotations

# Piper voices (rhasspy/piper-voices on Hugging Face, resolve/main). sha256 of the .onnx file,
# computed after download on 2026-12-31 and recorded in SOURCES.md.
PINNED_SHA256: dict[str, str] = {
    "lessac": "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
    "amy": "cf9ccdec59f05adee47173f6fb4d89e8b0c5f30c178748d2572fe4efd1d2724c",
    "alan": "149984ff0aedb53d9d5a0051f5ce5d0532bca5237d7a8f16ec624d4d98904dd1",
    "ryan": "33b53106e049f68a51f014e4fa10bf5a04e0f7d6668692dc05228cc4554c1d71",
    "kathleen": "173115e17ff8efb7aa895a4957fb0bccf7c6d9048d82f8c5821902a68f959cc3",
    "joe": "abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2",
    "mike": "6876866e3dfadc7f044bc5e4fbac16c47b5a1e79eaec04e3bb0c2c6e9da8a857",
    "norman": "b9739443232a80a59c7d18810dd856899bf16a7964725f5ab81ea49b1351cb71",
    "bryce": "dc9caa6c313199ffb5ac698b6e542fa6cba388aeaf2731e25262e33b9810aef1",
    "alba": "1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7",
    "john": "789c6c875726e627ddee93d51d8727859abe9c091c3d141591f4b83c2072e988",
    "sam": "c89f55564302e0d0e7e5baa0f45ab21d932018a334cfe6622abe46cc5713ac00",
    "cori": "2e0a55e140de672aa19b182602b407607bd2e6c35fc6020c0b1516053c02e995",
    "semaine": "6d6f6fe18d06a0901a1a06f870166ea322632b488e220704c252187f308a2f47",
}

# Python packages installed into /home/rhy/voxa-bench-venv for this task (2026-12-31):
#   piper-tts 1.9.3 (Apache-2.0, https://pypi.org/project/piper-tts/)
#   torch 2.16.0+cpu (https://download.pytorch.org/whl/cpu, BSD-3-Clause)
# already present: numpy 2.4.6, onnxruntime 1.32.0 (MIT).
PACKAGES = {
    "piper-tts": ("1.9.3", "https://pypi.org/simple/piper-tts/", "Apache-2.0"),
    "torch": ("2.16.0+cpu", "https://download.pytorch.org/whl/cpu", "BSD-3-Clause"),
    "numpy": ("2.4.6", "https://pypi.org/simple/numpy/", "BSD-3-Clause"),
    "onnxruntime": ("1.32.0", "https://pypi.org/simple/onnxruntime/", "MIT"),
}

# Bench data source (no download: rhY's own bench output, read in place):
#   /home/rhy/voxa-bench-data/full/*/mic.wav + truth.json (voxa/bench clips, seed 0).
BENCH_ROOT = "/home/rhy/voxa-bench-data"