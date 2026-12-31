# Third-party parts in Voxa

Voxa itself is under the [rhY License 1.0](LICENSE), with the GNU GPL version 3 or later as its fallback. The parts below
come from other projects and keep their own licenses.

## In this repository

| Part | Where | License |
|---|---|---|
| DTLN-aec weights (breizhn) | `voxa/data/dtln` | MIT, text in `voxa/data/dtln/LICENSE.DTLN-aec.txt` |
| Sentence-splitting rules modelled on TalkWithMe (scorbo2) | `voxa/speakstream.py` | MIT |
| Designed voices | `voice-server/voices` | Made with Kokoro-82M, Qwen3-TTS and Parler-TTS (Apache-2.0); each voice's `.json` file says which |

## Added when the Flatpak is built

| Part | License |
|---|---|
| espeak-ng | GPL-3.0-or-later |
| aria2 (a separate program) | GPL-2.0-or-later |
| llama.cpp (a separate program) | MIT |
| Smart Turn v3.1 (pipecat-ai) | BSD-2-Clause |
| Kokoro-82M model and voices (hexgrad); kokoro-onnx | Apache-2.0; MIT |
| NVIDIA CUDA runtime: libcublas, libcublasLt, libcudart | NVIDIA proprietary, redistributable under the CUDA EULA |
| webrtc-audio-processing 2.1 (freedesktop.org packaging of WebRTC's audio processing): headers compiled into `libvoxa_aec3full.so`, library from the GNOME runtime | BSD-3-Clause |

## Python packages

- GPL-3.0-or-later: phonemizer
- LGPL-3.0: edge-tts
- MPL-2.0: certifi, tqdm (partly)
- MIT, BSD, Apache-2.0, PSF-2.0, ISC or Unlicense: all others, including faster-whisper, CTranslate2, ONNX Runtime, numpy,
  PyAV, tokenizers, huggingface-hub, pygltflib, PyOpenGL, pywebrtc-audio, yt-dlp, anthropic, nostr-sdk and pycryptodome

The exact versions are in `python3-requirements-flatpak.json`; each package carries its own license text.
