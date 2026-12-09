#!/usr/bin/env bash
# Start Voxa's local Maggie voice server on this host (like run-face-server.sh).
# Model weights and the Chatterbox venv stay OUT of the Flatpak: the voice
# bundle installs into ~/.local/share/voxa/voice-server (see voxa/voiceinstall.py).
set -u
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
FH=${VOXA_VOICE_HOME:-$HERE}

PY=${VOXA_VOICE_PYTHON:-}
if [ -z "$PY" ] && [ -x "$FH/venv-runtime/bin/python" ]; then PY=$FH/venv-runtime/bin/python; fi
if [ -z "$PY" ] && [ -x "$FH/venv/bin/python" ]; then PY=$FH/venv/bin/python; fi
if [ -z "$PY" ]; then PY=python3; fi

# Weights live with the bundle, never on the root disk.
export HF_HOME=${HF_HOME:-$FH/models}
# Kokoro blend voices (vx16b) find their model and merged embeddings next to the bundle.
export VOXA_KOKORO_MODEL=${VOXA_KOKORO_MODEL:-$FH/models/kokoro/model.onnx}
export VOXA_KOKORO_VOICES=${VOXA_KOKORO_VOICES:-$FH/models/kokoro/voices.bin}
mkdir -p "$HF_HOME"

# vx28: onnxruntime-gpu ships its CUDA/cuDNN libraries inside the bundle venv
# (pip extras); the dynamic loader must see them before the server starts, or
# the CUDA execution provider falls back to CPU.
for d in "$FH"/venv-runtime/lib/python3.*/site-packages/nvidia/*/lib; do
  [ -d "$d" ] && LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$d"
done
export LD_LIBRARY_PATH

exec "$PY" "$FH/voice_server.py" \
  --voices "${VOXA_VOICE_CLIPS:-$FH/voices}" \
  --port "${VOXA_VOICE_PORT:-8767}" \
  --device "${VOXA_VOICE_DEVICE:-auto}" \
  "$@"
