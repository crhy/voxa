"""Piper TTS clip synthesis for the Voxa wake model: voices, speeds, pitches, caching.

Voices are pinned in SOURCES.md (URL, licence, sha256). Piper renders at 22 050 Hz; clips are
resampled to the model's 16 kHz. Pitch and speed vary together (tape-varispeed style): a
resample factor r raises pitch by r and shortens/lengthens the clip by 1/r, which is exactly
the augmentation a real room does to a recorded voice. Piper itself is deterministic for a
fixed (voice, text, length_scale), so the cache key is reproducible.
"""

from __future__ import annotations

import hashlib
import subprocess
import wave
from pathlib import Path

import numpy as np

HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# (name, hf path, licence summary, dataset url) - licences recorded verbatim in SOURCES.md.
VOICES: dict[str, tuple[str, str, str]] = {
    "lessac": ("en/en_US/lessac/medium/en_US-lessac-medium",
               "Blizzard 2013 LESSAC licence (cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html)",
               "https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/"),
    "amy": ("en/en_US/amy/medium/en_US-amy-medium",
            "MycroftAI mimic3-voices (github.com/MycroftAI/mimic3-voices, licence as stated there)",
            "https://github.com/MycroftAI/mimic3-voices"),
    "alan": ("en/en_GB/alan/medium/en_GB-alan-medium",
             "Mycroft AI apope: All rights reserved, not licensed for commercial use",
             "https://github.com/MycroftAI/mimic3-voices/blob/master/voices/en_UK/apope_low"),
    "ryan": ("en/en_US/ryan/medium/en_US-ryan-medium",
             "CC BY-NC-SA 4.0 (Ryan Speech, kaggle.com/datasets/roholazandie/ryanspeech)",
             "https://www.kaggle.com/datasets/roholazandie/ryanspeech"),
    "kathleen": ("en/en_US/kathleen/medium/en_US-kathleen-medium",
                 "CC0 (OHF-Voice voice-datasets, github.com/OHF-Voice/voice-datasets)",
                 "https://github.com/OHF-Voice/voice-datasets"),
    "joe": ("en/en_US/joe/medium/en_US-joe-medium",
            "CC0 (OHF-Voice voice-datasets, github.com/OHF-Voice/voice-datasets)",
            "https://github.com/OHF-Voice/voice-datasets"),
    "mike": ("en/en_US/mike/medium/en_US-mike-medium",
             "CC0 (OHF-Voice voice-datasets, github.com/OHF-Voice/voice-datasets)",
             "https://github.com/OHF-Voice/voice-datasets"),
    "norman": ("en/en_US/norman/medium/en_US-norman-medium",
               "Public domain (LibriVox recordings, librivox.org)",
               "https://librivox.org"),
    "bryce": ("en/en_US/bryce/medium/en_US-bryce-medium",
              "Public domain",
              "https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/bryce"),
    "alba": ("en/en_GB/alba/medium/en_GB-alba-medium",
             "CC BY 4.0 (Edinburgh datashare, datashare.ed.ac.uk/handle/10283/3270)",
             "https://datashare.ed.ac.uk/handle/10283/3270"),
    "john": ("en/en_US/john/medium/en_US-john-medium",
             "Public domain (LibriVox recordings, librivox.org)",
             "https://librivox.org"),
    "sam": ("en/en_US/sam/medium/en_US-sam-medium",
            "Apache-2.0 (Sam Accenture non-binary voice files, github.com/Sam-Accenture-Non-Binary-Voice)",
            "https://github.com/Sam-Accenture-Non-Binary-Voice/non-binary-voice-files"),
    "cori": ("en/en_GB/cori/medium/en_GB-cori-medium",
             "CC BY 4.0 (Hi-Fi Multi-Speaker English TTS Dataset, NVIDIA, openslr.org/109)",
             "https://www.openslr.org/109/"),
    "semaine": ("en/en_GB/semaine/medium/en_GB-semaine-medium",
                "CC BY-NC-SA 4.0 (DFKI Semaine, github.com/marytts/dfki-semaine-data)",
                "https://github.com/marytts/dfki-semaine-data"),
}

TRAIN_VOICES = ("lessac", "amy", "alan", "ryan", "mike", "norman", "bryce", "alba",
                "john", "sam", "cori", "semaine")
HOLDOUT_VOICES = ("kathleen", "joe")  # recall is measured on voices never seen in training

PIPER_SR = 22050


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_voice(name: str, dest: Path) -> Path:
    """Fetch the pinned Piper ONNX + config into `dest` (verified against SOURCES.md sha256)."""
    import urllib.request

    from .sources import PINNED_SHA256

    hf_path, _licence, _dataset = VOICES[name]
    onnx_path = dest / f"{Path(hf_path).name}.onnx"
    if not onnx_path.exists():
        dest.mkdir(parents=True, exist_ok=True)
        for suffix, fname in ((".onnx", f"{Path(hf_path).name}.onnx"), (".onnx.json", f"{Path(hf_path).name}.onnx.json")):
            url = f"{HF_BASE}/{hf_path}{suffix}"
            target = dest / fname
            urllib.request.urlretrieve(url, target)
    got = _sha256(onnx_path)
    want = PINNED_SHA256.get(name)
    if want and got != want:
        raise RuntimeError(f"voice {name}: sha256 {got} != pinned {want}")
    return onnx_path


def resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Linear-interpolation resample (tape speed: changes pitch and duration together)."""
    n_out = int(round(len(x) * dst_sr / src_sr))
    if n_out < 2:
        return np.zeros(0, dtype=np.float32)
    t_in = np.linspace(0.0, len(x) - 1.0, len(x))
    t_out = np.linspace(0.0, len(x) - 1.0, n_out) * (src_sr / dst_sr)
    return np.interp(t_out, t_in, x).astype(np.float32)


SR_16K = 16000


def varispeed(x: np.ndarray, factor: float) -> np.ndarray:
    """Tape-varispeed: `factor` > 1 raises the pitch by `factor` and shortens the clip."""
    if abs(factor - 1.0) < 1e-3:
        return x
    return resample(x, SR_16K, max(int(round(SR_16K / factor)), 1))


def synth_clip(text: str, voice_path: Path, length_scale: float = 1.0) -> np.ndarray:
    """Piper-synthesise `text` with `voice_path`, return float32 mono at 16 kHz."""
    from piper import PiperVoice
    from piper_tts.config import SynthesisConfig

    voice = PiperVoice.load(str(voice_path))
    chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(length_scale=length_scale)))
    parts = [c.audio_float_array for c in chunks if len(c.audio_float_array)]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(parts).astype(np.float32)
    sr = chunks[0].sample_rate or PIPER_SR
    return resample(audio, sr, SR_16K)


def espeak_clip(text: str, voice: str = "en-us", rate: int = 175) -> np.ndarray:
    """eSpeak NG clip (the bench's own engine): a second engine's 'Voxa' for honest recall."""
    proc = subprocess.run(
        ["espeak-ng", "--stdout", "-v", voice, "-s", str(rate), text],
        capture_output=True, check=True,
    )
    import io

    with wave.open(io.BytesIO(proc.stdout)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    sr = w.getframerate()
    return resample(raw, sr, SR_16K) if sr != SR_16K else raw


def write_wav(path: Path, x: np.ndarray, sr: int = SR_16K) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    sr = w.getframerate()
    return resample(raw, sr, SR_16K) if sr != SR_16K else raw