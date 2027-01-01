"""Log-mel front end for the Voxa wake model (openWakeWord-style: 16 kHz in, small net out).

One inference window is 1.0 s of 16 kHz audio -> 97 frames of 32 log-mel bins
(Hann 512-sample frames every 160 samples). Audio is RMS-normalised before the
FFT so Piper (22 kHz neural) and eSpeak NG (formant) clips enter at similar level.
Pure numpy: no librosa, no torch at inference time.
"""

from __future__ import annotations

import numpy as np

SR = 16000
N_FFT = 512
HOP = 160
N_MELS = 64
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SR * WINDOW_SECONDS)  # 16000 -> 97 frames
N_FRAMES = (WINDOW_SAMPLES - N_FFT) // HOP + 1  # 97

_RMS_TARGET = 0.3


def mel_filterbank() -> np.ndarray:
    """Slaney mel filterbank, (N_MELS, N_FFT // 2 + 1), 50 Hz .. 8 kHz."""
    n_mels, n_fft = N_MELS, N_FFT
    fmin, fmax = 50.0, 8000.0

    def hz2mel(f: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def mel2hz(m: np.ndarray | float) -> np.ndarray | float:
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    m_min, m_max = hz2mel(fmin), hz2mel(fmax)
    edges = mel2hz(np.linspace(m_min, m_max, n_mels + 2))
    bins = np.linspace(0.0, SR / 2.0, n_fft // 2 + 1)
    bank = np.zeros((n_mels, len(bins)), dtype=np.float64)
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        left = (bins - lo) / max(mid - lo, 1e-9)
        right = (hi - bins) / max(hi - mid, 1e-9)
        bank[i] = np.clip(np.minimum(left, right), 0.0, None)
    return bank.astype(np.float32)


_HANN = np.hanning(N_FFT).astype(np.float32)
_BANK = mel_filterbank()


def log_mel(audio: np.ndarray) -> np.ndarray:
    """(N_FRAMES, N_MELS) log-mel of one 16 kHz mono window; RMS-normalises the input."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < WINDOW_SAMPLES:
        x = np.pad(x, (0, WINDOW_SAMPLES - x.size))
    x = x[:WINDOW_SAMPLES]
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    if rms > 1e-6:
        x = (x * (_RMS_TARGET / rms)).astype(np.float32)
    frames = (len(x) - N_FFT) // HOP + 1
    idx = np.arange(N_FFT)[None, :] + np.arange(frames)[:, None] * HOP
    spec = np.fft.rfft(x[idx] * _HANN, n=N_FFT, axis=1)
    power = np.square(np.abs(spec))
    mel = power @ _BANK.T
    return np.log1p(100.0 * mel).astype(np.float32)


def features_for_stream(audio: np.ndarray, hop_samples: int = HOP * 4) -> np.ndarray:
    """(n_windows, N_MELS, N_FRAMES) sliding-window features, `hop_samples` apart."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < WINDOW_SAMPLES:
        x = np.pad(x, (0, WINDOW_SAMPLES - x.size))
    starts = np.arange(0, len(x) - WINDOW_SAMPLES + 1, hop_samples)
    out = np.empty((len(starts), N_MELS, N_FRAMES), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = log_mel(x[s : s + WINDOW_SAMPLES]).T
    return out