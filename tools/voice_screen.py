#!/usr/bin/env python3
"""vx16b: screen any synthesized voice WAV against its intended text, before rhY hears it.

A candidate passes only if ALL of these hold (task vx16b step 1):
  (a) the median F0 (pitch) is inside the adult-female range 165-255 Hz;
  (b) Whisper (faster-whisper "turbo", the model Voxa already uses, on CPU)
      transcribes it with a word error rate <= 5% against the intended text;
  (c) Whisper's language detection says English with probability >= 0.9;
  (d) no clipped samples, no silence longer than 0.7 s inside the clip, and an
      integrated loudness inside -24..-14 LUFS.

Heavy imports (praat-parselmouth, pyloudnorm, scipy, faster-whisper) are lazy, so the
unit tests run on Voxa's test venv without them; apply_checks/wer/clipping/silence are
pure numpy and always testable.

Usage:
    /media/rhy/data/voxa-voice/venv-screen/bin/python tools/voice_screen.py \
        samples/x.wav --text "the intended words" --json out.json
Exit code 0 = pass, 1 = fail (the JSON report lists every measured number).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# vx16b thresholds (task step 1); the unit tests pin these exact numbers.
# vx17: the F0 band is gender-aware — adult female 165-255 Hz (unchanged), adult
# male 85-155 Hz; apply_checks keeps the female band as its DEFAULT so every
# vx16b call site and pinned test behaves exactly as before.
F0_MIN_HZ = 165.0
F0_MAX_HZ = 255.0
F0_MALE_MIN_HZ = 85.0
F0_MALE_MAX_HZ = 155.0
MAX_WER = 0.05
MIN_LANG_PROB = 0.9
EXPECTED_LANGUAGE = "en"
MAX_INTERNAL_SILENCE_S = 0.7
SILENCE_DBFS = -50.0
LUFS_MIN = -24.0
LUFS_MAX = -14.0
CLIP_LEVEL = 0.999  # a sample this close to full scale counts as full scale
CLIP_RUN = 3  # that many consecutive full-scale samples = clipped
WHISPER_MODEL = "turbo"  # the model Voxa already uses (mobiuslabsgmbh/faster-whisper-large-v3-turbo)
WHISPER_THREADS = 8


def normalize_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def wer(intended: str, heard: str) -> float:
    """Word error rate = Levenshtein over words / intended words (0.0 when both empty)."""
    ref, hyp = normalize_words(intended), normalize_words(heard)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i]
        for j, h in enumerate(hyp, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def clipped(samples, clip_level: float = CLIP_LEVEL, run: int = CLIP_RUN) -> bool:
    """True when ``run`` consecutive samples are at (or near) full scale."""
    import numpy as np

    hit = np.abs(np.asarray(samples, dtype=np.float64).reshape(-1)) >= clip_level
    streak = 0
    for flag in hit:
        streak = streak + 1 if flag else 0
        if streak >= run:
            return True
    return False


def longest_internal_silence_s(samples, sr: int, dbfs: float = SILENCE_DBFS) -> float:
    """Longest quiet stretch (RMS below ``dbfs``) strictly inside the clip.

    Leading and trailing silence do not count; only silence between speech does.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    frame = max(1, int(sr * 0.01))
    n_frames = x.size // frame
    if n_frames == 0:
        return 0.0
    rms = np.sqrt((x[: n_frames * frame].reshape(n_frames, frame) ** 2).mean(axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    quiet = db < dbfs
    start, end = 0, n_frames
    while start < end and quiet[start]:
        start += 1
    while end > start and quiet[end - 1]:
        end -= 1
    longest = streak = 0
    for flag in quiet[start:end]:
        streak = streak + 1 if flag else 0
        longest = max(longest, streak)
    return longest * 0.01


def f0_stats(samples, sr: int) -> tuple[float | None, float | None]:
    """(median, std) pitch over voiced frames (praat-parselmouth acoustic tracker).

    The std is the naturalness proxy when UTMOS/DNSMOS are unavailable on CPU:
    an expressively varying voice is not a flat monotone one.
    """
    import numpy as np
    import parselmouth

    sound = parselmouth.Sound(np.asarray(samples, dtype=np.float64), sampling_frequency=sr)
    try:
        pitch = sound.to_pitch_ac(pitch_floor=60.0, pitch_ceiling=500.0, time_step=0.02)
    except TypeError:  # pragma: no cover - older parselmouth signatures
        pitch = sound.to_pitch()
    voiced = [f for f in pitch.selected_array["frequency"] if f > 0.0]
    if not voiced:
        return None, None
    return float(np.median(voiced)), float(np.std(voiced))


def integrated_lufs(samples, sr: int) -> float | None:
    """Integrated BS.1770 loudness; None when pyloudnorm cannot measure (too short)."""
    import numpy as np
    import pyloudnorm as pyln

    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size / sr < 0.45:  # pyloudnorm's BS.1770 block is 0.4 s
        return None
    try:
        return float(pyln.Meter(sr).integrated_loudness(x))
    except ValueError:  # pragma: no cover - all-silent clip
        return None


def measure(wav_path: Path, intended_text: str, *, transcribe=None) -> dict:
    """All raw metrics for one WAV; ``transcribe`` (wav bytes) -> (text, lang, prob) is injectable."""
    import wave

    import numpy as np

    with wave.open(str(wav_path)) as handle:
        sr = handle.getframerate()
        if handle.getnchannels() > 1:
            raise ValueError("voice_screen expects mono WAVs")
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0

    text, lang, prob = (transcribe or transcribe_turbo)(wav_path)
    f0_median, f0_std = f0_stats(samples, sr)
    m = {
        "wav": str(wav_path),
        "seconds": round(len(samples) / sr, 3),
        "f0_median_hz": f0_median,
        "f0_std_hz": f0_std,
        "wer": round(wer(intended_text, text), 4),
        "heard": text,
        "language": lang,
        "language_probability": round(float(prob), 4),
        "clipped": clipped(samples),
        "internal_silence_s": round(longest_internal_silence_s(samples, sr), 3),
        "lufs": integrated_lufs(samples, sr),
    }
    return m


def apply_checks(m: dict, gender: str = "female") -> dict:
    """Judge one metrics dict against the vx16b thresholds; adds fails/pass.

    vx17: ``gender`` picks the F0 band — adult female 165-255 Hz (the default,
    exactly as vx16b pinned it) or adult male 85-155 Hz.
    """
    fails: list[str] = []
    f0 = m.get("f0_median_hz")
    f0_min, f0_max = (F0_MALE_MIN_HZ, F0_MALE_MAX_HZ) if gender == "male" else (F0_MIN_HZ, F0_MAX_HZ)
    if f0 is None:
        fails.append("no voiced F0 frames")
    elif not f0_min <= f0 <= f0_max:
        fails.append(f"F0 median {f0:.1f} Hz outside adult-{gender} {f0_min:.0f}-{f0_max:.0f} Hz")
    if m.get("wer", 1.0) > MAX_WER:
        fails.append(f"WER {m['wer'] * 100:.1f}% > {MAX_WER * 100:.0f}%")
    if m.get("language") != EXPECTED_LANGUAGE:
        fails.append(f"Whisper language {m.get('language')!r} != English")
    elif m.get("language_probability", 0.0) < MIN_LANG_PROB:
        fails.append(f"English probability {m.get('language_probability', 0):.2f} < {MIN_LANG_PROB}")
    if m.get("clipped"):
        fails.append("clipped samples")
    if m.get("internal_silence_s", 0.0) > MAX_INTERNAL_SILENCE_S:
        fails.append(f"internal silence {m['internal_silence_s']:.2f} s > {MAX_INTERNAL_SILENCE_S} s")
    lufs = m.get("lufs")
    if lufs is None:
        fails.append("LUFS not measurable (clip too short or silent)")
    elif not LUFS_MIN <= lufs <= LUFS_MAX:
        fails.append(f"loudness {lufs:.1f} LUFS outside {LUFS_MIN:.0f}..{LUFS_MAX:.0f} LUFS")
    return {**m, "fails": fails, "pass": not fails}


_transcriber = None


def transcribe_turbo(wav_path: Path) -> tuple[str, str, float]:
    """faster-whisper on CPU: (heard text, language, language probability).

    The WAV is decoded here (stdlib wave + resample) instead of via faster-whisper's
    own loader, which depends on the host's av/ffmpeg build.
    """
    global _transcriber
    import wave

    import numpy as np

    if _transcriber is None:
        from faster_whisper import WhisperModel

        _transcriber = WhisperModel(
            WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=WHISPER_THREADS
        )
    with wave.open(str(wav_path)) as handle:
        sr = handle.getframerate()
        if handle.getnchannels() != 1:
            raise ValueError("voice_screen expects mono WAVs")
        x = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if sr != 16_000:
        from scipy.signal import resample_poly

        x = resample_poly(x.astype(np.float64), 16_000, sr)
    segments, info = _transcriber.transcribe(np.asarray(x, dtype=np.float32), vad_filter=False)
    text = " ".join(seg.text.strip() for seg in segments)
    return text, info.language, info.language_probability


def screen(wav_path: Path, intended_text: str, *, transcribe=None, gender: str = "female") -> dict:
    return apply_checks(measure(wav_path, intended_text, transcribe=transcribe), gender=gender)


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """Passing candidates best first: WER, then naturalness proxy (F0 variability within
    the normal range; UTMOS/DNSMOS are not available on this CPU)."""
    return sorted(
        (c for c in candidates if c.get("pass")),
        key=lambda c: (c["wer"], -(c.get("f0_std_hz") or 0.0), c.get("wav", "")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav", type=Path)
    parser.add_argument("--text", default="", help="intended text (or --text-file)")
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    parser.add_argument("--gender", choices=("female", "male"), default="female",
                        help="adult F0 band to require (vx17: male characters screen 85-155 Hz)")
    args = parser.parse_args(argv)
    text = args.text or (args.text_file.read_text() if args.text_file else "")
    report = screen(args.wav, text, gender=args.gender)
    out = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(out + "\n")
    print(out)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
