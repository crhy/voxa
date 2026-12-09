"""vx16b: tools/voice_screen.py unit tests — thresholds, pure checks, synthetic tones.

Runs on Voxa's test venv (numpy only): the heavy primitives (praat-parselmouth,
pyloudnorm, faster-whisper) are monkeypatched where not needed, and the tone tests
below importorskip them, so they run for real in the screening venv
(/media/rhy/data/voxa-voice/venv-screen/bin/python -m pytest tests/test_vx16b_voice_screen.py).
"""

from __future__ import annotations

import json
import math
import wave

import numpy as np
import pytest

import tools.voice_screen as vs

SR = 24000


def _tone(freq: float, seconds: float = 2.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * math.pi * freq * t)


def _metrics(**over) -> dict:
    base = {
        "wav": "x.wav",
        "seconds": 20.0,
        "f0_median_hz": 200.0,
        "f0_std_hz": 30.0,
        "wer": 0.02,
        "heard": "hello",
        "language": "en",
        "language_probability": 0.99,
        "clipped": False,
        "internal_silence_s": 0.3,
        "lufs": -18.0,
    }
    base.update(over)
    return base


def test_thresholds_match_the_task() -> None:
    assert vs.F0_MIN_HZ == 165.0 and vs.F0_MAX_HZ == 255.0
    assert vs.MAX_WER == 0.05
    assert vs.MIN_LANG_PROB == 0.9 and vs.EXPECTED_LANGUAGE == "en"
    assert vs.MAX_INTERNAL_SILENCE_S == 0.7
    assert vs.LUFS_MIN == -24.0 and vs.LUFS_MAX == -14.0
    # the model Voxa already uses, on CPU
    assert vs.WHISPER_MODEL == "turbo"


def test_wer_exact_substitute_delete() -> None:
    assert vs.wer("hello Maggie", "hello Maggie") == 0.0
    assert vs.wer("hello Maggie", "hello") == pytest.approx(0.5)  # one deletion / 2 words
    assert vs.wer("a b c d", "a x c d") == pytest.approx(0.25)  # one substitution
    assert vs.wer("a b", "a b c") == pytest.approx(0.5)  # insertion counts over ref
    assert vs.wer("Hello, Maggie!", "hello maggie") == 0.0  # punctuation/case ignored


def test_wer_caps_at_one_when_nothing_matches() -> None:
    assert vs.wer("", "extra words") == 1.0
    assert vs.wer("", "") == 0.0


def test_clipped_detects_full_scale_runs() -> None:
    clean = _tone(200.0)
    assert not vs.clipped(clean)
    hot = clean.copy()
    start = len(hot) // 2
    hot[start : start + vs.CLIP_RUN] = 1.0  # consecutive samples pegged
    assert vs.clipped(hot)
    sparse = clean.copy()
    for i in range(0, len(sparse), 97):  # never CLIP_RUN in a row
        sparse[i] = -0.9995
    assert not vs.clipped(sparse)


def _silence_seconds(samples: np.ndarray, sr: int = SR) -> float:
    return vs.longest_internal_silence_s(samples, sr)


def test_internal_silence_measured_and_edges_ignored() -> None:
    speech = _tone(200.0, 1.0)
    gapped = np.concatenate([speech, np.zeros(int(1.0 * SR)), speech])
    assert _silence_seconds(gapped) == pytest.approx(1.0, abs=0.02)
    edges = np.concatenate([np.zeros(int(1.5 * SR)), speech, np.zeros(int(1.5 * SR))])
    assert _silence_seconds(edges) == pytest.approx(0.0, abs=0.02)
    assert _silence_seconds(np.concatenate([speech, np.zeros(int(0.3 * SR)), speech])) < 0.4


def test_apply_checks_passes_a_good_clip_and_flags_each_failure() -> None:
    assert vs.apply_checks(_metrics())["pass"] is True
    cases = {
        "male_pitch": _metrics(f0_median_hz=120.0),
        "child_pitch": _metrics(f0_median_hz=300.0),
        "no_voicing": _metrics(f0_median_hz=None, f0_std_hz=None),
        "bad_words": _metrics(wer=0.06),
        "not_english": _metrics(language="ga", language_probability=0.99),
        "vague_english": _metrics(language="en", language_probability=0.89),
        "clipped": _metrics(clipped=True),
        "long_gap": _metrics(internal_silence_s=0.71),
        "too_quiet": _metrics(lufs=-30.0),
        "too_loud": _metrics(lufs=-13.0),
        "unmeasurable": _metrics(lufs=None),
    }
    for name, metrics in cases.items():
        report = vs.apply_checks(metrics)
        assert not report["pass"], name
        assert report["fails"], name


def test_apply_checks_boundaries_are_inclusive() -> None:
    for edge in (
        _metrics(f0_median_hz=165.0),
        _metrics(f0_median_hz=255.0),
        _metrics(wer=0.05),
        _metrics(language_probability=0.9),
        _metrics(internal_silence_s=0.7),
        _metrics(lufs=-24.0),
        _metrics(lufs=-14.0),
    ):
        assert vs.apply_checks(edge)["pass"] is True


def test_measure_uses_injected_transcriber_and_primitives(tmp_path, monkeypatch) -> None:
    wav_path = tmp_path / "cand.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((_tone(200.0) * 32767).astype(np.int16).tobytes())
    monkeypatch.setattr(vs, "f0_stats", lambda samples, sr: (210.0, 25.0))
    monkeypatch.setattr(vs, "integrated_lufs", lambda samples, sr: -18.5)
    def fake(_path):
        return ("Good morning I am Maggie", "en", 0.97)
    m = vs.measure(wav_path, "Good morning I am Maggie", transcribe=fake)
    assert m["wer"] == 0.0 and m["f0_median_hz"] == 210.0 and m["lufs"] == -18.5
    assert m["clipped"] is False and 1.9 < m["seconds"] <= 2.1


def test_screen_end_to_end_with_a_fake_model(tmp_path, monkeypatch) -> None:
    wav_path = tmp_path / "cand.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((_tone(190.0) * 32767).astype(np.int16).tobytes())
    monkeypatch.setattr(vs, "f0_stats", lambda samples, sr: (190.0, 20.0))
    monkeypatch.setattr(vs, "integrated_lufs", lambda samples, sr: -18.0)
    report = vs.screen(wav_path, "hello there", transcribe=lambda _p: ("hello there", "en", 0.99))
    assert report["pass"] is True and report["fails"] == []


def test_main_cli_exit_code_and_json(tmp_path, monkeypatch, capsys) -> None:
    wav_path = tmp_path / "cand.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((_tone(120.0) * 32767).astype(np.int16).tobytes())  # male pitch
    monkeypatch.setattr(vs, "f0_stats", lambda samples, sr: (120.0, 10.0))
    monkeypatch.setattr(vs, "integrated_lufs", lambda samples, sr: -18.0)
    monkeypatch.setattr(vs, "transcribe_turbo", lambda _p: ("hello", "en", 0.99))
    out = tmp_path / "report.json"
    code = vs.main([str(wav_path), "--text", "hello", "--json", str(out)])
    assert code == 1  # fails on the adult-female F0 range
    report = json.loads(out.read_text())
    assert any("F0 median" in f for f in report["fails"])


def test_rank_orders_by_wer_then_naturalness() -> None:
    good = [
        {"pass": True, "wer": 0.01, "f0_std_hz": 10.0, "wav": "a"},
        {"pass": True, "wer": 0.01, "f0_std_hz": 40.0, "wav": "b"},  # same WER, livelier
        {"pass": True, "wer": 0.03, "f0_std_hz": 99.0, "wav": "c"},
        {"pass": False, "wer": 0.0, "f0_std_hz": 99.0, "wav": "d"},
    ]
    assert [c["wav"] for c in vs.rank_candidates(good)] == ["b", "a", "c"]
    assert vs.rank_candidates([]) == []


# ---- real primitives on synthetic tones (the screening venv has these) ----


def test_parselmouth_finds_the_tone_pitch() -> None:
    pytest.importorskip("parselmouth")
    median, std = vs.f0_stats(_tone(200.0), SR)
    assert median == pytest.approx(200.0, abs=6.0)
    assert std < 8.0  # a steady tone is nearly monotone
    male = vs.apply_checks(_metrics(f0_median_hz=vs.f0_stats(_tone(110.0), SR)[0]))
    assert not male["pass"]


def test_pyloudnorm_measures_a_tone() -> None:
    pytest.importorskip("pyloudnorm")
    assert -20.0 < vs.integrated_lufs(_tone(200.0, 2.0, amp=0.3), SR) < -12.0
    assert vs.integrated_lufs(_tone(200.0, 0.1), SR) is None  # block too short
