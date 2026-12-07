"""Tests for the vx31 music-barge bench (tools/music_barge_bench.py) and the media-reference gate
in voxa/bench/runner.py that the bench depends on (issue #72: the microphone must stay open while
the computer plays music; only Voxa's OWN playback mutes it).

Everything is offline and fast: a stubbed ASR and a stubbed voice detector, and the deterministic
clip the bench builds from the regression WAVs shipped under tests/data/vx31 - no faster-whisper
model, no network, no sound device (conftest points PULSE_SERVER at nothing).
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from tools.music_barge_bench import (
    COMMANDS,
    MIX_PEAK,
    _clip_seconds,
    _music_bed,
    build_clip,
    score,
)
from voxa.bench.runner import CHUNK_SAMPLES, ClipRunner

DATA_DIR = Path(__file__).resolve().parent / "data" / "vx31"


class StubASR:
    """A fake faster-whisper: every pass hears the bench's first command, so the scorer has
    something to match and the delivery path runs exactly as it does with the real model."""

    model_name = "stub"

    def __init__(self) -> None:
        self.calls = 0
        self.audio_seconds = 0.0
        self.processing_seconds = 0.0

    def transcribe_words(self, pcm: bytes, hint: str = "") -> dict:
        self.calls += 1
        seconds = len(pcm) / 32000.0
        self.audio_seconds += seconds
        text = COMMANDS[0]
        return {
            "text": text,
            "words": [{"word": word, "onset_s": 0.0, "offset_s": round(seconds, 3)}
                      for word in text.split()],
            "no_speech_prob": 0.02,
            "audio_seconds": round(seconds, 3),
            "asr_seconds": 0.0,
            "segments": 1,
        }

    def transcribe(self, pcm_s16le: bytes, language: str = "en", hint: str = "") -> str:
        return self.transcribe_words(pcm_s16le, hint)["text"]


class StubDetector:
    """A fake Silero detector: always voice, so the loudness rule alone decides."""

    threshold = 0.5

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.last_prob = 0.9

    def reset(self) -> None:
        self.last_prob = 0.9

    def feed(self, pcm: bytes) -> bool:
        self.last_prob = 0.9
        return True

    @property
    def voiced(self) -> bool:
        """Hysteresis state of an always-voiced stream."""
        return self.last_prob >= self.threshold


@pytest.fixture(autouse=True)
def _stub_detector(monkeypatch):
    monkeypatch.setattr("voxa.voicedetect.VoiceDetector", StubDetector)


def command_wavs() -> list[np.ndarray]:
    """The shipped regression set, read directly - the tests never shell out to espeak-ng."""
    out: list[np.ndarray] = []
    for text in COMMANDS:
        path = DATA_DIR / f"cmd_{text.replace(' ', '_')}.wav"
        assert path.is_file(), f"the regression set is missing {path}; run tools/music_barge_bench.py once"
        with wave.open(str(path), "rb") as handle:
            assert handle.getframerate() == 16000 and handle.getnchannels() == 1
            raw = handle.readframes(handle.getnframes())
        out.append(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
    return out


def music_clip(level_db: float = -10.0) -> dict:
    return build_clip(level_db, command_wavs(), _music_bed(_clip_seconds(command_wavs())))


def int16_mic(clip: dict) -> np.ndarray:
    """The quantisation run_clip applies: the runner re-encodes the microphone to int16 itself."""
    return np.clip(np.rint(clip["mic"].astype(np.float64) * 32767.0), -32768, 32767).astype("<i2")


def test_the_regression_set_is_small_and_readable() -> None:
    """The task keeps the generated WAVs as the regression set: ten commands, under 2 MB total."""
    paths = sorted(DATA_DIR.glob("cmd_*.wav"))
    assert len(paths) == len(COMMANDS) == 10
    assert sum(path.stat().st_size for path in paths) < 2 * 1024 * 1024
    for path in paths:
        with wave.open(str(path), "rb") as handle:
            assert handle.getframerate() == 16000
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2


def test_build_clip_levels_the_voice_above_the_music() -> None:
    """The mic carries the room-echoed music PLUS the commands, and the voice sits above the bed."""
    commands = command_wavs()
    clip = build_clip(-10.0, commands, _music_bed(4.0))  # a deliberately short bed: it must be padded
    assert len(clip["mic"]) == len(clip["ref"])
    assert len(clip["mic"]) % CHUNK_SAMPLES == 0  # frame-aligned: no ragged final frame
    assert clip["truth"]["reference_is_media"] is True
    assert len(clip["truth"]["scheduled"]) == len(COMMANDS)
    assert float(np.max(np.abs(clip["mic"]))) <= MIX_PEAK + 1e-6  # the uniform-gain guard holds
    first = clip["truth"]["scheduled"][0]
    lo = int(first["start_s"] * 16000)
    voice_window = clip["mic"][lo:lo + len(commands[0])]
    # A music-only stretch between the first and second command (the bench leaves 0.9 s gaps).
    gap_lo = lo + len(commands[0]) + int(0.05 * 16000)
    gap_hi = gap_lo + int(0.3 * 16000)
    gap = clip["mic"][gap_lo:gap_hi]
    voice_rms = float(np.sqrt(np.mean(voice_window.astype(np.float64) ** 2)))
    music_rms = float(np.sqrt(np.mean(gap.astype(np.float64) ** 2)))
    # The voice is levelled VOICE_OVER_MUSIC_DB above the music and the mic echo carries 3 dB of
    # room loss, so the command window measures ~+9 dB over the bed alone; +6 dB is the honest
    # floor the bench claims (and the peak guard scales both sides equally, so the ratio holds).
    assert voice_rms > music_rms * 2.0


def test_a_media_reference_never_mutes_the_microphone() -> None:
    """The regression for issue #72: continuous music is media, not a reply - the mic stays open.

    Before the gate change, any reference above SILENT_REFERENCE_POWER opened a reply turn and
    muted the microphone for the whole clip: over a music bed that is every frame, and no command
    could ever be heard. The live app mutes only for Voxa's OWN playback (window.py).
    """
    clip = music_clip()
    runner = ClipRunner(asr=StubASR(), echo_mode="voxa", wake_word="voxa")
    summary = runner.run(int16_mic(clip), clip["ref"].astype(np.float32), clip["truth"])
    frames = [event for event in runner.events if event["event"] == "frame"]
    assert len(frames) == summary["frames"]
    assert frames, "the clip produced no frames at all"
    assert not any(frame["muted"] for frame in frames), "a media reference muted the microphone"


def test_a_reply_reference_still_mutes_the_microphone() -> None:
    """The gate change is conditional: a clip whose reference is Voxa's reply keeps B2's semantics."""
    clip = music_clip()
    truth = dict(clip["truth"])
    truth.pop("reference_is_media")
    runner = ClipRunner(asr=StubASR(), echo_mode="voxa", wake_word="voxa")
    runner.run(int16_mic(clip), clip["ref"].astype(np.float32), truth)
    frames = [event for event in runner.events if event["event"] == "frame"]
    assert any(frame["muted"] for frame in frames), "a reply reference no longer mutes the microphone"


def test_the_pipeline_delivers_a_request_over_the_music() -> None:
    """The whole point of the bench path: with the mic open over the music, a request is delivered."""
    clip = music_clip()
    runner = ClipRunner(asr=StubASR(), echo_mode="voxa", wake_word="voxa")
    summary = runner.run(int16_mic(clip), clip["ref"].astype(np.float32), clip["truth"])
    assert summary["requests"], "no request was delivered over the music"


def test_score_counts_the_scheduled_commands() -> None:
    """The scorer matches delivered requests against the schedule, by text containment."""
    clip = music_clip()
    truth = clip["truth"]
    summary = {"requests": [COMMANDS[0], COMMANDS[1], "something else entirely"]}
    result = score(summary, truth)
    assert result["scheduled"] == len(COMMANDS)
    assert result["correct"] == 2
    assert result["delivered"] == [COMMANDS[0], COMMANDS[1], "something else entirely"]