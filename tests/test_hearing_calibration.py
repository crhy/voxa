"""Calibrate hearing (crhy/voxa#72 item 11): measured on simulated rooms, no audio devices."""

from __future__ import annotations

import types

import numpy as np
import pytest

from voxa import hearingcal
from voxa.hearingcal import RATE, Calibration, evaluate, probe


def _room(
    played: np.ndarray, delay_s: float, *, gain: float = 0.5, noise_db: float = -60.0, seed: int = 1
) -> np.ndarray:
    """What a microphone records: silence, then the probe through a decaying room, plus noise."""
    rng = np.random.default_rng(seed)
    taps = np.exp(-np.arange(800) / 120.0) * rng.standard_normal(800) * 0.15
    taps[0] = 1.0
    echo = np.convolve(played, taps)[: played.size] * gain
    lead = int(delay_s * RATE)
    mic = np.zeros(lead + played.size + int(0.5 * RATE), dtype=np.float32)
    mic[lead : lead + played.size] += echo.astype(np.float32)
    mic += (10 ** (noise_db / 20.0)) * rng.standard_normal(mic.size).astype(np.float32)
    return mic


class Subtract:
    """A canceller that removes a fixed share of the echo: lets the tests rank modes exactly."""

    def __init__(self, share: float) -> None:
        self.share = share

    def process(self, mic, ref):
        return np.asarray(mic, dtype=np.float32) * (1.0 - self.share)


def test_the_probe_is_three_seconds_at_a_safe_level() -> None:
    p = probe()
    assert p.size == int(hearingcal.PROBE_SECONDS * RATE)
    assert float(np.max(np.abs(p))) <= 0.31
    assert abs(float(p[0])) < 1e-3 and abs(float(p[-1])) < 1e-3  # faded, no click


def test_the_delay_is_found(tmp_path) -> None:
    played = probe()
    mic = _room(played, 0.42)
    cal = evaluate(mic, played, factory=lambda m: Subtract(0.9), modes=("voxa",))
    assert cal.delay_ms == pytest.approx(420.0, abs=2.0)


def test_the_canceller_that_removes_most_wins() -> None:
    played = probe()
    mic = _room(played, 0.3)
    shares = {"aec3": 0.99, "dtln": 0.9, "voxa": 0.5}
    cal = evaluate(mic, played, factory=lambda m: Subtract(shares[m]))
    assert cal.best_mode == "aec3"
    assert cal.erle_db["aec3"] == pytest.approx(40.0, abs=0.5)
    assert cal.erle_db["voxa"] < cal.erle_db["dtln"] < cal.erle_db["aec3"]
    assert "AEC3" in cal.summary() and "40 dB" in cal.summary()


def test_a_tie_goes_to_the_preferred_mode() -> None:
    played = probe()
    mic = _room(played, 0.3)
    shares = {"aec3": 0.9, "dtln": 0.9001, "voxa": 0.5}
    assert evaluate(mic, played, factory=lambda m: Subtract(shares[m])).best_mode == "aec3"


def test_unavailable_cancellers_are_skipped() -> None:
    played = probe()
    mic = _room(played, 0.3)
    cal = evaluate(mic, played, factory=lambda m: Subtract(0.9) if m == "voxa" else None)
    assert cal.best_mode == "voxa" and set(cal.erle_db) == {"voxa"}


def test_a_silent_microphone_says_so() -> None:
    played = probe()
    cal = evaluate(np.zeros(played.size + RATE, dtype=np.float32), played, factory=lambda m: Subtract(0.9))
    assert cal.best_mode == "" and "did not hear" in cal.note


def test_the_real_aec3_removes_echo_from_a_simulated_room() -> None:
    from voxa import anc

    if not anc.aec3_available():
        pytest.skip("pywebrtc-audio not installed")
    played = probe()
    mic = _room(played, 0.25)
    cal = evaluate(mic, played, modes=("aec3",))
    assert cal.best_mode == "aec3"
    assert cal.erle_db["aec3"] > 10.0


def test_the_result_is_kept_per_pair() -> None:
    cal = Calibration("hdmi -> usb mic", 120.0, "aec3", {"aec3": 31.2, "voxa": 7.0}, -20.0)
    data = cal.as_dict()
    assert data["best_mode"] == "aec3" and data["erle_db"]["aec3"] == 31.2 and "measured" in data
    assert hearingcal.pair_key("hdmi", "usb mic") == "hdmi -> usb mic"


def test_play_and_record_uses_the_sound_servers_tools(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    started: list[list[str]] = []

    class Recorder:
        def __init__(self, cmd, **_kw):
            started.append(cmd)
            import io

            self.stdout = io.BytesIO((np.ones(1600, dtype="<i2") * 1000).tobytes())

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    played: list[list[str]] = []
    monkeypatch.setattr(hearingcal.time, "sleep", lambda s: None)
    out = hearingcal.play_and_record(
        probe(seconds=0.2), "alsa_input.usb", popen=Recorder, run=lambda cmd, **k: played.append(cmd)
    )
    assert any("parecord" in c for c in started[0]) and "--device=alsa_input.usb" in started[0]
    assert any("paplay" in c for c in played[0])
    assert out.size == 1600 and out[0] == pytest.approx(1000 / 32768, rel=1e-3)
    assert not list((tmp_path / "voxa").glob("*.wav")), "the probe file was left behind"

    # In a Flatpak the host's player only sees the app's own folder there, and a failure is told.
    monkeypatch.setenv("FLATPAK_ID", "io.github.crhy.voxa")

    def refuse(cmd, **_kw):
        played.append(cmd)
        return types.SimpleNamespace(returncode=1)

    with pytest.raises(OSError, match="could not be played"):
        hearingcal.play_and_record(probe(seconds=0.2), None, popen=Recorder, run=refuse)
    assert played[-1][-1].startswith(str(tmp_path / "app" / "io.github.crhy.voxa"))

    class Silent(Recorder):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            self.stdout.read()

    monkeypatch.setattr(hearingcal, "RECORDER_START_SECONDS", 0.05)
    with pytest.raises(OSError, match="delivered no sound"):
        hearingcal.play_and_record(probe(seconds=0.2), None, popen=Silent, run=refuse)
