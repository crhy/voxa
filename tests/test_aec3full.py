"""AEC3 with its config reachable (crhy/voxa#72): the shim's Python side.

Needs native/aec3full/libvoxa_aec3full.so (``WAP_SRC=... native/aec3full/build.sh``) or the
Flatpak's /app/lib copy; skipped where neither exists.
"""

from __future__ import annotations

import numpy as np
import pytest

from voxa import aec3full

pytestmark = pytest.mark.skipif(not aec3full.aec3full_available()[0], reason="no AEC3-full shim built here")


def _room(seconds: float = 4.0, delay: int = 800, seed: int = 0):
    rng = np.random.default_rng(seed)
    ref = (0.2 * rng.standard_normal(int(16000 * seconds))).astype(np.float32)
    mic = np.zeros_like(ref)
    mic[delay:] = 0.5 * ref[:-delay]
    return mic, ref


def _run(canceller, mic, ref, chunk: int):
    out = np.concatenate([canceller.process(mic[i : i + chunk], ref[i : i + chunk]) for i in range(0, mic.size, chunk)])
    assert out.size == mic.size
    return out


@pytest.mark.parametrize("chunk", [160, 1600, 1000, 333])
def test_any_chunk_size_comes_back_the_same_size_and_echo_goes(chunk: int) -> None:
    mic, ref = _room()
    c = aec3full.Aec3FullCanceller(claim=False)
    out = _run(c, mic, ref, chunk)
    tail = slice(32000, None)
    erle = 10 * np.log10(np.mean(mic[tail] ** 2) / max(np.mean(out[tail] ** 2), 1e-20))
    assert erle > 20.0
    c.close()


def test_the_shipping_config_is_webrtcs_double_talk_tuning() -> None:
    assert "dne.enr_threshold" in aec3full.DEFAULT_CONFIG
    c = aec3full.Aec3FullCanceller(claim=False)
    assert c.config == aec3full.DEFAULT_CONFIG
    assert c.export_state()["config"] == aec3full.DEFAULT_CONFIG
    c.close()


def test_an_unknown_config_key_is_an_error_not_silence() -> None:
    with pytest.raises(ValueError, match="unknown config key"):
        aec3full.Aec3FullCanceller(config="dne.enr_threshold=0.1;no.such.key=1", claim=False)


def test_the_capture_path_interface_is_complete() -> None:
    c = aec3full.Aec3FullCanceller(claim=False)
    mic, ref = _room(seconds=1.0)
    c.process(mic, ref)
    assert c.delay_samples == 0
    assert c.residual_power_db < c.mic_power_db
    assert -120.0 <= c.echo_explained_db <= 0.0
    c.set_clock_drift(True)
    assert c.has_clock_drift
    c.note_double_talk(100.0)
    c.set_delay(10)
    c.reset()
    c.close()


def test_the_live_aec3_mode_uses_the_full_config_build() -> None:
    from voxa.window import MainWindow

    live = MainWindow._live_aec3()
    assert isinstance(live, aec3full.Aec3FullCanceller)
    live.close()
