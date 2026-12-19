"""Synthetic tests for voxa/refmask.py reference masking."""

from __future__ import annotations

import numpy as np

from voxa.refmask import ReferenceMask, user_present

SR = 16000


def make_ref(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) * 0.1).astype(np.float32)


def echo_only(n: int, delay: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    ref = make_ref(n, seed)
    mic = np.zeros(n, dtype=np.float32)
    mic[delay:] = ref[: n - delay]
    return mic, ref


def with_user_tone(n: int, delay: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    mic, ref = echo_only(n, delay, seed)
    t = np.arange(n) / SR
    tone = 0.5 * np.sin(2.0 * np.pi * 2500.0 * t)
    mic = mic + tone.astype(np.float32)
    return mic, ref


def energy(x: np.ndarray) -> float:
    return float(np.mean(np.asarray(x, dtype=np.float64) ** 2))


def test_silent_reference_bit_identical():
    n = 4 * SR
    mic = (np.random.default_rng(1).standard_normal(n) * 0.05).astype(np.float32)
    ref = np.zeros(n, dtype=np.float32)
    mask = ReferenceMask()
    out = mask.process(mic, ref)
    assert np.array_equal(out, mic)


def test_echo_only_is_reduced():
    n = 4 * SR
    mic, ref = echo_only(n, 100)
    mask = ReferenceMask()
    out = mask.process(mic, ref)
    assert energy(out) < 0.5 * energy(mic)


def test_user_tone_is_preserved():
    n = 4 * SR
    mic, ref = with_user_tone(n, 100)
    mask = ReferenceMask()
    out = mask.process(mic, ref)
    assert energy(out) > 0.5 * energy(mic)


def test_user_present_with_tone():
    n = 4 * SR
    mic, ref = with_user_tone(n, 100)
    mask = ReferenceMask()
    mask.process(mic, ref)
    assert user_present(mask)


def test_user_absent_echo_only():
    n = 4 * SR
    mic, ref = echo_only(n, 100)
    mask = ReferenceMask()
    mask.process(mic, ref)
    assert not user_present(mask)


def test_history_buffers_stay_bounded_over_a_long_session():
    """Issue #154: the mic/ref/out history is a BOUNDED ring carrying an absolute offset, so a
    long session no longer concatenates its whole history (the buffers used to grow with the
    session) and the lag estimate no longer FFTs a buffer that grows with the session. The ring
    stays at its bound no matter how much audio is fed."""
    n = 30 * SR  # 30 s: far longer than one ring segment
    mic, ref = echo_only(n, 100)
    mask = ReferenceMask()
    assert mask._ring_cap < n // 5  # the bound is a bounded ~4 s window, not the session
    chunk = SR // 50  # 20 ms, what the live capture path delivers
    for s in range(0, n, chunk):
        mask.process(mic[s:s + chunk], ref[s:s + chunk])
        assert len(mask.mic_buf) == mask._ring_cap
        assert len(mask.ref_buf) == mask._ring_cap
        assert len(mask.out_num) == mask._ring_cap
        assert len(mask.out_den) == mask._ring_cap
    # the fill counters saturate at the bound, they do not keep counting up the session
    assert mask._mic_n == mask._ring_cap and mask._ref_n == mask._ring_cap
