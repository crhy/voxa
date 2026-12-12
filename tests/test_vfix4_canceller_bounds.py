"""vfix4: the echo canceller's off-by-one at the reference-history edge.

rc6 (release/0.1.12 @ 1be9552a) logged at startup "WARNING echo canceller failed; using raw
microphone: index 4162 is out of bounds for axis 0 with size 4162" from ``_mix_or_passthrough``:
a signed delay (the exact lock's negative travel - the v11d chirp measured -33.6..-34.6 ms)
points ``EchoCanceller._shifted_ref`` past the end of the reference history, and the read
indexed one past the padded array. One failed chunk also disabled the canceller for the whole
session; these tests hold the fixed contract: the read is total (silence past the produced
edge), and a bad chunk retries on later chunks instead of killing the session's echo path.
"""

from __future__ import annotations

import logging

import numpy as np

from voxa.anc import EchoCanceller
from voxa.audio import CANCELLER_FAILURE_LIMIT, AudioCapture, ReferenceRing, clean_chunk, mix_chunk


class FakeCanceller:
    """A canceller that fails its first ``failures`` calls, then returns the mic unchanged."""

    def __init__(self, failures: int = 0, continuous: bool = False) -> None:
        self.failures = failures
        self.continuous = continuous
        self.calls = 0
        self.seen_ref = None

    def process(self, mic, ref):
        self.calls += 1
        self.seen_ref = np.asarray(ref, dtype=np.float32)
        if self.calls <= self.failures:
            raise RuntimeError("boom")
        return mic


def _mic_bytes(n: int) -> bytes:
    return (np.arange(n, dtype="<i2")).tobytes()


def _tone(samples: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(samples)
    return (np.sin(t * 0.05 + phase) * 0.5).astype(np.float32)


# --- the off-by-one itself: reads at and past the reference history's produced edge ---------

def test_negative_offset_from_the_first_block_reads_silence_not_crash():
    canceller = EchoCanceller()
    canceller.set_offset(-720)  # the v11d chirp's -45 ms travel, as ExactDelayLock hands it over
    out = canceller.process(_tone(160), _tone(160, 0.3))
    assert out.size == 160
    assert np.all(np.isfinite(out))


def test_rc6_shape_negative_offset_after_25_whole_blocks():
    """The exact rc6 crash: 25 blocks at offset 0, then a negative offset, then one block.

    The history is 4160 samples (26 x 160) at the crash; the old read indexed padded[4162] of
    a 4162-entry array - "index 4162 is out of bounds for axis 0 with size 4162".
    """
    canceller = EchoCanceller()
    mic = _tone(4160)
    ref = _tone(4160, 0.3)
    canceller.process(mic[:4000], ref[:4000])  # 25 whole blocks, offset 0: no crash, history 4000
    canceller.set_offset(-720)
    out = canceller.process(mic[4000:], ref[4000:])  # the 26th block: history reaches 4160
    assert out.size == 160
    assert np.all(np.isfinite(out))


def test_fractional_negative_anchor_from_the_lock():
    """ExactDelayLock.observe style: set_offset(int(round(locked)), 0.0, locked, ...) with locked
    fractional and negative - the interpolated-anchor path, not the plain integer one."""
    canceller = EchoCanceller()
    canceller.set_offset(-720, 0.0, -720.4, 0.0, -720.4)
    out = canceller.process(_tone(320), _tone(320, 0.3))
    assert out.size == 320
    assert np.all(np.isfinite(out))


def test_max_lag_at_the_window_edge_reads_silence():
    """The delay at the search maximum (400 ms = 6400 samples) with a short history: every read
    points before the stream began - silence, never an out-of-bounds index."""
    canceller = EchoCanceller()
    canceller.set_offset(6400)
    out = canceller.process(_tone(480), _tone(480, 0.3))
    assert out.size == 480
    assert np.all(np.isfinite(out))


def test_shifted_ref_interpolation_still_works_in_range():
    """The fix must not change an in-range read: a fractional positive offset still interpolates
    two neighbouring history samples (the anchor form ExactDelayLock.observe hands over)."""
    canceller = EchoCanceller()
    canceller._ref_hist = np.arange(10, dtype=np.float32)  # covers positions 0..9
    canceller._pos = 5
    canceller.set_offset(2, 0.0, 2.5, 0.0, 2.5)  # fractional read at 2.5
    got = canceller._shifted_ref(5)  # reads positions 2.5..6.5 of the history
    assert got.size == 5
    assert np.allclose(got, [2.5, 3.5, 4.5, 5.5, 6.5])


def test_shifted_ref_past_the_produced_edge_is_silence():
    canceller = EchoCanceller()
    canceller._ref_hist = np.arange(10, dtype=np.float32)
    canceller._pos = 5
    canceller.set_offset(-3.0)  # reads positions 8..12: 8 and 9 exist, 10..12 not produced yet
    got = canceller._shifted_ref(5)
    assert got.size == 5
    assert np.array_equal(got[:3], [8.0, 9.0, 0.0])  # past the produced edge reads silence
    assert np.array_equal(got[3:], [0.0, 0.0])


# --- ring / mix_chunk edge shapes (window exactly the buffer, produced edge, odd counts) ----

def test_window_exactly_the_buffer_length_and_the_produced_edge():
    ring = ReferenceRing(100)
    ring.append(np.arange(100, dtype=np.float32))
    assert np.array_equal(ring.window(0, 100), np.arange(100, dtype=np.float32))  # == buffer
    assert np.array_equal(ring.window(97, 3), np.arange(97, 100, dtype=np.float32))  # odd tail
    assert not np.any(ring.window(100, 5))  # the ring's produced edge: nothing produced yet
    assert not np.any(ring.window(105, 3))  # past the produced edge


def test_mix_chunk_at_the_produced_edge_pads_and_keeps_the_shape():
    ring = ReferenceRing(100)
    ring.append(np.arange(100, dtype=np.float32))
    fake = FakeCanceller(continuous=True)  # continuous: no silent-reference bypass, the shape lands
    out = mix_chunk(_mic_bytes(7), ring, ring.total, fake)  # odd count, counter at the produced edge
    assert fake.seen_ref is not None
    assert fake.seen_ref.size == 7
    assert not np.any(fake.seen_ref)
    assert out == _mic_bytes(7)


def test_clean_chunk_odd_and_even_counts_pass_the_right_shape():
    fake = FakeCanceller(continuous=True)
    for n in (5, 6):  # odd and even
        raw = _mic_bytes(n)
        out = clean_chunk(raw, np.zeros(n, dtype=np.float32), fake)
        assert fake.seen_ref is not None
        assert fake.seen_ref.size == n
        assert out == raw


def test_process_with_chunk_sizes_that_are_not_multiples_of_the_block():
    canceller = EchoCanceller()
    # vbugs1: process() returns exactly as many samples as it was given (the Aec3 contract)
    out = canceller.process(_tone(161), _tone(161, 0.3))  # odd: one block + one carried sample
    assert out.size == 161
    out = canceller.process(_tone(159), _tone(159, 0.3))  # odd: the carried sample + 158 more
    assert out.size == 159
    out = canceller.process(_tone(1), _tone(1, 0.3))  # single sample: no whole block yet
    assert out.size == 1


# --- resilience: one bad chunk must not turn the canceller off for good ----------------------

def _capture_with(failures: int) -> tuple[AudioCapture, FakeCanceller]:
    cap = AudioCapture()
    fake = FakeCanceller(failures, continuous=True)
    cap.canceller = fake
    cap._ref_ring = ReferenceRing(100)
    cap._ref_ring.append(np.arange(50, dtype=np.float32))
    cap._canceller_enabled = True
    return cap, fake


def test_one_bad_chunk_returns_raw_and_the_canceller_stays_alive(caplog):
    cap, fake = _capture_with(failures=1)
    raw = _mic_bytes(8)
    with caplog.at_level(logging.WARNING, logger="voxa.audio"):
        out = cap._mix_or_passthrough(raw)
    assert out == raw  # the failed chunk passes through raw
    assert cap._canceller_enabled is True  # NOT off for the session: the next chunk retries
    assert cap._canceller_failures == 1
    assert any("echo canceller failed" in r.message for r in caplog.records)
    out = cap._mix_or_passthrough(raw)  # second chunk: the canceller works again
    assert fake.calls == 2
    assert cap._canceller_enabled is True
    assert cap._canceller_failures == 0  # a success resets the consecutive count


def test_canceller_gives_up_only_after_many_consecutive_failures(caplog):
    cap, fake = _capture_with(failures=10 ** 9)  # every chunk fails
    raw = _mic_bytes(8)
    with caplog.at_level(logging.WARNING, logger="voxa.audio"):
        for _ in range(CANCELLER_FAILURE_LIMIT - 1):
            cap._mix_or_passthrough(raw)
        assert cap._canceller_enabled is True  # still retrying below the limit
        cap._mix_or_passthrough(raw)  # the LIMIT-th consecutive failure
    assert cap._canceller_enabled is False  # given up for this session
    assert cap._canceller_failures == CANCELLER_FAILURE_LIMIT
    failures = [r for r in caplog.records if "using raw microphone" in r.message]
    gave_up = [r for r in caplog.records if "in a row" in r.message]
    assert len(failures) == 1  # logged once, not once per chunk
    assert len(gave_up) == 1  # the give-up is logged once
    cap._mix_or_passthrough(raw)  # after the give-up: no more attempts, no more logs
    assert fake.calls == CANCELLER_FAILURE_LIMIT
    assert len([r for r in caplog.records if "echo canceller" in r.message]) == 2


def test_a_success_between_failures_restarts_the_count():
    cap, fake = _capture_with(failures=2)
    raw = _mic_bytes(8)
    cap._mix_or_passthrough(raw)
    cap._mix_or_passthrough(raw)
    assert cap._canceller_failures == 2
    cap._mix_or_passthrough(raw)  # the third chunk succeeds (fake.failures = 2)
    assert cap._canceller_enabled is True
    assert cap._canceller_failures == 0
    fake.failures = 10 ** 9  # now every chunk fails again
    for _ in range(CANCELLER_FAILURE_LIMIT - 1):
        cap._mix_or_passthrough(raw)
    assert cap._canceller_enabled is True  # the count restarted: not given up yet
    cap._mix_or_passthrough(raw)
    assert cap._canceller_enabled is False