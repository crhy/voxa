"""vbugs1: two echo-canceller bugs Claude found by reading voxa/anc.py.

BUG 1: ``_shifted_ref`` read one past the end of the reference history - rc6's startup error
"index 4162 is out of bounds for axis 0 with size 4162" (a 4160-sample history plus the two
pad samples). It fires whenever the read position runs past the reference history (the mic
ahead of the speaker reference, e.g. at startup). Positions past the end read as silence.

BUG 2: ``EchoCanceller.process`` returned only whole 160-sample BLOCKs and kept the remainder,
so its output was SHORTER than its input and EMPTY for a chunk below one block. The capture
path (``_mix_or_passthrough`` -> ``clean_chunk`` -> ``_residual_stage`` / ``_note_joint_frame``)
pairs the cleaned chunk with the full-length raw chunk: every call owes its caller its own
length, the contract :class:`voxa.anc.Aec3Canceller` keeps.
"""

import numpy as np
import pytest

from voxa.anc import EchoCanceller

SR = 16000


def test_shifted_ref_past_the_history_end_reads_silence():
    """rc6's startup crash: the microphone runs ahead of the reference history and the read
    lands exactly on its end, where ``padded[lo + 2]`` indexed one past the buffer."""
    c = EchoCanceller(sample_rate=SR)
    c._ref_hist = np.ones(4160, dtype=np.float64)
    c._ref_base = 0
    c._pos = 4160  # the mic is at the first sample the history does not hold
    out = c._shifted_ref(160)
    assert out.size == 160
    assert np.all(out == 0.0)


def test_shifted_ref_straddling_the_history_end_is_silence_beyond_it():
    """A read that starts inside the history and runs past its end interpolates what it has
    and reads silence past the end - never an error, never NaN."""
    c = EchoCanceller(sample_rate=SR)
    c._ref_hist = np.ones(4160, dtype=np.float64)
    c._ref_base = 0
    c._pos = 4155  # 5 samples inside the history, 155 past its end
    out = c._shifted_ref(160)
    assert out.size == 160
    assert np.all(np.isfinite(out))
    assert np.all(out[5:] == 0.0)


@pytest.mark.parametrize("size", [4000, 4162, 100, 160, 1])
def test_process_returns_exactly_its_input_length(size):
    """A chunk that is not a multiple of BLOCK still owes its caller its own length: no
    swallowed tail, no invented samples, for every chunk size the audio server hands it."""
    rng = np.random.default_rng(size)
    mic = rng.standard_normal(size).astype(np.float32)
    ref = rng.standard_normal(size).astype(np.float32)
    out = EchoCanceller(sample_rate=SR, delay=0).process(mic, ref)
    assert out.size == size


def test_process_owes_its_length_over_a_stream_of_random_chunk_sizes():
    """Over a stream of random chunk sizes the total output equals the total input: the
    remainder never disappears from one call and reappears, padded or shortened, in the next."""
    rng = np.random.default_rng(11)
    c = EchoCanceller(sample_rate=SR, delay=0)
    total_in = 0
    total_out = 0
    for _ in range(60):
        size = int(rng.integers(1, 4162))
        mic = rng.standard_normal(size).astype(np.float32)
        ref = rng.standard_normal(size).astype(np.float32)
        out = c.process(mic, ref)
        assert out.size == size
        total_in += size
        total_out += out.size
    assert total_out == total_in