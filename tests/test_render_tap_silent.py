"""Issue #72, task v11 step 2: the render tap can attach yet read SILENT.

The v09 live run had the reference reading silent on the real flatpak sink even while Voxa spoke
(``reference active by definition while speaking: silent tap, abstain``), so no words over her
could ever become ``user`` and real barge-ins were dead. v08's test passed only because it ran
with ``GST_AUDIOSINK=fakesink``; the installed bundle uses a real PulseAudio sink and the tap
there did not feed the reference.

This is the pure-Python half of that cause: the render timeline records what the tap handed it,
and ``turn_stats`` reports the tap's own loudness. A reply with samples but a near-zero peak is
exactly the silent tap the live check must catch - and it must not be mistaken for a real, loud
reference.
"""


import threading

import numpy as np

from voxa.timeline import RenderTimeline


def _tone(seconds: float, level: float, rate: int = 16000) -> np.ndarray:
    n = int(seconds * rate)
    t = np.arange(n) / rate
    return (level * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silent(seconds: float, rate: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.float32)


def test_silent_reply_is_reported_as_a_silent_tap():
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0])
    timeline.open_turn()
    for _ in range(5):
        clock[0] += 0.3
        timeline.submit(_silent(0.3), generation="g", path="tts-file")
    stats = timeline.turn_stats()
    assert stats is not None
    assert stats["samples"] > 0, "the tap attached and recorded audio"
    assert stats["peak"] < 1e-3, "the recorded audio is silent"


def test_loud_reply_is_not_reported_silent():
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0])
    timeline.open_turn()
    for _ in range(5):
        clock[0] += 0.3
        timeline.submit(_tone(0.3, 0.2), generation="g", path="tts-file")
    stats = timeline.turn_stats()
    assert stats is not None
    assert stats["peak"] > 1e-3, "a real reference is loud, so she is not answered by herself"


def test_one_silent_piece_among_loud_ones_is_still_loud():
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0])
    timeline.open_turn()
    clock[0] += 0.3
    timeline.submit(_tone(0.3, 0.3), generation="g", path="tts-file")
    clock[0] += 0.3
    timeline.submit(_silent(0.3), generation="g", path="tts-file")
    clock[0] += 0.3
    timeline.submit(_tone(0.3, 0.3), generation="g", path="tts-file")
    stats = timeline.turn_stats()
    assert stats["peak"] > 1e-3, "a gap between pieces must not make the whole reply read silent"


# --- issue #183: the foreign set is bounded and the layout change is atomic -----------------------


def test_foreign_set_is_pruned_with_the_generations_it_belongs_to():
    """Issue #183: ``_foreign`` used to grow without bound - ``mark_foreign`` added to it but
    nothing ever removed an entry. It is now pruned together with the generation it belongs to,
    the same way ``_generations`` and ``_order`` are evicted past the 64-entry window."""
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0])
    for i in range(8):
        generation = f"g{i}"
        timeline.open(generation, "tts-file")
        timeline.mark_foreign(generation)
    assert len(timeline._foreign) == 8
    # Open enough NEW generations to push the eight foreign ones out of the tracking window.
    for i in range(8, 80):
        timeline.open(f"g{i}", "tts-file")
    assert len(timeline._foreign) == 0, "every foreign marker was evicted with its generation"
    assert not timeline.is_foreign("g0")
    # A foreign marker on a generation that is STILL tracked survives.
    timeline.mark_foreign("g79")
    assert timeline.is_foreign("g79")


def test_a_layout_change_in_submit_restarts_the_epoch_without_deadlocking():
    """Issue #183: submit() takes the timeline lock and the channel-layout check inside it calls
    new_epoch(), which takes the SAME lock - so the lock is reentrant and the two are one atomic
    step. A stereo reply on a mono timeline must restart the epoch at the new layout (and the
    chunk must land), not deadlock and not lose the reference."""
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0], channels=1)
    timeline.open_turn()
    timeline.open("g", "tts-file")
    epoch_before = timeline.epoch
    stereo = np.zeros((1600, 2), dtype=np.float32)

    result: list = []
    done = threading.Event()

    def submit_stereo():
        result.append(timeline.submit(stereo, generation="g", path="tts-file"))
        done.set()

    worker = threading.Thread(target=submit_stereo, daemon=True)
    worker.start()
    # A non-reentrant lock would hang here; the join timeout turns that into a clean failure.
    assert done.wait(timeout=5.0), "submit deadlocked on the layout change (non-reentrant lock?)"
    chunk = result[0]
    assert chunk is not None
    assert timeline.epoch == epoch_before + 1, "the layout change restarted the epoch"
    assert timeline.channels == 2, "the timeline now carries the layout the sink really got"
    assert chunk.epoch == timeline.epoch and chunk.channels == 2


def test_snapshot_reads_the_epoch_ring_and_counters_as_one_state():
    """Issue #183: snapshot() used to read the epoch, the ring and the counters piece by piece
    while the tap could move on. It now takes the lock once, so the numbers all describe the
    same moment - here, a timeline that has recorded exactly one 0.1 s reply."""
    clock = [0.0]
    timeline = RenderTimeline(sample_rate=16000, clock=lambda: clock[0], channels=1)
    timeline.open_turn()
    timeline.open("g", "tts-file")
    clock[0] += 0.1
    timeline.submit(_tone(0.1, 0.3), generation="g", path="tts-file")
    snap = timeline.snapshot()
    assert snap["channels"] == timeline.channels
    assert snap["total_samples"] == timeline.ring.total == 1600
    assert snap["anchors"] == len(timeline._anchors) == 1
    assert snap["epoch"] == timeline.epoch
    assert snap["generations"] == len(timeline._generations) == 1
    assert snap["submitted"] == 1600
