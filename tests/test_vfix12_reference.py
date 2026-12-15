"""Regression coverage for the reference timing and power findings of December 14, and the
reference-health episodes of issue #72 / task vfix12."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_align_exact import CHUNK, SR, _feed, broadband, echo_at
from test_render_tap_running_time_anchor import RATE, Gst, TapSink, tap

from voxa.align import ExactDelayLock
from voxa.pipeline_mixin import VoicePipelineMixin
from voxa.refhealth import MISSING_SECONDS, SILENCE_FLOOR, ReferenceHealth
from voxa.timeline import ECHO_TAIL_SECONDS, RenderTimeline


def test_configured_sink_latency_is_included_once():
    timeline = tap(TapSink(250_000_000, latency=80_000_000))
    assert timeline._anchors[-1].audible_at == pytest.approx(900.33)


def test_segment_seek_and_base_are_applied():
    timeline = tap(TapSink(2 * Gst.SECOND, segment_start=Gst.SECOND, segment_base=500_000_000))
    assert timeline._anchors[-1].audible_at == pytest.approx(901.5)


@pytest.mark.parametrize("kwargs", [
    {"base": Gst.CLOCK_TIME_NONE}, {"device_now": Gst.CLOCK_TIME_NONE},
    {"latency": Gst.CLOCK_TIME_NONE}, {"time_segment": False},
    {"segment_start": Gst.SECOND},
])
def test_invalid_clock_or_segment_uses_latency_fallback(kwargs):
    timeline = tap(TapSink(250_000_000, **kwargs))
    assert timeline._anchors[-1].audible_at == pytest.approx(900.05)


def test_explicit_playback_gaps_are_preserved():
    timeline = tap(TapSink(250_000_000))
    tap(TapSink(500_000_000), timeline)
    assert [c.audible_at for c in timeline._anchors] == pytest.approx([900.25, 900.5])
    assert not timeline.reference_window(mic_start=900.28, length=320).any()
    assert np.allclose(timeline.reference_window(mic_start=900.5, length=320), 0.25)


def test_reference_window_crossing_gap_has_samples_only_when_playing():
    timeline = RenderTimeline(sample_rate=1000, clock=lambda: 10.)
    timeline.open("g", "tts-stream")
    timeline.submit(np.ones(20), generation="g", path="tts-stream", now=10.)
    timeline.submit(np.full(20, 2.), generation="g", path="tts-stream", now=10.05)
    expected = np.r_[np.ones(10), np.zeros(30), np.full(20, 2.), np.zeros(10)]
    assert np.array_equal(timeline.reference_window(mic_start=10.01, length=70), expected)
    assert np.array_equal(timeline.reference_window(mic_start=10.11, length=70, echo_travel=.1), expected)


@pytest.mark.parametrize("power, expected", [(0.01, -20.), (0., -140.)])
def test_echo_health_reports_decibels_not_linear_power(power, expected):
    events = []
    state = SimpleNamespace(
        speech=SimpleNamespace(timeline=None, tap={}),
        audio=SimpleNamespace(echo_measurements=lambda: (power, None, None), delay_frac=0.,
                              echo_travel_ms=lambda: None, delay_confident=False,
                              delay_degraded=False, pilot_prominence=None),
        _echo_health_sum=[0., 0., 0., 0], _reply_end_noted=False,
        _hearing=SimpleNamespace(reply_ended=lambda: None), conversation=None,
        _barge_trace=lambda event, **fields: events.append((event, fields)),
        # Issue #69: _note_reply_end also closes the turn's stage journal; this test
        # measures echo health, so the stage close is a no-op here.
        _stage_reply_end=lambda: None,
    )
    VoicePipelineMixin._note_reply_end(state)
    health = next(fields for event, fields in events if event == "echo-health")
    assert health["reference_db"] == expected


class FakeClock:
    """Injectable monotonic clock: tests move time by hand instead of sleeping."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_reference_health_fires_once_after_three_missing_seconds_while_speaking():
    clock = FakeClock()
    health = ReferenceHealth(clock=clock)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(MISSING_SECONDS - .1)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(.1)
    assert health.note(speaking=True, reference_alive=False) is True
    assert health.note(speaking=True, reference_alive=False) is False


def test_reference_health_recovers_when_the_reference_returns():
    clock = FakeClock()
    health = ReferenceHealth(clock=clock)
    health.note(speaking=True, reference_alive=False)
    clock.advance(2.)
    health.note(speaking=True, reference_alive=True)
    clock.advance(2.5)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(MISSING_SECONDS)
    assert health.note(speaking=True, reference_alive=False) is True


def test_reference_health_silence_outside_a_reply_never_accumulates():
    clock = FakeClock()
    health = ReferenceHealth(clock=clock)
    clock.advance(MISSING_SECONDS * 2)
    assert health.note(speaking=False, reference_alive=False) is False
    assert health.note(speaking=True, reference_alive=False) is False


@pytest.mark.parametrize("tap_state, stats, live, expected", [
    ({"attached": False, "error": "no render tap"}, {"samples": 512, "peak": .4}, True, False),
    ({"attached": True}, None, False, False),
    ({"attached": True}, {"samples": 0, "peak": 0.}, True, False),
    ({"attached": True}, {"samples": 512, "peak": 0.}, True, False),
    ({"attached": True}, {"samples": 512, "peak": SILENCE_FLOOR / 2}, True, False),
    ({"attached": True}, {"samples": 512, "peak": SILENCE_FLOOR}, True, True),
    ({"attached": True}, {"samples": 512, "peak": .4}, True, True),
    # A reply that rendered audibly and then stopped: the turn's cumulative samples and peak
    # stay healthy forever, so only the freshness of the turn separates this from a healthy
    # reference. Task vx152a (issue #152).
    ({"attached": True}, {"samples": 512, "peak": .4}, False, False),
])
def test_reference_alive_requires_a_tap_and_an_audible_turn(tap_state, stats, live, expected):
    timeline = None if stats is None else SimpleNamespace(
        turn_stats=lambda: stats, turn_is_live=lambda: live)
    state = SimpleNamespace(speech=SimpleNamespace(tap=tap_state), render_timeline=timeline)
    assert VoicePipelineMixin._reference_alive(state) is expected


def test_a_scheduled_gap_inside_a_live_turn_keeps_the_reference_alive():
    timeline = RenderTimeline(sample_rate=1000, clock=lambda: 10.)
    timeline.open_turn(now=10.)
    timeline.submit(np.ones(20), generation="g", path="tts-stream", now=10.)
    timeline.submit(np.ones(20), generation="g", path="tts-stream", now=10.05)
    stats = timeline.turn_stats()
    assert stats["samples"] == 40 and stats["peak"] == pytest.approx(1.)
    state = SimpleNamespace(speech=SimpleNamespace(tap={"attached": True}), render_timeline=timeline)
    assert VoicePipelineMixin._reference_alive(state)


def _audible_render(timeline, now: float) -> None:
    """One piece of a reply reaching the speakers at ``now`` (1 kHz, 20 ms, full scale)."""
    timeline.submit(np.ones(20), generation="g", path="tts-stream", now=now)


def test_a_reference_that_renders_then_stalls_is_reported_once():
    """The stall the cumulative numbers could not see (task vx152a, review 2026-12-14).

    The turn keeps its 40 samples and its full-scale peak for the rest of the reply, so a
    reference-health rule that reads those numbers alone would call this stall healthy forever.
    The freshness comes from the turn's scheduled playback: past the echo tail of the last
    audible piece the reference is no longer there, and the episode opens exactly as it does
    for a reference that never arrived.
    """
    clock = FakeClock(now=10.0)
    timeline = RenderTimeline(sample_rate=1000, clock=clock)
    timeline.open_turn(now=10.0)
    _audible_render(timeline, 10.0)
    _audible_render(timeline, 10.05)
    health = ReferenceHealth(clock=clock)
    state = SimpleNamespace(speech=SimpleNamespace(tap={"attached": True}),
                            render_timeline=timeline)

    clock.advance(1.0)  # 11.0: inside the echo tail of the last piece
    assert VoicePipelineMixin._reference_alive(state)
    clock.advance(1.0)  # 12.0: the tail passed and nothing more rendered
    assert stats_are_still_full(timeline)
    assert not VoicePipelineMixin._reference_alive(state)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(MISSING_SECONDS - .1)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(.1)
    assert health.note(speaking=True, reference_alive=False) is True
    clock.advance(1.0)
    assert health.note(speaking=True, reference_alive=False) is False


def stats_are_still_full(timeline):
    stats = timeline.turn_stats()
    assert stats["samples"] == 40
    assert stats["peak"] == pytest.approx(1.0)
    return stats


def test_a_stalled_reference_that_returns_again_reopens_the_episode():
    clock = FakeClock(now=10.0)
    timeline = RenderTimeline(sample_rate=1000, clock=clock)
    timeline.open_turn(now=10.0)
    _audible_render(timeline, 10.0)
    health = ReferenceHealth(clock=clock)
    state = SimpleNamespace(speech=SimpleNamespace(tap={"attached": True}),
                            render_timeline=timeline)
    clock.advance(2.0)  # 12.0: stalled past the echo tail
    assert health.note(speaking=True, reference_alive=VoicePipelineMixin._reference_alive(state)) \
        is False
    clock.advance(2.0)  # 14.0: playback resumes
    _audible_render(timeline, 14.0)
    assert VoicePipelineMixin._reference_alive(state)
    assert health.note(speaking=True, reference_alive=True) is False
    clock.advance(2.5)  # 16.5: and stalls again
    assert health.note(speaking=True, reference_alive=VoicePipelineMixin._reference_alive(state)) \
        is False
    clock.advance(MISSING_SECONDS)
    assert health.note(speaking=True, reference_alive=VoicePipelineMixin._reference_alive(state)) \
        is True


def test_the_end_of_a_reply_is_not_a_missing_reference():
    """Intentional silence: her reply is over, so a stale reference is the turn ending."""
    clock = FakeClock(now=10.0)
    timeline = RenderTimeline(sample_rate=1000, clock=clock)
    timeline.open_turn(now=10.0)
    _audible_render(timeline, 10.0)
    health = ReferenceHealth(clock=clock)
    state = SimpleNamespace(speech=SimpleNamespace(tap={"attached": True}),
                            render_timeline=timeline)
    clock.advance(ECHO_TAIL_SECONDS + MISSING_SECONDS * 2)
    assert not VoicePipelineMixin._reference_alive(state)
    assert health.note(speaking=False, reference_alive=False) is False
    assert health.note(speaking=False, reference_alive=False) is False


def test_a_reply_cancelled_mid_stall_does_not_report_the_reference():
    clock = FakeClock(now=100.0)
    health = ReferenceHealth(clock=clock)
    health.note(speaking=True, reference_alive=False)
    clock.advance(MISSING_SECONDS / 2)
    # Cancelled before the episode opened: the stall ends with the reply and is dropped, not
    # reported afterwards. The next reply starts the window over.
    assert health.note(speaking=False, reference_alive=False) is False
    clock.advance(MISSING_SECONDS * 2)
    assert health.note(speaking=False, reference_alive=False) is False
    health.reset()
    clock.advance(MISSING_SECONDS / 2)
    assert health.note(speaking=True, reference_alive=False) is False
    clock.advance(MISSING_SECONDS)
    assert health.note(speaking=True, reference_alive=False) is True


def _render_through_the_tap(ref):
    """Hand one real render to the tap in 20 ms Gst buffers, the way playback delivers it."""
    timeline = RenderTimeline(sample_rate=RATE, clock=lambda: 900.0)
    timeline.open("g1", "tts-stream")
    for i, lo in enumerate(range(0, len(ref) - CHUNK + 1, CHUNK)):
        tap(TapSink(250_000_000 + i * 20_000_000, signal=ref[lo:lo + CHUNK]), timeline)
    return timeline


def test_the_render_taps_reference_locks_the_known_travel():
    """Real Gst buffers, the window the timeline serves for them, and the shipping lock.

    The tap stamps each buffer with its own running time, so the reference the audio path hands
    the lock (voxa/audio.py ``_delay_lock``) is the render map's promise; the microphone here
    carries that same render 34 ms EARLIER than the promise - the sign and size the live chirp
    probe measured (task v11d: -33.6..-34.6 ms). The lock must find that travel from the two
    streams alone, with no seed and no synthetic reference.
    """
    travel_samples = -0.034 * SR
    ref = broadband(2 * SR, seed=152)
    timeline = _render_through_the_tap(ref)
    mic = echo_at(ref, lambda t: travel_samples)
    served = np.concatenate([timeline.reference_window(mic_start=900.25 + k / SR, length=CHUNK)
                             for k in range(0, len(ref) - CHUNK + 1, CHUNK)])
    # The tap carried the whole render: what the lock is handed is the render itself, at its
    # real positions, not a reconstruction of it.
    assert np.allclose(served, ref[:len(served)], atol=1e-6)
    lock = ExactDelayLock(sample_rate=SR)
    states = _feed(lock, served.astype(np.float64), mic)
    assert "lock" in states
    assert lock.delay_confident
    assert not lock.degraded
    assert lock.delay_frac == pytest.approx(travel_samples, abs=6.0)


def test_reference_missing_is_logged_once_per_episode_and_shown():
    events = []
    state = SimpleNamespace(
        speech=SimpleNamespace(tap={"attached": False, "error": "no render tap"}),
        _barge_trace=lambda event, **fields: events.append((event, fields)),
        _set_status=lambda text: events.append(("status", {"text": text})),
    )
    VoicePipelineMixin._note_reference_missing(state)
    VoicePipelineMixin._note_reference_missing(state)
    counts = [fields.get("count") for event, fields in events if event == "reference-missing"]
    assert counts == [1, 2]
    assert "Playback reference missing" in events[-1][1]["text"]
