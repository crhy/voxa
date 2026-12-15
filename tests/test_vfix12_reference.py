"""Regression coverage for the reference timing and power findings of December 14."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_render_tap_running_time_anchor import Gst, TapSink, tap

from voxa.pipeline_mixin import VoicePipelineMixin
from voxa.timeline import RenderTimeline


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
