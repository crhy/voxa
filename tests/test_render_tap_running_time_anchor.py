"""Render anchors use real Gst sample timestamps, mapped into the capture clock."""

from __future__ import annotations

from types import SimpleNamespace

import gi
import numpy as np
import pytest

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from voxa.timeline import FixedSinkClock, RenderTimeline, _tap_callback  # noqa: E402

Gst.init(None)
RATE = 16000


class TapSink:
    """Only the device clock is fake; buffer, segment and caps are real Gst objects."""

    def __init__(self, pts, *, base=1000 * Gst.SECOND, device_now=1000 * Gst.SECOND,
                 latency=0, segment_start=0, segment_base=0, time_segment=True, signal=None):
        pcm = np.full(320, 0.25, dtype="<f4") if signal is None else np.asarray(signal, dtype="<f4")
        buffer = Gst.Buffer.new_wrapped(pcm.tobytes())
        buffer.pts = pts
        segment = Gst.Segment.new()
        segment.init(Gst.Format.TIME if time_segment else Gst.Format.BYTES)
        segment.start = segment_start
        segment.base = segment_base
        caps = Gst.Caps.from_string(f"audio/x-raw,format=F32LE,channels=1,rate={RATE}")
        self.sample = Gst.Sample.new(buffer, caps, segment, None)
        self.parent = SimpleNamespace(
            get_parent=lambda: None, get_base_time=lambda: base,
            get_configured_latency=lambda: latency,
            get_latency=lambda: Gst.CLOCK_TIME_NONE,
            get_clock=lambda: SimpleNamespace(get_time=lambda: device_now),
        )

    def emit(self, _signal):
        return self.sample

    def get_parent(self):
        return self.parent


def tap(sink, timeline=None):
    if timeline is None:
        timeline = RenderTimeline(sample_rate=RATE, clock=lambda: 900.0)
        timeline.open("g1", "tts-stream")
    callback = _tap_callback(timeline, "g1", "tts-stream", Gst, FixedSinkClock(0.05))
    assert callback(sink) == Gst.FlowReturn.OK
    return timeline


def test_anchor_is_the_buffer_running_time_on_the_device_clock():
    # Device clock is 1000 s, capture's monotonic clock 900 s: compare durations,
    # never their absolute origins. The first sample is scheduled 250 ms later.
    timeline = tap(TapSink(250_000_000))
    assert timeline._anchors[-1].audible_at == pytest.approx(900.25)
    assert timeline.total == 320


def test_anchor_falls_back_to_the_sink_clock_when_running_time_is_unset():
    timeline = tap(TapSink(Gst.CLOCK_TIME_NONE))
    assert timeline._anchors[-1].audible_at == pytest.approx(900.05)


def test_anchor_is_monotonic_across_buffers():
    timeline = None
    for i in range(4):
        timeline = tap(TapSink(250_000_000 + i * 20_000_000), timeline)
    assert [c.audible_at for c in timeline._anchors] == pytest.approx([900.25, 900.27, 900.29, 900.31])


def test_automatic_pipeline_latency_uses_the_configured_value_without_fallback():
    pipeline = Gst.parse_launch(
        "audiotestsrc num-buffers=1 samplesperbuffer=320 ! "
        "audio/x-raw,format=F32LE,channels=1,rate=16000 ! "
        "appsink name=tap emit-signals=true sync=false"
    )
    if not hasattr(pipeline, "get_configured_latency"):
        pytest.skip("configured latency API requires GStreamer 1.24")
    timeline = RenderTimeline(sample_rate=RATE)
    timeline.open("g1", "tts-stream")
    fallback_calls = []

    class Fallback:
        def latency(self):
            fallback_calls.append(True)
            return 0.05

    sink = pipeline.get_by_name("tap")
    sink.connect("new-sample", _tap_callback(timeline, "g1", "tts-stream", Gst, Fallback()))
    try:
        assert pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
        message = pipeline.get_bus().timed_pop_filtered(5 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        assert message is not None and message.type == Gst.MessageType.EOS
        assert pipeline.get_latency() == Gst.CLOCK_TIME_NONE
        assert pipeline.get_configured_latency() == 0
        assert timeline.total == 320
        assert not fallback_calls
    finally:
        pipeline.set_state(Gst.State.NULL)


def test_older_pipeline_can_use_an_explicit_requested_latency():
    sink = TapSink(250_000_000)
    del sink.parent.get_configured_latency
    sink.parent.get_latency = lambda: 80_000_000
    timeline = tap(sink)
    assert timeline._anchors[-1].audible_at == pytest.approx(900.33)
