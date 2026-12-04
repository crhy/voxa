"""vx09: ``reference_level()`` must follow what her OWN sink was handed.

rhY's live Flatpak session traced ``ref=0.000 echo=0.000`` on every reply-end line: her
own render is the echo reference (roadmap task 1) and the render tap fills the timeline
just fine, but ``_ref_level`` was written only by the monitor pipeline
(``_on_ref_sample``) — the pipeline own-render mode never opens. So the number
``window._maybe_barge_in`` hands the barge-in gate as ``ref_level01`` sat at 0, the gate's
energy floor against her own echo was off, and every reply stat read silent.

This drives the real tap callback (the faithful fake GStreamer of the companion test
``test_playback_reaches_sink_and_reference.py``) into the real timeline, then the real
capture path (``_mix_or_passthrough``), and proves the level rises and falls with the
audio the sink received.
"""

from __future__ import annotations

import time

import numpy as np

from test_playback_reaches_sink_and_reference import Gst as FakeGst
from test_playback_reaches_sink_and_reference import Pipeline, _wire

from voxa.anc import EchoCanceller
from voxa.audio import AudioCapture
from voxa.timeline import RenderTimeline, attach_render_tap

RATE = 16000
AMPLITUDE = 0.25


class _Structure:
    def has_field(self, name: str) -> bool:
        return name == "channels"

    def get_value(self, name: str) -> int:
        return 1


class _Caps:
    def get_structure(self, _index: int) -> _Structure:
        return _Structure()


class _Buffer:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def map(self, _flags):
        return True, type("Mapped", (), {"data": self.data})()

    def unmap(self, _mapped) -> None:
        return None


class _Sample:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def get_buffer(self) -> _Buffer:
        return _Buffer(self.data)

    def get_caps(self) -> _Caps:
        return _Caps()


class _TapSink:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def emit(self, _signal: str) -> _Sample:
        return _Sample(self.data)


def _tone(seconds: float, amplitude: float) -> np.ndarray:
    n = int(seconds * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    return (amplitude * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def _capture_reading_reference():
    """One capture path wired to the real tap and a live-ish timeline clock."""
    sink, upstream = _wire()
    pipeline = Pipeline(sink, upstream)
    timeline = RenderTimeline(sample_rate=RATE, clock=time.monotonic)
    timeline.open("vx09-gen", "tts-file")
    made = attach_render_tap(pipeline, timeline, "vx09-gen", "tts-file", FakeGst)
    assert made["attached"], made
    callback = made["elements"]["appsink"].signals["new-sample"]

    audio = AudioCapture()
    audio.use_own_reference(timeline)
    audio.canceller = EchoCanceller()
    audio._canceller_enabled = True
    return callback, timeline, audio


def _play(callback, audio: AudioCapture, tone: np.ndarray, timeline: RenderTimeline,
          chunk: int = 320) -> None:
    """Feed the tone through the tap callback, the way the live appsink does.

    The timeline chains the tone's audible times from the moment it is submitted (the fake
    has no sink latency), so the microphone chunk is stamped at the tone's own audible
    midpoint — the moment the middle of what was just queued leaves the speakers.
    """
    first = timeline.total
    for start in range(0, tone.size, chunk):
        payload = tone[start:start + chunk]
        assert callback(_TapSink(payload.astype("<f4").tobytes())) == FakeGst.FlowReturn.OK
    mid = (timeline.audible_time(first) + timeline.audible_time(timeline.total - 1)) / 2.0
    audio._last_arrival = mid


def _mic_bytes(samples: int = 320) -> bytes:
    return (np.zeros(samples, dtype=np.int16)).tobytes()


def test_reference_level_rises_with_the_played_audio() -> None:
    """The fix's contract: while her sink is handed a 0.25 tone, ref_level says so."""
    callback, timeline, audio = _capture_reading_reference()
    _play(callback, audio, _tone(0.1, AMPLITUDE), timeline)
    assert timeline.total == 1600
    cleaned = audio._mix_or_passthrough(_mic_bytes())
    assert cleaned  # the canceller ran on the tone's reference, playback continued

    expected = AMPLITUDE / np.sqrt(2.0) * 32768.0  # ~2896 on the microphone scale
    level = audio.reference_level()
    assert 0.5 * expected < level < 2.0 * expected, level


def test_reference_level_falls_when_the_silence_arrives() -> None:
    """Quieter playback means a quieter reference: the level is not a stuck flag."""
    callback, timeline, audio = _capture_reading_reference()
    _play(callback, audio, _tone(0.1, AMPLITUDE), timeline)
    audio._mix_or_passthrough(_mic_bytes())
    loud = audio.reference_level()

    _play(callback, audio, _tone(0.1, 0.01), timeline)
    audio._mix_or_passthrough(_mic_bytes())
    quiet = audio.reference_level()
    assert quiet < loud / 3.0, (loud, quiet)

    _play(callback, audio, _tone(0.1, 0.0), timeline)
    audio._mix_or_passthrough(_mic_bytes())
    assert audio.reference_level() == 0.0


def test_monitor_path_feed_is_untouched() -> None:
    """A monitor-mode capture still gets its level from _on_ref_sample, not from the timeline."""
    audio = AudioCapture()
    audio._ref_level = 123.0
    audio._ref_ring = None
    audio.canceller = EchoCanceller()
    audio._canceller_enabled = True
    audio._last_arrival = None
    cleaned = audio._mix_or_passthrough(_mic_bytes())
    assert cleaned == _mic_bytes()  # passthrough: no reference answering
    assert audio.reference_level() == 123.0
