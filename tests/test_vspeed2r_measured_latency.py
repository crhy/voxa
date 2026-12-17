"""Task vspeed2r: the sink probe's playback estimate is the scheduled-time anchor.

The estimate is no longer "delivery instant + the pipeline's coarse minimum latency":
it is the buffer's own PTS through its segment's running time, plus the pipeline's
base time and configured latency, referenced to the element's clock (the same
arithmetic as the render tap's anchor). The stage record labels it
``sink_basis="estimated"`` - never a physical measurement - and the model's own
ready/first-inference state is measured where the model runs, not merely the voice
process up/down.

Deterministic only: real Gst segment/buffer objects where the arithmetic needs them,
fakes for the pipeline, the clocks and the voice server's engines. No audio device.
"""

from __future__ import annotations

import importlib.util
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import gi
import numpy as np
import pytest

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from voxa import speech  # noqa: E402
from voxa.agent.actionlog import ActionLog  # noqa: E402
from voxa.agent.stagejournal import SINK_BASIS_ESTIMATED  # noqa: E402
from voxa.pipeline_mixin import VoicePipelineMixin  # noqa: E402
from voxa.speech import SpeechService, VoiceServerSupervisor, _scheduled_playback  # noqa: E402
from voxa.timeline import scheduled_audible_time  # noqa: E402
from voxatest.latency import format_stage_latency, stage_latency_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
Gst.init(None)
speech._ensure_gstreamer()  # the speech module initializes GStreamer lazily

PTS_250MS = 250_000_000
LATENCY_80MS = 80_000_000
BASE_1000S = 1000 * Gst.SECOND


# ---------------------------------------------------------------- the anchor arithmetic


class _TopLevel:
    """The pieces of the top-level element the anchor reads: base time, latency, clock."""

    def __init__(self, base: int, latency: int, device_now: int) -> None:
        self._base = base
        self._latency = latency
        self._device_now = device_now

    def get_base_time(self) -> int:
        return self._base

    def get_configured_latency(self) -> int:
        return self._latency

    def get_clock(self):
        return SimpleNamespace(get_time=lambda: self._device_now)


def _time_segment(start: int = 0) -> Gst.Segment:
    segment = Gst.Segment.new()
    segment.init(Gst.Format.TIME)
    segment.start = start
    return segment


def test_a_scheduled_buffer_maps_its_pts_through_segment_base_and_latency() -> None:
    # The device clock sits at the pipeline's base time, so the anchor offset is the
    # buffer's running time plus the configured sink latency: heard 330 ms from now,
    # whatever the two clocks' absolute origins are.
    top = _TopLevel(base=BASE_1000S, latency=LATENCY_80MS, device_now=BASE_1000S)
    anchor = scheduled_audible_time(top, _time_segment(), PTS_250MS, Gst, 900.0)
    assert anchor == pytest.approx(900.33)


def test_a_late_delivery_keeps_its_past_anchor_instead_of_being_dropped() -> None:
    # The device clock has run 500 ms past the base while the buffer is still only
    # 250 ms into the stream: it was due 250 ms ago. The anchor stays honest (a past
    # instant) rather than None or a clamped "now".
    top = _TopLevel(base=BASE_1000S, latency=0, device_now=BASE_1000S + 500_000_000)
    anchor = scheduled_audible_time(top, _time_segment(), PTS_250MS, Gst, 900.0)
    assert anchor == pytest.approx(899.75)
    assert anchor is not None and anchor < 900.0


def test_unknown_latency_leaves_the_anchor_unset_not_fabricated() -> None:
    # A sink that has not configured its latency yet (CLOCK_TIME_NONE) must not get a
    # made-up instant: the caller leaves its mark unmarked.
    top = _TopLevel(base=BASE_1000S, latency=Gst.CLOCK_TIME_NONE, device_now=BASE_1000S)
    assert scheduled_audible_time(top, _time_segment(), PTS_250MS, Gst, 900.0) is None


def test_a_missing_segment_or_unset_timestamp_leaves_the_anchor_unset() -> None:
    top = _TopLevel(base=BASE_1000S, latency=LATENCY_80MS, device_now=BASE_1000S)
    assert scheduled_audible_time(top, None, PTS_250MS, Gst, 900.0) is None
    bytes_segment = Gst.Segment.new()
    bytes_segment.init(Gst.Format.BYTES)
    assert scheduled_audible_time(top, bytes_segment, PTS_250MS, Gst, 900.0) is None
    assert scheduled_audible_time(top, _time_segment(), Gst.CLOCK_TIME_NONE, Gst, 900.0) is None


# ---------------------------------------------------------------- the sink probe's estimate


class _FakePad:
    """The probe's pad: records the probe and serves the segment as a sticky event."""

    def __init__(self, segment: Gst.Segment | None) -> None:
        self.segment = segment
        self.probe = None

    def add_probe(self, _type, probe) -> None:
        self.probe = probe

    def get_sticky_event(self, _type, _serial):
        if self.segment is None:
            return None
        return SimpleNamespace(parse_segment=lambda: self.segment)


class _FakePipeline:
    """The top-level element for the anchor AND the named-element lookup the probe does."""

    def __init__(self, pad: _FakePad, base: int, latency: int, device_now: int) -> None:
        self._top = _TopLevel(base, latency, device_now)
        self._pad = pad

    def get_by_name(self, name: str):
        if name == "voxa_volume":
            return SimpleNamespace(get_static_pad=lambda _n: self._pad)
        return None

    def get_base_time(self) -> int:
        return self._top.get_base_time()

    def get_configured_latency(self) -> int:
        return self._top.get_configured_latency()

    def get_clock(self):
        return self._top.get_clock()


class _FakeService:
    """The attributes ``_attach_sink_probe`` touches on the speech service."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.audio_start_at = None
        self.audio_start_event = threading.Event()
        self.sink_gaps: list[float] = []
        self.on_first_pcm = None
        self.on_delivery_gap = None


def _attach(segment: Gst.Segment | None, latency: int = LATENCY_80MS, on_first_pcm=None):
    pad = _FakePad(segment)
    pipeline = _FakePipeline(pad, BASE_1000S, latency, BASE_1000S)
    service = _FakeService()
    # The probe captures the hooks when it is attached, as the reply arming does.
    service.on_first_pcm = on_first_pcm
    SpeechService._attach_sink_probe(service, pipeline, "test")
    return service, pad


def _buffer(pts: int = PTS_250MS) -> Gst.Buffer:
    buffer = Gst.Buffer.new_allocate(None, 640, None)
    buffer.pts = pts
    buffer.duration = 20_000_000
    return buffer


def _first_buffer_info(pts: int = PTS_250MS):
    buffer = _buffer(pts)
    return SimpleNamespace(get_buffer=lambda: buffer)


def test_the_probe_helper_reads_the_scheduled_instant_from_the_pads_segment() -> None:
    pad = _FakePad(_time_segment())
    pipeline = _FakePipeline(pad, BASE_1000S, LATENCY_80MS, BASE_1000S)
    assert _scheduled_playback(pad, pipeline, _buffer(), 900.0) == pytest.approx(900.33)
    assert _scheduled_playback(pad, pipeline, None, 900.0) is None  # no buffer: no estimate


def test_the_probe_reports_the_scheduled_playback_instant_not_delivery_plus_latency() -> None:
    seen: list[tuple[float, float | None]] = []
    service, pad = _attach(_time_segment(),
                           on_first_pcm=lambda when, estimated: seen.append((when, estimated)))
    assert pad.probe(pad, _first_buffer_info()) == Gst.PadProbeReturn.OK
    assert len(seen) == 1
    when, estimated = seen[0]
    # Scheduled 250 ms into the stream + 80 ms of sink latency, anchored to "now".
    assert estimated == pytest.approx(when + 0.33)


def test_the_probe_leaves_the_estimate_unset_when_the_latency_is_unknown() -> None:
    seen: list[tuple[float, float | None]] = []
    service, pad = _attach(_time_segment(), latency=Gst.CLOCK_TIME_NONE,
                           on_first_pcm=lambda when, estimated: seen.append((when, estimated)))
    pad.probe(pad, _first_buffer_info())
    assert len(seen) == 1 and seen[0][1] is None


def test_the_probe_leaves_the_estimate_unset_without_a_segment() -> None:
    seen: list[tuple[float, float | None]] = []
    service, pad = _attach(None, on_first_pcm=lambda when, estimated: seen.append((when, estimated)))
    pad.probe(pad, _first_buffer_info())
    assert len(seen) == 1 and seen[0][1] is None


def test_a_replaced_turns_probe_does_not_file_under_the_new_turn() -> None:
    calls: list[float] = []
    service, pad = _attach(_time_segment(), on_first_pcm=lambda when, estimated: calls.append(when))
    # A barge-in replaces the turn: the probe captured the old cancel event, and the
    # service now carries a different one. The stale probe must file nothing.
    service.cancel_event = threading.Event()
    assert pad.probe(pad, _first_buffer_info()) == Gst.PadProbeReturn.OK
    assert calls == []
    assert not service.audio_start_event.is_set()


# ---------------------------------------------------------------- the stage record's label


class _FakeWindow(VoicePipelineMixin):
    """A window stub with only the attributes the stage methods touch."""


def _window(tmp_path) -> _FakeWindow:
    window = _FakeWindow()
    window._stage_journal_obj = None
    window._stage_generation = None
    window._stage_piece_end_at = None
    window._has_gpu = False
    window.action_log = ActionLog(tmp_path / "actions.jsonl")
    window.conversation = SimpleNamespace(last_heard="hi")
    window.speech = SimpleNamespace()
    return window


def test_a_marked_sink_playback_is_labelled_estimated(tmp_path) -> None:
    window = _window(tmp_path)
    window._stage_vad_end(100.0)
    window._stage_reply_start()
    # Binary-exact offsets, like the vspeed1 accounting tests: no float noise in the join.
    window._stage_first_pcm(101.5, 101.75)
    window._stage_reply_end()
    record, = window.action_log.read()
    assert record["meta"]["sink_basis"] == SINK_BASIS_ESTIMATED == "estimated"
    assert record["timings"]["first_pcm_sink_ms"] == 250


def test_an_unmarked_sink_playback_carries_no_basis_label(tmp_path) -> None:
    window = _window(tmp_path)
    window._stage_vad_end(100.0)
    window._stage_reply_start()
    window._stage_first_pcm(101.5, None)  # the anchor could not be computed
    window._stage_reply_end()
    record, = window.action_log.read()
    assert "sink_basis" not in (record["meta"] or {})
    assert "first_pcm_sink_ms" not in record["timings"]


# ---------------------------------------------------------------- the model's own state


def _load_voice_server():
    path = ROOT / "voice-server" / "voice_server.py"
    spec = importlib.util.spec_from_file_location("voice_server_vspeed2r", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeKokoro:
    """Stands in for kokoro_onnx.Kokoro: no weights, no session, just the contract."""

    def __init__(self, model_path: str, voices_path: str) -> None:
        self.model_path, self.voices_path = model_path, voices_path

    def create(self, text, voice, speed=1.0, lang="en-us"):
        return np.zeros(480, dtype=np.float32), 24000


def _kokoro_voice_tree(tmp_path) -> Path:
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "maggie.wav").write_bytes(b"RIFF fake render")
    (voices / "maggie.json").write_text(json.dumps({
        "voice": "maggie", "engine": "kokoro", "blend": {"af_heart": 1.0},
        "speed": 1.0, "lang": "en-us",
    }))
    kokoro = tmp_path / "models" / "kokoro"
    kokoro.mkdir(parents=True)
    (kokoro / "model.onnx").write_bytes(b"fake onnx")
    with open(kokoro / "voices.bin", "wb") as handle:
        np.savez(handle, af_heart=np.full((510, 1, 256), 0.8, dtype=np.float32))
    return voices


def test_the_voice_server_measures_model_ready_and_the_cold_load(monkeypatch, tmp_path) -> None:
    module = _load_voice_server()
    monkeypatch.setattr(module.KokoroEngine, "_kokoro_class", staticmethod(lambda: _FakeKokoro))
    engines = module.Engines("cpu", _kokoro_voice_tree(tmp_path), watermark=False)
    assert engines.model_ready is False and engines.last_load_ms is None

    handler = module.Handler.__new__(module.Handler)
    handler.engine = engines
    captured: dict = {}
    handler._send = lambda code, body, content_type: captured.update(body=body)
    handler.path = "/health"
    handler.do_GET()
    before = json.loads(captured["body"])
    assert before["model_ready"] is False and before["model_load_ms"] is None

    engines.synthesize("Hello Maggie", "maggie")  # the cold load the warm-up does
    assert engines.model_ready is True and engines.last_load_ms is not None
    assert engines.last_load_ms >= 0

    handler.do_GET()
    after = json.loads(captured["body"])
    assert after["model_ready"] is True
    assert after["model_load_ms"] == int(engines.last_load_ms)


def test_the_stream_records_the_first_inference_where_the_model_runs() -> None:
    module = _load_voice_server()
    engine = SimpleNamespace(
        device="cpu",
        last_first_chunk_ms=None,
        synthesize_stream=lambda text, voice, emit: emit(b"\x00\x00" * 160, 16000),
    )
    handler = module.Handler.__new__(module.Handler)
    handler.engine = engine
    handler.close_connection = False
    handler.wfile = io.BytesIO()
    handler.send_response = lambda *a, **k: None
    handler.send_header = lambda *a, **k: None
    handler.end_headers = lambda: None
    handler._stream_speech("hello", "maggie")
    assert engine.last_first_chunk_ms is not None and engine.last_first_chunk_ms >= 0


def test_the_supervisor_reports_the_model_state_from_the_last_health_answer() -> None:
    supervisor = VoiceServerSupervisor()
    assert supervisor.model_meta() == {}  # no health answer yet: no model field, no guess
    supervisor._last_health = {
        "ok": True, "device": "cpu", "voices": ["maggie"],
        "model_ready": True, "model_load_ms": 1234.5, "first_inference_ms": 210.9,
    }
    assert supervisor.model_meta() == {
        "model_ready": "yes", "model_load_ms": "1234", "first_inference_ms": "210",
    }
    supervisor._last_health = {"ok": True, "model_ready": False}
    assert supervisor.model_meta() == {"model_ready": "no"}


# ---------------------------------------------------------------- the report's label


def test_the_stage_report_counts_and_names_the_sink_basis() -> None:
    records = [
        {"route": "stage", "timings": {"vad_sink_ms": 500},
         "meta": {"hardware": "gpu", "whisper": "small", "voice_proc": "up",
                  "sink_basis": "estimated"}},
        {"route": "stage", "timings": {"vad_sink_ms": 700},
         "meta": {"hardware": "gpu", "whisper": "small", "voice_proc": "up",
                  "sink_basis": "estimated"}},
        {"route": "stage", "timings": {"vad_sink_ms": 900}, "meta": {}},
    ]
    report = stage_latency_report(records)
    assert report["sink_bases"] == {"estimated": 2}
    text = format_stage_latency(report)
    assert "sink_playback basis: estimated=2" in text
    assert "not a measured audible instant" in text