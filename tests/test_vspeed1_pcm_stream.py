"""Local streaming timestamps, prompt cancellation and truthful gap measurements."""

import threading
from types import SimpleNamespace

import pytest

from voxa import speech
from voxa.speech import SpeechService


@pytest.fixture
def stream(monkeypatch):
    speech._ensure_gstreamer()
    emitted = []
    launches = []
    appsrc = SimpleNamespace(set_property=lambda *a: None,
                             emit=lambda *a: emitted.append(a) or speech.Gst.FlowReturn.OK)
    bus = SimpleNamespace(add_signal_watch=lambda: None, connect=lambda *a: None)
    pipeline = SimpleNamespace(get_by_name=lambda name: appsrc if name == "source" else None,
                               get_bus=lambda: bus, set_state=lambda state: speech.Gst.StateChangeReturn.SUCCESS)
    monkeypatch.setattr(speech.Gst, "parse_launch", lambda spec: launches.append(spec) or pipeline)
    service = SpeechService()
    for name in ("_tag_stream", "_open_generation", "_attach_reference_tap", "_attach_sink_probe",
                 "_log_reply_audio", "_mark_audio_received"):
        monkeypatch.setattr(service, name, lambda *a: None)
    return service, emitted, launches


@pytest.mark.parametrize("rate, channels", [(16000, 1), (24000, 1), (44100, 2)])
def test_pcm_stream_has_sample_exact_pts_duration_and_offsets(stream, rate, channels):
    service, emitted, launches = stream

    def source(chunk):
        for frames in (127, 311, 29):
            chunk({"rate": rate, "channels": channels, "data": bytes(frames * channels * 2)})
        return True

    assert service._speak_local_chunks(source, service.cancel_event)
    buffers = [args[1] for args in emitted if args[0] == "push-buffer"]
    assert "format=time" in launches[0]
    assert len(buffers) == 3
    frames_sent = 0
    for buf, frames in zip(buffers, (127, 311, 29), strict=True):
        assert buf.pts == frames_sent * speech.Gst.SECOND // rate
        assert buf.offset == frames_sent
        frames_sent += frames
        assert buf.offset_end == frames_sent
        assert buf.pts + buf.duration == frames_sent * speech.Gst.SECOND // rate
    assert emitted[-1] == ("end-of-stream",)


def test_cancel_does_not_wait_for_the_voice_server_first_chunk(stream):
    service, emitted, _ = stream
    entered, release = threading.Event(), threading.Event()
    result = []

    def source(_chunk):
        entered.set()
        assert release.wait(3)
        return True

    worker = threading.Thread(target=lambda: result.append(service._speak_local_chunks(source, service.cancel_event)))
    worker.start()
    try:
        assert entered.wait(2)
        service.cancel_event.set()
        worker.join(1)
        assert not worker.is_alive(), "cancel must not wait for network audio"
        assert result == [True]
        assert not emitted
    finally:
        release.set()
        worker.join(3)


def test_replaced_generation_does_not_wait_for_another_chunk(stream):
    service, emitted, _ = stream
    entered, release = threading.Event(), threading.Event()
    original = service.cancel_event

    def source(chunk):
        chunk({"data": bytes(480), "rate": 24000, "channels": 1})
        entered.set()
        assert release.wait(3)
        return True

    worker = threading.Thread(target=lambda: service._speak_local_chunks(source, original))
    worker.start()
    try:
        assert entered.wait(2)
        service.cancel_event = threading.Event()
        worker.join(1)
        assert not worker.is_alive()
        assert ("end-of-stream",) not in emitted
    finally:
        release.set()
        worker.join(3)


def test_older_server_keeps_whole_wav_fallback(stream):
    service, emitted, _ = stream
    assert service._speak_local_chunks(lambda chunk: False, service.cancel_event) is False
    assert not emitted


def test_empty_server_response_reports_error(stream):
    service, _, _ = stream
    with pytest.raises(RuntimeError, match="no audio"):
        service._speak_local_chunks(lambda chunk: True, service.cancel_event)


def test_partial_pcm_frame_cannot_be_timestamped_as_complete(stream):
    service, emitted, _ = stream

    def source(chunk):
        chunk({"data": b"x", "rate": 16000, "channels": 1})
        return True

    assert service._speak_local_chunks(source, service.cancel_event) is False
    assert not emitted


def probe_service(monkeypatch):
    service = SpeechService()
    service.audio_start_event = threading.Event()
    service.audio_start_at = None
    service.sink_gaps = []
    callbacks = []
    pad = SimpleNamespace(add_probe=lambda kind, callback: callbacks.append(callback))
    pipeline = SimpleNamespace(get_by_name=lambda name: SimpleNamespace(get_static_pad=lambda name: pad))
    service._attach_sink_probe(pipeline, "test")
    monkeypatch.setattr(speech, "_barge_write", lambda text: None)
    return service, callbacks[0]


def test_unset_buffer_duration_does_not_hide_real_delivery_gap(monkeypatch):
    service, probe = probe_service(monkeypatch)
    now = iter((10., 10.5))
    monkeypatch.setattr(speech.time, "monotonic", lambda: next(now))
    info = SimpleNamespace(get_buffer=lambda: SimpleNamespace(duration=speech.Gst.CLOCK_TIME_NONE))
    probe(None, info)
    probe(None, info)
    assert service.sink_gaps == [0.5]


def test_stale_sink_probe_cannot_set_new_reply_start_or_gaps(monkeypatch):
    service, probe = probe_service(monkeypatch)
    service.cancel_event = threading.Event()
    info = SimpleNamespace(get_buffer=lambda: SimpleNamespace(duration=20_000_000))
    probe(None, info)
    assert service.audio_start_at is None
    assert not service.audio_start_event.is_set()
    assert service.sink_gaps == []


def test_sink_probe_keeps_the_hooks_for_its_own_reply(monkeypatch):
    service = SpeechService()
    service.audio_start_event = threading.Event()
    service.sink_gaps = []
    old_pcm, old_gaps, new_events, probes = [], [], [], []
    service.on_first_pcm = lambda *args: old_pcm.append(args)
    service.on_delivery_gap = old_gaps.append
    pad = SimpleNamespace(add_probe=lambda kind, callback: probes.append(callback))
    pipeline = SimpleNamespace(get_by_name=lambda name: SimpleNamespace(get_static_pad=lambda name: pad))
    service._attach_sink_probe(pipeline, "test")
    service.on_first_pcm = lambda *args: new_events.append(args)
    service.on_delivery_gap = new_events.append
    now = iter((10.0, 10.5))
    monkeypatch.setattr(speech.time, "monotonic", lambda: next(now))
    monkeypatch.setattr(speech, "_barge_write", lambda text: None)
    info = SimpleNamespace(get_buffer=lambda: SimpleNamespace(duration=20_000_000))
    probes[0](None, info)
    probes[0](None, info)
    assert old_pcm == [(10.0, None)]
    assert old_gaps == pytest.approx([0.48])
    assert new_events == []


class PCMResponse:
    def __init__(self, chunks, header=b'{"rate":24000,"channels":2,"bits":16}\n'):
        self.chunks = iter(chunks)
        self.header = header

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def readline(self, limit):
        return self.header[:limit]

    def read1(self, limit):
        return next(self.chunks, b"")


def test_network_packet_boundaries_do_not_split_pcm_frames(monkeypatch):
    response = PCMResponse([b"a", b"bcdef", b"ghijkl"])
    monkeypatch.setattr(speech, "urlopen", lambda *a, **kw: response)
    chunks = []
    assert speech.synthesize_local_voice_stream("hello", "local:maggie", chunks.append)
    assert b"".join(c["data"] for c in chunks) == b"abcdefghijkl"
    assert all(len(c["data"]) % 4 == 0 for c in chunks)


def test_truncated_network_frame_is_reported(monkeypatch):
    monkeypatch.setattr(speech, "urlopen", lambda *a, **kw: PCMResponse([b"abc"]))
    with pytest.raises(RuntimeError, match="incomplete PCM frame"):
        speech.synthesize_local_voice_stream("hello", "local:maggie", lambda c: None)


@pytest.mark.parametrize("header", [
    b"x" * 4097,
    b'{"rate":0,"channels":1,"bits":16}\n',
    b'{"rate":24000,"channels":0,"bits":16}\n',
    b'{"rate":24000,"channels":1,"bits":8}\n',
])
def test_invalid_stream_header_cannot_start_playback(monkeypatch, header):
    monkeypatch.setattr(speech, "urlopen", lambda *a, **kw: PCMResponse([], header))
    chunks = []
    with pytest.raises(RuntimeError):
        speech.synthesize_local_voice_stream("hello", "local:maggie", chunks.append)
    assert not chunks


def test_pipeline_failure_releases_producer_blocked_on_bounded_queue(stream, monkeypatch):
    service, _, _ = stream
    producer_done = threading.Event()

    def source(chunk):
        try:
            for _ in range(100):
                chunk({"data": bytes(480), "rate": 24000, "channels": 1})
        finally:
            producer_done.set()
        return True

    def fail_pipeline(_spec):
        raise RuntimeError("pipeline unavailable")

    monkeypatch.setattr(speech.Gst, "parse_launch", fail_pipeline)
    with pytest.raises(RuntimeError, match="pipeline unavailable"):
        service._speak_local_chunks(source, service.cancel_event)
    assert producer_done.wait(1), "a failed consumer must not leave its producer blocked"
