"""vx29 (crhy/voxa#140): the silent High face keeps moving at no GPU cost.

Everything here runs against the fake face server or stand-ins: no GPU, no model.  The
real render is measured by tools/idle_motion_probe.py and its evidence is
docs/notes/vx29-idle.png.
"""

from __future__ import annotations

import io
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from tools.fake_face_server import IDLE_CLIP_FRAMES, serve
from voxa.idle_mixin import IDLE_SILENCE_TICKS, IdleMotionMixin
from voxa.ui.live_face import IdleClip, LiveFaceClient


def _free_port():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.close()
    return port


@pytest.fixture
def port():
    """A fake face server on its own port, torn down with the test."""
    stop = threading.Event()
    free = _free_port()
    thread = threading.Thread(target=lambda: serve(port=free, delay_ms=0, stop_event=stop), daemon=True)
    thread.start()
    try:
        yield free
    finally:
        stop.set()
        thread.join(timeout=2)


def _jpeg(index, size=32):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (size, size), (40 + (index % 8) * 30, 60, 90)).save(out, format="JPEG")
    return out.getvalue()


def _wait(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _connect(port):
    client = LiveFaceClient(host="127.0.0.1", port=port)
    assert _wait(client.available)
    return client


class LiveFrames:
    """The smallest thing the renderer's live branch accepts."""

    utterance_id = 7
    fps = 25.0

    def index_at(self, seconds):
        return int(seconds * self.fps)

    def get(self, index):
        return _jpeg(index)


class FakeClient:
    """Stands in for LiveFaceClient's idle channel."""

    def __init__(self):
        self.requests = []
        self.clip = None
        self.inflight = False
        self.connected = True

    def idle_clip(self):
        return self.clip

    def idle_inflight(self):
        return self.inflight

    def request_idle_clip(self, character):
        self.requests.append(character)
        self.inflight = True
        return True


def _window(client, face_mode="live", character_id="ava", position=0.0):
    """A MainWindow stand-in carrying only what IdleMotionMixin reads."""
    shown = []
    shell = SimpleNamespace(show_idle_clip=shown.append)
    return SimpleNamespace(
        shell=shell,
        shown=shown,
        _live_client=client,
        _idle_character=None,
        _idle_silent_ticks=0,
        settings=SimpleNamespace(face_mode=face_mode, character_id=character_id),
        speech=SimpleNamespace(position=lambda: position),
    )


def test_the_fake_server_speaks_protocol_six_and_serves_an_idle_clip(port):
    client = _connect(port)
    try:
        assert client.protocol_version() == 6
        assert client.request_idle_clip("ava") is True
        assert client.idle_inflight() is True
        assert _wait(lambda: client.idle_clip() is not None)
        clip = client.idle_clip()
        assert clip.character == "ava"
        assert clip.fps == 15.0
        assert len(clip.frames) == IDLE_CLIP_FRAMES
        assert all(frame[:2] == b"\xff\xd8" for frame in clip.frames)
        assert client.idle_inflight() is False
    finally:
        client.close()


def test_an_idle_clip_is_only_requested_from_a_connected_protocol_six_server(port):
    offline = LiveFaceClient(host="127.0.0.1", port=port)
    assert offline.request_idle_clip("ava") is False  # not connected: nothing is sent
    client = _connect(port)
    try:
        assert client.request_idle_clip("") is False  # no character, no clip
        client._protocol_version = 5
        assert client.request_idle_clip("ava") is False  # an older server has no idle channel
        client._protocol_version = 6
        assert client.request_idle_clip("ava") is True
    finally:
        client.close()


def test_a_frame_of_a_stale_serial_can_never_join_the_next_clip():
    client = LiveFaceClient()
    client._idle_serial = 3
    client._idle_inflight = True
    client._idle_character = "ava"
    client._pump_idle({"op": "frame", "serial": 2}, _jpeg(0))  # from a request already replaced
    assert client._idle_frames == []
    client._pump_idle({"op": "frame", "serial": 3}, _jpeg(0))
    client._pump_idle({"op": "frame", "serial": 3}, _jpeg(1))
    assert len(client._idle_frames) == 2
    client._pump_idle({"op": "done", "serial": 2}, b"")  # a late finish from the replaced request
    assert client._idle_clip is None and client._idle_inflight is True
    client._pump_idle({"op": "done", "serial": 3}, b"")
    assert client._idle_inflight is False
    assert len(client.idle_clip()) == 2
    client._pump_idle({"op": "error", "serial": 3}, b"")
    assert client.idle_clip() is None and client.idle_inflight() is False


def test_the_idle_clip_loops_against_the_wall_clock(monkeypatch):
    pytest.importorskip("gi")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK")
    from voxa.ui.photo_face import PhotoFaceRenderer

    clock = [100.0]
    monkeypatch.setattr("voxa.ui.photo_face._now", lambda: clock[0])
    renderer = PhotoFaceRenderer()
    renderer.set_mode("live")
    renderer.set_idle_clip(IdleClip([_jpeg(i) for i in range(20)], fps=15.0, character="ava"))
    step = 1.0 / 15.0 + 1e-6  # one frame of the clip, just past the redraw interval

    renderer._on_tick(renderer.widget)
    assert renderer._idle_frame_key == "idle:0"
    assert renderer.widget.base is not None and renderer._idle_active is True
    for index in range(1, 20):  # it advances against the wall clock, one clip frame per step
        clock[0] += step
        renderer._on_tick(renderer.widget)
        assert renderer._idle_frame_key == f"idle:{index}"
    assert len(renderer._idle_textures) == 12  # a bounded LRU: replaying the loop costs no GPU
    clock[0] += step
    renderer._on_tick(renderer.widget)
    assert renderer._idle_frame_key == "idle:0"  # the seam wraps from the last frame to the first


def test_speech_takes_the_canvas_over_from_the_idle_clip(monkeypatch):
    pytest.importorskip("gi")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK")
    from voxa.ui.photo_face import PhotoFaceRenderer

    clock = [100.0]
    monkeypatch.setattr("voxa.ui.photo_face._now", lambda: clock[0])
    renderer = PhotoFaceRenderer()
    renderer.set_mode("live")
    renderer.set_idle_clip(IdleClip([_jpeg(0)], fps=15.0, character="ava"))
    renderer._on_tick(renderer.widget)
    idle_texture = renderer.widget.base

    renderer.set_speaking(True)
    renderer.set_live_frames(LiveFrames())
    clock[0] += 0.2
    renderer._on_tick(renderer.widget)
    # The reply owns the canvas now, and the switch is cross-faded from the last idle pose.
    assert renderer._live_frame_key is not None
    assert renderer.widget.base is not idle_texture
    assert renderer.widget.previous is not None and renderer.widget.fade < 1.0
    assert renderer._idle_active is False

    clock[0] += 0.2  # past the crossfade: the reply is on its own
    renderer._on_tick(renderer.widget)
    assert renderer.widget.previous is None and renderer.widget.fade == 1.0

    clock[0] += 0.2
    renderer.set_speaking(False)
    renderer.set_live_frames(None)
    renderer._on_tick(renderer.widget)  # silent again: the idle clip resumes from its seam
    assert renderer._idle_frame_key == "idle:0"
    assert renderer.widget.previous is not None  # cross-faded in from the last neural frame


def test_the_idle_clip_is_dropped_with_the_character(monkeypatch):
    pytest.importorskip("gi")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK")
    from voxa.ui.photo_face import PhotoFaceRenderer

    renderer = PhotoFaceRenderer()
    renderer.set_mode("live")
    renderer.set_idle_clip(IdleClip([_jpeg(0)], fps=15.0, character="ava"))
    renderer.set_character("grace")
    assert renderer._idle_clip is None and renderer._idle_frame_key is None


def test_the_idle_clip_is_only_requested_once_the_silence_settles():
    client = FakeClient()
    window = _window(client)
    for _ in range(IDLE_SILENCE_TICKS - 1):
        IdleMotionMixin._idle_reconcile(window)
        assert client.requests == []
    IdleMotionMixin._idle_reconcile(window)
    assert client.requests == ["ava"]
    IdleMotionMixin._idle_reconcile(window)  # still in flight: no second request
    assert client.requests == ["ava"]

    client.clip = IdleClip([_jpeg(0)], fps=15.0, character="ava")
    client.inflight = False
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown[-1] is client.clip  # handed to both faces as soon as it exists


def test_speech_and_a_changed_character_stop_the_idle_clip():
    client = FakeClient()
    window = _window(client, position=0.4)
    for _ in range(IDLE_SILENCE_TICKS + 1):
        IdleMotionMixin._idle_reconcile(window)
    assert client.requests == []  # the voice is out: the GPU belongs to the reply

    window = _window(client, face_mode="prerendered")
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown == [None] and client.requests == []

    window = _window(client, character_id="grace")
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown == [None] and window._idle_silent_ticks == 1  # the count restarts

    window = _window(client)
    window._idle_character = "ava"  # the character is already selected
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown == []  # nothing to clear: the clip is already in place


def test_the_idle_clip_stops_when_the_face_server_goes_away():
    client = FakeClient()
    client.clip = IdleClip([_jpeg(0)], fps=15.0, character="ava")
    window = _window(client)
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown[-1] is client.clip  # looping while the server is up

    client.connected = False
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown[-1] is None and window._idle_silent_ticks == 0  # back to the still portrait

    client.connected = True
    IdleMotionMixin._idle_reconcile(window)
    assert window.shown[-1] is client.clip  # the client's own cached clip, not a re-render
    assert client.requests == []