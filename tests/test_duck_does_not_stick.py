"""Issue #187: an interruption lowers her voice for that moment only.

The duck used the playbin's ``volume``, which the sound server stores for the application: a reply
stopped while ducked left every later one 12 dB down, also after a restart.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

pytest.importorskip("gi")

from voxa import speech, turngate
from voxa.bargein import TurnStateMachine
from voxa.speech import SpeechService
from voxa.turngate import DUCK_MAX_S, LiveTurnDirector

Gst = speech._ensure_gstreamer()
if Gst.ElementFactory.find("playbin") is None or Gst.ElementFactory.find("volume") is None:
    pytest.skip("GStreamer has no playbin here", allow_module_level=True)


@pytest.fixture
def service(tmp_path: Path):
    """A service with a file reply, as ``_play_file`` builds it, playing into an appsink."""
    path = tmp_path / "reply.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 7))) for i in range(16000)))

    service = SpeechService.__new__(SpeechService)
    made = []

    def reply():
        playbin = Gst.ElementFactory.make("playbin")
        playbin.set_property("uri", path.as_uri())
        speech._add_own_gain(playbin)
        sink = Gst.parse_launch("appsink name=out sync=false caps=audio/x-raw,format=S16LE")
        playbin.set_property("audio-sink", sink)
        service.pipeline = playbin
        made.append(playbin)
        return playbin, sink

    service.reply = reply
    yield service
    for playbin in made:
        playbin.set_state(Gst.State.NULL)


def _peak(playbin, sink) -> int:
    playbin.set_state(Gst.State.PLAYING)
    for _ in range(4):  # past the first buffers
        sample = sink.emit("try-pull-sample", 5 * Gst.SECOND)
        assert sample is not None
    ok, data = sample.get_buffer().map(Gst.MapFlags.READ)
    assert ok
    values = struct.unpack(f"<{len(data.data) // 2}h", bytes(data.data))
    return max(map(abs, values))


def test_a_duck_lowers_the_sound_but_not_the_volume_the_sound_server_stores(service) -> None:
    normal = _peak(*service.reply())
    playbin, sink = service.reply()
    assert service.duck(12.0) and service.ducked
    assert _peak(playbin, sink) == pytest.approx(normal * 10 ** (-12 / 20), rel=0.05)
    assert playbin.get_property("volume") == pytest.approx(1.0)


def test_the_reply_after_an_interrupted_one_is_at_full_volume(service) -> None:
    normal = _peak(*service.reply())
    service.reply()
    service.duck()
    playbin, sink = service.reply()  # stopped while ducked, never resumed
    assert not service.ducked
    assert _peak(playbin, sink) == pytest.approx(normal, rel=0.05)


def test_resume_brings_the_same_reply_back(service) -> None:
    playbin, _sink = service.reply()
    service.duck()
    assert service.resume() and not service.ducked
    assert playbin.get_property("audio-filter").get_property("volume") == 1.0
    assert not service.resume(), "nothing left to restore"


def test_only_file_replies_can_be_ducked(service) -> None:
    service.pipeline = Gst.parse_launch("fakesrc ! volume name=voxa_volume ! fakesink")
    assert not service.duck()
    service.pipeline = None
    assert not service.duck() and not service.ducked


def test_a_duck_nobody_decides_ends_by_itself(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(turngate.time, "monotonic", lambda: now[0])

    class Stream:
        calls: list[str] = []

        def position(self) -> float:
            return 1.0

        def duck(self, _amount_db: float) -> bool:
            self.calls.append("duck")
            return True

        def resume(self) -> bool:
            self.calls.append("resume")
            return True

    stream, turn = Stream(), LiveTurnDirector(TurnStateMachine())
    assert not turn.release_overdue(stream)
    turn.suspect(stream)
    now[0] += DUCK_MAX_S - 0.1
    turn.suspect(stream)  # still talking: the time starts again
    now[0] += DUCK_MAX_S - 0.1
    assert not turn.release_overdue(stream) and turn.ducked
    now[0] += 0.2
    assert turn.release_overdue(stream) and not turn.ducked
    assert stream.calls == ["duck", "resume"]
