"""Her voice really is lowered when somebody talks over her, and it always comes back (#217)."""

import threading
from types import SimpleNamespace

import pytest

from voxa import speech as speech_module
from voxa.bargein import TurnStateMachine
from voxa.pipeline_mixin import VoicePipelineMixin
from voxa.turngate import LiveTurnDirector



@pytest.fixture
def service():
    speech_module._ensure_gstreamer()  # Voxa loads GStreamer when she first speaks
    Gst = speech_module.Gst
    if Gst is None:
        pytest.skip("GStreamer is not installed")
    Gst.init(None)
    if Gst.ElementFactory.find("volume") is None or Gst.ElementFactory.find("playbin") is None:
        pytest.skip("GStreamer has no volume element or playbin here")
    made = speech_module.SpeechService.__new__(speech_module.SpeechService)
    made.pipeline = Gst.parse_launch("audiotestsrc ! audioconvert ! volume name=voxa_volume ! fakesink")
    made.appsrc = made.temp_path = made._playbin_volume = None
    made._ducked = False
    made.cancel_event = threading.Event()
    yield made
    made._finish_media()


def level(service) -> float:
    return round((service._playbin_volume or service.pipeline.get_by_name("voxa_volume")).get_property("volume"), 2)


def test_lowering_reaches_the_sound_and_comes_back(service) -> None:
    assert service.duck(12.0) is True
    assert level(service) == 0.25
    assert service.resume() is True
    assert level(service) == 1.0


def test_playbin_lowers_her_own_level_and_not_the_remembered_stream_volume(service) -> None:
    service.pipeline = speech_module.Gst.ElementFactory.make("playbin")
    service._playbin_volume = speech_module.Gst.ElementFactory.make("volume", "voxa_volume")
    service.pipeline.set_property("audio-filter", service._playbin_volume)
    assert service.duck(12.0) is True
    assert level(service) == 0.25
    assert service.pipeline.get_property("volume") == 1.0


def test_a_new_reply_starts_at_full_level(service) -> None:
    service.duck(12.0)
    service._finish_media()
    assert service.ducked is False


def test_no_volume_element_is_reported_as_not_lowered(service) -> None:
    service.pipeline = speech_module.Gst.parse_launch("audiotestsrc ! fakesink")
    assert service.duck(12.0) is False


@pytest.fixture
def window(monkeypatch, service):
    timers = []
    monkeypatch.setattr("voxa.pipeline_mixin.GLib.timeout_add", lambda _ms, call: timers.append(call))
    turn = LiveTurnDirector(TurnStateMachine())
    turn.note_reply("a long answer")
    service.position = lambda: 1.0
    fake = SimpleNamespace(_turn=turn, speech=service, _joint_suspect_now=True)
    for name in ("_lower_her_voice", "_review_duck"):
        setattr(fake, name, getattr(VoicePipelineMixin, name).__get__(fake))
    return fake, timers


def test_a_suspicion_nobody_confirms_does_not_leave_her_quiet(window) -> None:
    fake, timers = window
    fake._lower_her_voice()
    assert level(fake.speech) == 0.25
    assert timers[0]() is True  # still suspected: look again
    assert level(fake.speech) == 0.25
    assert timers[0]() is False  # the gate has gone silent: give her level back
    assert level(fake.speech) == 1.0
    assert fake._turn.ducked is False


def test_the_review_ends_when_the_decision_came_first(window) -> None:
    fake, timers = window
    fake._lower_her_voice()
    fake._turn.reject(fake.speech)
    assert timers[0]() is False
    assert level(fake.speech) == 1.0
