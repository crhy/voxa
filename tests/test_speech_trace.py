"""Voxa keeps no words and no recordings unless troubleshooting is on (#215)."""

import time
from types import SimpleNamespace

import pytest

from voxa import speechtrace
from voxa.config import Settings
from voxa.pipeline_mixin import VoicePipelineMixin

SECRET = "my pin is one two three four"


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    monkeypatch.delenv("VOXA_TRACE_SPEECH", raising=False)
    return tmp_path


def window(until=0.0):
    fake = SimpleNamespace(settings=Settings(trace_speech_until=until))
    for name in ("_barge_trace", "_trace_ignored"):
        setattr(fake, name, getattr(VoicePipelineMixin, name).__get__(fake))
    return fake


def test_a_default_install_keeps_no_words_and_no_recording(state) -> None:
    app = window()
    app._trace_ignored(SECRET, b"\0\0" * 16000)
    app._barge_trace("request heard", turn_ms=3, heard=SECRET, text=SECRET)
    log = (state / "barge.log").read_text()
    assert list(state.glob("*.wav")) == []
    assert "pin" not in log and "four" not in log
    assert "no-wake heard='(8 words)' seconds=1.000" in log
    assert "turn_ms=3" in log


def test_troubleshooting_keeps_them(state) -> None:
    window(time.time() + 60)._trace_ignored(SECRET, b"\0\0" * 16000)
    assert SECRET in (state / "barge.log").read_text()
    assert len(list(state.glob("ignored-*.wav"))) == 1


def test_it_turns_itself_off_and_a_changed_clock_does_not_keep_it_on() -> None:
    settings = Settings(trace_speech_until=10_000.0)
    assert speechtrace.on(settings, now=10_000.0 - speechtrace.SECONDS)
    assert not speechtrace.on(settings, now=10_001.0)
    assert not speechtrace.on(settings, now=1.0)


def test_old_recordings_and_words_are_deleted(state) -> None:
    (state / "ignored-3.wav").write_bytes(b"RIFF")
    (state / "barge.log").write_text(f"no-wake heard='{SECRET}'")
    (state / "actions.jsonl").write_text("{}")
    assert speechtrace.clean_up(state) == 1
    assert sorted(p.name for p in state.iterdir()) == ["actions.jsonl", "barge.log"]
    assert (state / "barge.log").read_text() == ""


def test_without_recordings_the_log_is_left_alone(state) -> None:
    (state / "barge.log").write_text("render-tap attached=True")
    assert speechtrace.clean_up(state) == 0
    assert (state / "barge.log").read_text() == "render-tap attached=True"
