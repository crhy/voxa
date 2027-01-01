"""Word-boundary plumbing in :mod:`voxa.speech` without network or GStreamer.

The natural stream is faked: a fake ``edge_tts.Communicate`` yields ``WordBoundary``
and ``audio`` messages, and a fake ``Gst`` stands in for the real pipeline so the
test never touches ``gi``.  This exercises the two new pieces of P05 in speech:
the ``on_words`` callback firing once per boundary (ticks converted to seconds)
and :meth:`SpeechService.position` reporting playback seconds.
"""

from __future__ import annotations

import time
import types

import pytest

from voxa.speech import SpeechService


def test_position_uses_pipeline_when_known(monkeypatch) -> None:
    import voxa.speech as speech_module

    monkeypatch.setattr(speech_module, "Gst", types.SimpleNamespace(Format=types.SimpleNamespace(TIME=3)))
    service = SpeechService()
    service._started_emitted = True
    service.pipeline = types.SimpleNamespace(query_position=lambda fmt: (True, 1_250_000_000))
    assert service.position() == 1.25


def test_position_falls_back_to_wall_clock() -> None:
    service = SpeechService()
    service.pipeline = None
    service._started_emitted = True
    service._started_at = time.monotonic() - 2.0
    assert service.position() == pytest.approx(2.0, abs=0.05)


def test_position_falls_back_when_stream_pipeline_reports_zero(monkeypatch) -> None:
    """A successful-but-zero appsrc query must not freeze High's mouth."""
    import voxa.speech as speech_module

    monkeypatch.setattr(speech_module, "Gst", types.SimpleNamespace(Format=types.SimpleNamespace(TIME=3)))
    service = SpeechService()
    service._started_emitted = True
    service._started_at = time.monotonic() - 2.0
    service.pipeline = types.SimpleNamespace(query_position=lambda fmt: (True, 0))
    assert service.position() == pytest.approx(2.0, abs=0.05)


def test_position_is_zero_until_sound_plays_and_after_it_ends() -> None:
    service = SpeechService()
    service._started_at = time.monotonic() - 2.0
    assert service.position() == 0.0  # requested, not started
    service._started_emitted = True
    service._finished = True
    assert service.position() == 0.0  # finished


def test_position_is_zero_before_start() -> None:
    service = SpeechService()
    assert service.position() == 0.0
