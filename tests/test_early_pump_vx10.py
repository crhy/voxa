"""vx10: the early-speech pump hands the voice ONE piece at a time and prepares the next while
that piece plays, instead of joining the whole queue into one long edge-tts utterance (whose
internal pauses were the "REALLY long" gaps). A chunk with nothing to say is skipped, never spoken.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("gi")  # the GTK job runs this; the plain unit-test job has no gi

from voxa.window import MainWindow


class _FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.prepared: list[str] = []

    def speak(self, text, rate, voice, *, on_started, on_done, on_error, on_words=None, before_play=None):  # noqa: ANN001
        self.spoken.append(text)

    def prepare(self, text, rate, voice, on_ready=None):  # noqa: ANN001
        self.prepared.append(text)
        return ("prepared", text)


def _state(pieces: list[str]) -> dict:
    return {
        "next": None, "next_text": "", "generation": 1, "feeder": None, "raw": "",
        "queue": list(pieces), "playing": False, "finished": False, "started": False, "said": [],
        "disabled": False, "token": None, "reply_id": None,
        # vx12: the reply captures its voice and rate once, at its start (window._early_speech_begin)
        "rate": 180, "voice": "en-US-AriaNeural",
    }


class _FakeWindow:
    """A minimal stand-in exposing exactly what ``_early_speech_pump`` touches (Medium/Low, not live)."""

    _early_speech_pump = MainWindow._early_speech_pump

    def __init__(self) -> None:
        self.speech = _FakeSpeech()
        self.settings = SimpleNamespace(face_mode="static", tts_rate=180)
        self._live_client = None
        self.shell = SimpleNamespace(set_speech_clock=lambda *a: None, set_word_timeline=lambda *a: None)
        self.assistant = SimpleNamespace(token=lambda: 7, reply_started=lambda _t: None, current_reply=lambda: 9)
        self.conversation = None
        self.conversation_active = True
        self._level_source = None
        self._reply_audible_anchor = 0.0
        self._hearing = SimpleNamespace(piece_spoken=lambda *_a: None, piece_started=lambda *_a: None)
        self._turn = SimpleNamespace(note_reply=lambda *_a: None)
        self.own_speech = SimpleNamespace(started=lambda *_a: None)

    def _reply_voice(self):  # noqa: ANN001
        return "en-US-AriaNeural"

    def _note_reply_start(self, _piece):  # noqa: ANN001
        pass

    def _stage_piece_transition(self) -> None:
        # Issue #69: the pump stamps the transition gap; this test measures piece splitting.
        pass

    def _barge_trace(self, *_a, **_k):  # noqa: ANN001
        pass

    def _set_status(self, *_a, **_k):  # noqa: ANN001
        pass

    def _reset_word_timeline(self) -> None:
        pass

    def _live_prepare(self, *_a):  # noqa: ANN001
        pass

    def _for_session(self, *_a):  # noqa: ANN001
        return lambda *b: None

    def _lip_clock(self) -> float:
        return 0.0


def _pump(state: dict) -> _FakeWindow:
    fake = _FakeWindow()
    fake._early = state
    MainWindow._early_speech_pump(fake)
    return fake


def test_pump_speaks_one_piece_and_prepares_the_next_while_it_plays() -> None:
    state = _state(["First sentence here.", "Second sentence here.", "Third sentence here."])
    fake = _pump(state)
    # exactly one piece is spoken, exactly one more is prepared, the rest stays queued.
    assert fake.speech.spoken == ["First sentence here."]
    assert fake.speech.prepared == ["Second sentence here."]
    assert state["queue"] == ["Third sentence here."]


def test_pump_does_not_join_the_whole_queue_into_one_piece() -> None:
    pieces = ["Alpha sentence.", "Beta sentence.", "Gamma sentence."]
    state = _state(pieces)
    fake = _pump(state)
    joined = " ".join(pieces)
    spoken = " ".join(fake.speech.spoken) + " " + " ".join(fake.speech.prepared)
    assert joined not in spoken  # the old behaviour: the whole queue as one utterance


def test_pump_skips_a_chunk_with_nothing_speakable() -> None:
    state = _state(["(SpacedFacts1226.md:15)", "Real sentence here."])
    fake = _pump(state)
    assert fake.speech.spoken == ["Real sentence here."]
    assert all("(SpacedFacts1226.md:15)" not in t for t in fake.speech.spoken + fake.speech.prepared)
