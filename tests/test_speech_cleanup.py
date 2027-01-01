from __future__ import annotations

import threading

import voxa.speech as speech_mod
from voxa.speech import SpeechService


def test_speak_removes_asterisk_marks_before_synthesis(monkeypatch):
    service = SpeechService()
    spoken = []

    monkeypatch.setattr(
        service,
        "_start_local_voice",
        lambda text, _rate, _voice, _cancel: spoken.append(text),
    )

    service.speak(
        "**Important:** keep the rest, including an escaped \\* mark and a full-width ＊ mark.",
        180,
        "local:grace",
        on_started=lambda: None,
        on_done=lambda: None,
        on_error=lambda _error: None,
    )

    assert spoken == ["Important: keep the rest, including an escaped  mark and a full-width  mark."]


def test_prepared_speech_removes_asterisks_too(monkeypatch):
    service = SpeechService()
    received = []

    def fetch(text, *_args):
        received.append(text)
        return b"wav"

    monkeypatch.setattr(speech_mod, "cap_wav_peaks", lambda data: data)
    monkeypatch.setattr(service, "_prepared_local_wav", fetch)

    item = service.prepare("This is *also* clean.", 180, "local:grace")

    assert item.ready.wait(1)
    item.discard()
    assert received == ["This is also clean."]
    assert item.text == "This is also clean."


def test_speak_strips_emoji_and_markdown_before_synthesis(monkeypatch):
    # Claude's review of vf03: replies contain emoji and Markdown that TTS reads
    # aloud ("smiling face with smiling eyes", "asterisk"). The spoken reply must
    # carry neither; the shown reply is left untouched (speech.py is the boundary).
    service = SpeechService()
    spoken: list[str] = []

    monkeypatch.setattr(
        service,
        "_start_local_voice",
        lambda text, _rate, _voice, _cancel: spoken.append(text),
    )

    service.speak(
        "# Title 😊 **bold** _under_ `code` [label](https://example.com) 🎉",
        180,
        "local:grace",
        on_started=lambda: None,
        on_done=lambda: None,
        on_error=lambda _error: None,
    )

    assert spoken == ["Title bold under code label"]
    assert "😊" not in spoken[0] and "*" not in spoken[0] and "[" not in spoken[0]


def test_strict_voice_mode_rejects_the_robotic_voice(monkeypatch):
    """A listening test must hear the chosen voice or say that it did not run."""
    service = SpeechService(allow_offline_fallback=False)
    cancel_event = threading.Event()
    service.cancel_event = cancel_event
    errors = []
    service._on_error = errors.append
    service._finished = False
    monkeypatch.setattr(speech_mod, "_ui_once", lambda callback, *args: callback(*args))

    def never(*_args):
        raise AssertionError("eSpeak must not be used")

    monkeypatch.setattr(service, "_synthesize_offline", never)
    service._start_offline_worker("hello", 180, cancel_event, "no weights")
    assert errors and "the test was not run" in errors[0] and "no weights" in errors[0]
