"""vx12 (rhY 2026-12-04, "she also switched voices suddenly").

Every path that can make Voxa speak with a voice other than the chosen one gets
a `voice-switch reason=... from=... to=...` line in barge.log, and a reply answers in another
language only when the prompt asked for one (replylang). No GTK, no network:
the fake voice server and fake engines are the vx16 test's own stand-ins.
"""

from __future__ import annotations

import subprocess

import voxa.speech as speech_mod
from voxa.replylang import requested_language
from voxa.speech import SpeechService


def _barge_log(tmp_path, monkeypatch):
    """barge.log beside a throwaway action log (never rhY's real one)."""
    action = tmp_path / "actions.jsonl"
    monkeypatch.setenv("VOXA_ACTION_LOG", str(action))
    return action.with_name("barge.log")


def _wait_until(cond, timeout: float = 10.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def _closed_port() -> int:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = probe.server_address[1]
    probe.server_close()
    return port


# ---------------------------------------------------------------- voice-switch logging

def test_the_robotic_voice_is_announced_in_the_log(tmp_path, monkeypatch) -> None:
    """Server down and no weights: eSpeak NG speaks in the character's gender, and says so."""
    monkeypatch.setenv("VOXA_VOICE_SERVER", f"http://127.0.0.1:{_closed_port()}")
    log = _barge_log(tmp_path, monkeypatch)
    asked: list[list[str]] = []

    def no_espeak(argv, **_kwargs):
        asked.append(argv)
        raise subprocess.CalledProcessError(1, "espeak-ng", stderr=b"")

    monkeypatch.setattr(speech_mod.subprocess, "run", no_espeak)
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(speech_mod, "_ui_once", lambda *args: None)
    SpeechService().speak("hi", 180, "local:maggie", on_started=lambda: None, on_done=lambda: None,
                          on_error=lambda e: None)
    assert _wait_until(lambda: any(argv[0] == "espeak-ng" for argv in asked))
    lines = log.read_text()
    assert "voice-switch" in lines and "from='local:maggie'" in lines
    assert "to='eSpeak NG (en-gb+f3)'" in lines
    assert "local voice server is down" in lines


def test_a_language_only_espeak_speaks_is_not_called_a_failure(tmp_path, monkeypatch) -> None:
    log = _barge_log(tmp_path, monkeypatch)
    played: list[bytes] = []
    service = SpeechService()
    monkeypatch.setattr(speech_mod, "espeak_wav", lambda text, voice, rate: voice.encode())
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(service, "_play_wav_bytes", lambda data, _cancel: played.append(data))
    service.speak("konnichiwa", 180, "espeak:ja+f3", on_started=lambda: None, on_done=lambda: None,
                  on_error=lambda e: None)
    assert _wait_until(lambda: bool(played))
    assert played == [b"espeak:ja+f3"]
    assert not log.exists()


# ---------------------------------------------------------------- replylang gating

REQUESTED = [
    # a language word used as an adjective describes a noun, never asks for a voice
    ("what films are playing in German cinemas", None),
    ("tell me about restaurants in Italian cities", None),
    ("I live in France sometimes", None),
    ("what is the german accent", None),
    ("living in germany", None),
    ("weather in spanish towns", None),
    # what the user DID ask for still asks for it
    ("can I get that in German", "German"),
    ("in English please", "English"),
    ("answer in French", "French"),
    ("speak Spanish", "Spanish"),
    ("why are you not speaking Spanish", "Spanish"),
    ("back to English", "English"),
    ("how do you say hello in Japanese", "Japanese"),
    ("translate to Chinese", "Chinese"),
    ("auf Deutsch", "German"),
]


def test_only_a_real_language_request_switches_the_voice() -> None:
    for text, want in REQUESTED:
        assert requested_language(text) == want, text
