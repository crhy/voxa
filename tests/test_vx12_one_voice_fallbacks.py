"""vx12 (rhY 2026-12-04, "she also switched voices suddenly").

Every path that can make Voxa speak with a voice other than the chosen one gets
a `voice-switch reason=... from=... to=...` line in barge.log, edge-tts gets its
one retry before the Google/eSpeak ladder speaks, and a reply answers in another
language only when the prompt asked for one (replylang). No GTK, no network:
the fake voice server and fake engines are the vx16 test's own stand-ins.
"""

from __future__ import annotations

import subprocess
import threading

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

def test_local_voice_down_logs_the_switch_before_edge_answers(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VOICE_SERVER", f"http://127.0.0.1:{_closed_port()}")
    log = _barge_log(tmp_path, monkeypatch)
    streamed: list[tuple[str, str]] = []
    service = SpeechService()
    monkeypatch.setattr(
        service, "_start_natural_stream",
        lambda text, rate, voice, cancel_event: streamed.append((text, voice)),
    )
    service.speak("hi", 180, "local:maggie", on_started=lambda: None, on_done=lambda: None,
                  on_error=lambda e: None)
    assert _wait_until(lambda: bool(streamed))
    assert streamed == [("hi", speech_mod.LOCAL_VOICE_EDGE_FALLBACK)]
    lines = log.read_text()
    assert "voice-switch" in lines
    assert "from='local:maggie'" in lines
    assert "to='en-IE-EmilyNeural'" in lines
    assert "local voice server is down" in lines


def test_prepare_local_voice_down_logs_the_switch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VOICE_SERVER", f"http://127.0.0.1:{_closed_port()}")
    log = _barge_log(tmp_path, monkeypatch)

    async def fake_fetch(self, text, rate, voice, should_stop):
        return "/tmp/vx12-edge.mp3", []

    monkeypatch.setattr(SpeechService, "_fetch_to_file", fake_fetch)
    service = SpeechService()
    item = service.prepare("hello", 180, "local:maggie")
    assert item.ready.wait(10)
    assert item.voice == speech_mod.LOCAL_VOICE_EDGE_FALLBACK
    lines = log.read_text()
    assert "voice-switch" in lines and "from='local:maggie'" in lines
    assert "to='en-IE-EmilyNeural'" in lines


def test_google_fallback_is_announced_in_the_log(tmp_path, monkeypatch) -> None:
    log = _barge_log(tmp_path, monkeypatch)
    service = SpeechService()
    service._voice = "en-US-AriaNeural"
    cancel_event = threading.Event()
    service.cancel_event = cancel_event

    def fail_google(_text, _path, *_rest):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(speech_mod, "_download_google_voice", fail_google)
    monkeypatch.setattr(
        speech_mod.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "espeak-ng", stderr=b"")),
    )
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(speech_mod, "_ui_once", lambda *args: None)

    service._synthesize_fallback("hello", 180, cancel_event, "Edge HTTP 403")

    lines = log.read_text()
    assert "voice-switch" in lines
    assert "to='Google TTS (en/com)'" in lines
    assert "from='en-US-AriaNeural'" in lines
    # and the robot at the end of the ladder is announced too (Aria is a female voice)
    assert "to='eSpeak NG (en-us+f3)'" in lines


def test_espeak_fallback_is_announced_even_without_the_online_path(tmp_path, monkeypatch) -> None:
    log = _barge_log(tmp_path, monkeypatch)
    service = SpeechService(allow_online_fallback=False)
    service._voice = "en-IE-EmilyNeural"
    cancel_event = threading.Event()
    service.cancel_event = cancel_event
    monkeypatch.setattr(
        speech_mod.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "espeak-ng", stderr=b"")),
    )
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(speech_mod, "_ui_once", lambda *args: None)

    service._synthesize_fallback("hello", 180, cancel_event, "Edge HTTP 403")

    lines = log.read_text()
    assert "to='eSpeak NG (en-gb+f3)'" in lines
    assert "from='en-IE-EmilyNeural'" in lines


# ---------------------------------------------------------------- edge-tts retry

def test_edge_tts_start_failure_retries_once_before_the_ladder(monkeypatch) -> None:
    service = SpeechService()
    attempts: list[str] = []
    fallbacks: list[str] = []

    def flaky(text, rate, voice, cancel_event):
        attempts.append(voice)
        raise RuntimeError("the streaming speech pipeline could not start")

    monkeypatch.setattr(service, "_start_natural_stream", flaky)
    monkeypatch.setattr(
        service, "_start_fallback_worker",
        lambda text, rate, cancel_event, natural_error: fallbacks.append(natural_error),
    )
    cancel_event = threading.Event()
    service.cancel_event = cancel_event
    service._start_natural_once("hi", 180, "en-US-AriaNeural", cancel_event)
    assert attempts == ["en-US-AriaNeural", "en-US-AriaNeural"], "edge-tts gets exactly one retry"
    assert fallbacks, "after the retry the ladder still answers"
    assert "could not start" in fallbacks[0]

    # and a start that succeeds on the retry never reaches the ladder at all
    service2 = SpeechService()
    seen: list[str] = []
    fallbacks2: list[str] = []

    def once_then_ok(text, rate, voice, cancel_event):
        seen.append(voice)
        if len(seen) == 1:
            raise RuntimeError("one network blip")

    monkeypatch.setattr(service2, "_start_natural_stream", once_then_ok)
    monkeypatch.setattr(
        service2, "_start_fallback_worker",
        lambda text, rate, cancel_event, natural_error: fallbacks2.append(natural_error),
    )
    cancel_event2 = threading.Event()
    service2.cancel_event = cancel_event2
    service2._start_natural_once("hi", 180, "en-US-AriaNeural", cancel_event2)
    assert seen == ["en-US-AriaNeural", "en-US-AriaNeural"]
    assert fallbacks2 == [], "one blip must not switch her voice"


def test_speak_paths_use_the_retry(monkeypatch) -> None:
    """speak() and the local-voice Edge fallback both go through the retried start."""
    service = SpeechService()
    started: list[str] = []
    monkeypatch.setattr(
        service, "_start_natural_once",
        lambda text, rate, voice, cancel_event: started.append(voice),
    )
    service.speak("hi", 180, "en-US-AriaNeural", on_started=lambda: None, on_done=lambda: None,
                  on_error=lambda e: None)
    assert started == ["en-US-AriaNeural"]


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
