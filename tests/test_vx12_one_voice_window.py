"""vx12 window paths: one reply, one voice (rhY 2026-12-04, "she also switched voices suddenly").

Builds the real MainWindow the way test_window_shell.py does (GTK under xvfb,
throwaway config, stubbed slow start-up) and proves:

* every piece of one streamed reply - and the bridge line's path - speaks with
  the voice and rate chosen when the reply started, never re-read mid-answer;
* a requested reply language lives for the prompt that asked for it, and the
  next answer is back in the user's own voice (and is logged as a switch);
* the bridge line reaches the ear through the SAME speak path as the reply;
* "speak the response" uses that same voice choice.
"""

from __future__ import annotations

import threading

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.replylang import LANGUAGES  # noqa: E402
from voxa.ui.avatars import get_avatar  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


@pytest.fixture(scope="module")
def application():
    app = make_test_application("io.github.crhy.voxa.vx12.windowtest")
    return app


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    win = MainWindow(application)
    win.present()
    _pump()
    yield win
    win._closing = True
    win.destroy()
    _pump(20)


def _language_voice(language: str) -> str:
    _, female, male = LANGUAGES[language]
    avatar = get_avatar("")
    gender = avatar.gender if avatar is not None else "Other"
    return female if gender == "Female" else male


class _FakePrepared:
    def __init__(self, text: str, voice: str) -> None:
        self.text, self.voice = text, voice
        self.ready = threading.Event()
        self.error = ""
        self.path = "/tmp/vx12-piece.wav"

    def discard(self) -> None:
        pass


def test_pieces_of_one_reply_keep_the_voice_and_rate_of_its_start(window, monkeypatch) -> None:
    """vx12: the bridge line and the pieces of one streamed answer speak with ONE voice
    at ONE rate: the pair chosen when the reply began, not whatever Preferences says
    when the next piece is fetched."""
    window.conversation_active = True
    window._early = None
    window.settings.tts_voice = "en-US-AriaNeural"
    window.settings.tts_rate = 180
    window._reply_language = None
    spoken: list[tuple[str, str]] = []
    prepared: list[tuple[str, str]] = []
    handed: list[_FakePrepared] = []

    def fake_speak(text, rate, voice, **callbacks):
        spoken.append((str(rate), voice))

    def fake_prepare(text, rate, voice, on_ready=None):
        prepared.append((str(rate), voice))
        return _FakePrepared(text, voice)

    monkeypatch.setattr(window.speech, "speak", fake_speak)
    monkeypatch.setattr(window.speech, "prepare", fake_prepare)
    monkeypatch.setattr(window.speech, "speak_prepared",
                        lambda item, **callbacks: handed.append(item))

    window._early_speech_feed("The first complete sentence. ", 42)
    # the user moves in Preferences WHILE the answer streams: her voice must not follow
    window.settings.tts_voice = "en-GB-SoniaNeural"
    window.settings.tts_rate = 300
    # (later pieces only release once a 60-char chunk has ended - speakstream's own rule)
    window._early_speech_feed("And the second complete sentence. And a third piece that keeps on talking. ", 42)
    window._early_speech_part_done(42)

    assert spoken, "the first piece must speak"
    assert prepared, "the next piece must be fetched ahead"
    assert handed, "the prepared piece must be played"
    voices = {voice for _, voice in spoken + prepared}
    rates = {rate for rate, _ in spoken + prepared}
    assert voices == {"en-US-AriaNeural"}, f"pieces switched voice mid-reply: {voices}"
    assert rates == {"180"}, f"pieces switched rate mid-reply: {rates}"
    window._early = None


def test_the_bridge_line_goes_through_the_reply_speak_path(window) -> None:
    """The bridge line, the status line and the answer share one speak hook, so they
    share one voice and rate: QueryHooks.speak is the conversation's own speak."""
    assert window._query._ui.speak == window._conversation_speak


def test_a_requested_language_lives_for_the_prompt_that_asked_it(window, monkeypatch, tmp_path) -> None:
    """vx12: "answer in French" switches for that answer; the NEXT answer is back in the
    user's voice - the leak that spoke the whole conversation in French is gone."""
    window.conversation_active = True
    window.settings.tts_voice = "en-US-AriaNeural"
    window._reply_language = None
    asked: list[dict] = []
    monkeypatch.setattr(window._query, "ask", lambda **kwargs: asked.append(kwargs))
    monkeypatch.setattr(window, "_start_gpu_monitor", lambda: None)

    window.ask_ai("answer in French")
    assert window._reply_language == "French", "the asked language still speaks"
    log = (tmp_path / "barge.log").read_text()
    assert "voice-switch" in log and "reply language requested" in log
    assert "from='en-US-AriaNeural'" in log and _language_voice("French") in log

    window.ask_ai("hello there")
    assert window._reply_language is None, "the next answer is back in the user's own voice"


def test_the_reply_voice_tracks_the_character_until_a_language_is_asked(window) -> None:
    window.settings.tts_voice = "en-US-AriaNeural"
    window._reply_language = None
    assert window._reply_voice() == "en-US-AriaNeural"
    window._reply_language = "German"
    assert window._reply_voice() == _language_voice("German")
    window._reply_language = None


def test_a_one_shot_language_switch_is_logged_and_expires(window, tmp_path) -> None:
    """say_in_language / the interpreter set ONE reply language; it is logged and the
    next ask_ai restores it - never a permanent switch."""
    window.settings.tts_voice = "en-US-AriaNeural"
    window._reply_language = None
    window._speak_next_reply_in("German")
    assert window._reply_voice() == _language_voice("German")
    log = (tmp_path / "barge.log").read_text()
    assert "voice-switch" in log and "reply language requested" in log
    assert f"to='{_language_voice('German')}'" in log
    window._restore_reply_language()
    assert window._reply_voice() == "en-US-AriaNeural"


def test_speak_the_response_uses_the_same_voice_choice(window, monkeypatch) -> None:
    """The legacy speak-response button must not read settings.tts_voice raw: for the
    local voice (Maggie) that silently loses the server and falls back to Emily."""
    window.settings.tts_voice = "en-US-AriaNeural"
    window._reply_language = "German"
    window._set_text(window.response_view, "hello")
    spoke: list[str] = []
    monkeypatch.setattr(window.speech, "speak",
                        lambda text, rate, voice, **callbacks: spoke.append(voice))
    window.speak_response()
    assert spoke == [_language_voice("German")]
    window._reply_language = None
