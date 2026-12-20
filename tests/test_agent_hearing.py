"""Hearing pipeline tests: what the command normalizer hears, and the close-order
guarantee of issue #188 (task vdict7) - the window's close must never race the
native workers, the field SIGSEGV that arrived with every "Voxa closed" on
2026-12-19.
"""

from __future__ import annotations

import faulthandler
import threading
import time

import pytest

from voxa.agent.hearing import normalize, strip_wake

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from test_window_regression import FakeAudio, FakeSpeech  # noqa: E402

import voxa.window as window_module  # noqa: E402
from voxa.audio import AudioDevice  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def test_transcripts_normalize():
    cases = [
        ("Voxa Closed Brutal Chess.", "close Brutal Chess"),
        ("Clothes Brutal Chess.", "close Brutal Chess"),
        ("those cards with cats.", "close cards with cats"),
        ("Lupin Brutal Chess.", "open Brutal Chess"),
        ("opened my email", "open my email"),
        ("openly breathes. Writer", "open LibreOffice Writer"),
        ("opened Libra Office right", "open LibreOffice Writer"),
        ("Open Libra Office, right?", "open LibreOffice Writer"),
        ("Open the GAMP.", "Open GIMP"),
        ("Please some John Barry", "play some John Barry"),
        ("Voxet start dictation.", "start dictation"),
        ("Vox, save the file.", "save"),
        ("Boxa go offline", "go offline"),
        ("Vox A Stopdictation", "stop dictating"),
        ("Voxa, stop dictation.", "stop dictating"),
        ("direct an email to mom", "draft an email to mom"),
        ("dract an email to mom", "draft an email to mom"),
        ("drafting an email to mom", "draft an email to mom"),
        ("Voxa.", ""),
        ("Open Space Bizarre ...", "Open Spaced Bazaar"),
        ("Close cloud", "Close Claude"),
    ]
    for heard, expected in cases:
        assert normalize(heard).lower().startswith(expected.lower()), (heard, normalize(heard))


def test_exact_results():
    assert normalize("Clothes Brutal Chess.") == "close Brutal Chess"
    assert normalize("Open the GAMP.") == "Open GIMP"
    assert normalize("Voxet start dictation.") == "start dictation"
    assert normalize("Vox A Stopdictation") == "stop dictating"
    assert normalize("Voxa.") == ""
    assert normalize("Close cloud") == "Close Claude"


def test_ordinary_sentences_unchanged():
    for sentence in [
        "those were the days",
        "please tell me a joke",
        "the cloud is grey",
        "I opened the door yesterday",
        "what is the capital of France",
        "play simon and garfunkel",
        "type hello world",
        "start dictating",
        "close this window",
        "how do I open gmail",
    ]:
        assert normalize(sentence) == sentence, normalize(sentence)


def test_strip_wake():
    cases = [
        ("hey voxa, open gmail", "open gmail"),
        ("Boxer", ""),
        ("open gmail", "open gmail"),
        ("... and then Voxa!", "... and then"),
        ("Voxa.", ""),
        ("Voxa Closed Brutal Chess.", "Closed Brutal Chess."),
        ("ok vox, close the app", "close the app"),
        ("Boxa go offline", "go offline"),
        ("Vox A Stopdictation", "Stopdictation"),
        ("Voxa, save the file.", "save the file."),
        ("open the gamp", "open the gamp"),
        ("vauxa open gmail", "open gmail"),
    ]
    for heard, expected in cases:
        assert strip_wake(heard) == expected, (heard, strip_wake(heard))


# ------------------------------------------------------------ issue #188: close order

@pytest.fixture(scope="module")
def close_application():
    return make_test_application("io.github.crhy.voxa.close-order")


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


# A local copy of the worker names the close must join (voxa/teardown_mixin.py),
# so a run before the fix fails on the assertion below, not on an import.
_NATIVE_WORKER_PREFIXES = (
    "conversation-worker",
    "dictation-partial",
    "pause-transcription",
    "early-check",
    "dictation-worker",
    "whisper-load",
    "whisper-benchmark",
)


def _live_native_workers() -> list[str]:
    current = threading.current_thread()
    return [
        thread.name
        for thread in threading.enumerate()
        if thread is not current
        and thread.name.startswith(_NATIVE_WORKER_PREFIXES)
        and thread.is_alive()
    ]


@pytest.fixture
def close_window(close_application, tmp_path, monkeypatch):
    """The real MainWindow with the microphone's model reads faked: every
    transcribe is recorded, then takes 0.6 s the way a native inference does,
    so a close that races the workers sees them still alive - the field crash."""
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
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
        monkeypatch.setattr(MainWindow, name, lambda *args: None)
    # The window installs the Voxa stylesheet on the real display; that CSS then
    # sized every later GTK test (vf04 and vdict7 both left it installed and the
    # suite noticed: test_artwork measures 368 bare, 409-418 with VOXA_CSS).
    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    win = MainWindow(close_application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()  # WhisperService.ready
    win.devices = [AudioDevice(identifier="mic", name="Microphone", device=None)]
    win.settings.voice_detector = False  # the loudness rule: no detector model in the tests
    calls: list[float] = []

    def fake_transcribe(pcm_s16le, language="en", hint="", hotwords=""):
        calls.append(time.monotonic())
        time.sleep(0.6)
        return ""

    monkeypatch.setattr(win.whisper, "transcribe", fake_transcribe)
    win._transcribe_calls = calls
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def test_closing_the_window_joins_the_hearing_workers(close_window) -> None:
    # Issue #188: the field SIGSEGV came from native threads still running when
    # the interpreter started tearing down. By the time the close returns, every
    # native worker must be finished and the loaded model given up.
    win = close_window
    assert win.assistant.activate() is True
    win.conversation.feed(b"\x00\x00" * 16000, 1000.0)  # one loud second
    deadline = time.monotonic() + 15.0
    while len(win._transcribe_calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(win._transcribe_calls) >= 2, "the hearing pipeline never reached the model"
    assert win.do_close_request() is False
    assert _live_native_workers() == []
    assert win.whisper.ready is False  # the model went before the interpreter did


def test_closing_the_window_joins_the_dictation_partial_worker(close_window) -> None:
    win = close_window
    assert win.assistant.activate() is True
    win.conversation.keep_prompt = True
    win.conversation.on_partial_text = lambda text: None
    win.conversation._dictation_partial(b"\x00\x00" * 3200)
    deadline = time.monotonic() + 15.0
    while not win._transcribe_calls and time.monotonic() < deadline:
        time.sleep(0.02)
    assert win._transcribe_calls, "the dictation pass never reached the model"
    assert win.do_close_request() is False
    assert _live_native_workers() == []


def test_closing_the_window_joins_the_natural_speech_worker(close_window) -> None:
    # The reordered close keeps the spoken-reply join it always had.
    win = close_window
    done = threading.Event()

    def speak_work() -> None:
        time.sleep(0.6)
        done.set()

    threading.Thread(target=speak_work, name="natural-speech-test", daemon=True).start()
    assert win.do_close_request() is False
    assert done.wait(timeout=2.0)


def test_main_enables_the_crash_log_before_the_app_runs(monkeypatch) -> None:
    from voxa import __main__ as main_module

    order: list[str] = []
    monkeypatch.setattr(main_module, "enable_crash_log", lambda: order.append("crash log"))

    class FakeApplication:
        def run(self, argv):
            order.append("run")
            return 0

    monkeypatch.setattr(main_module, "VoxaApplication", FakeApplication)
    assert main_module.main() == 0
    assert order == ["crash log", "run"]


def test_the_crash_log_lives_beside_the_listening_state(tmp_path, monkeypatch) -> None:
    from voxa import crashlog, listening

    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    path = crashlog.enable_crash_log()
    assert path == state / "voxa" / "crash.log"
    assert path == listening.default_path().parent / "crash.log"
    assert path.exists()
    assert faulthandler.is_enabled()

def test_the_dictation_session_feeds_the_read_back(close_window) -> None:
    """Task vdict10 (crhy/voxa#188): "read that back" speaks the whole dictation
    session - every confirmed utterance joined, not just the newest segment - and an
    undo takes the last segment back out of what the read-back speaks."""
    from types import SimpleNamespace

    import voxa.agent.tools.typing as typing_mod

    win = close_window
    win._live_dictation = SimpleNamespace(final=lambda text: None, discard=lambda: None)
    win._external_dictation = True
    typing_mod.LAST_DICTATED = ""
    try:
        win._dictate_external("buy milk")
        win._dictate_external("and eggs")
        assert typing_mod.LAST_DICTATED == "buy milk and eggs "
        win._dictate_external("undo that")
        assert typing_mod.LAST_DICTATED == "buy milk "
    finally:
        win._external_dictation = False
        typing_mod.LAST_DICTATED = ""
