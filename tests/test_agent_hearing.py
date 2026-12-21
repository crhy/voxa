"""Hearing pipeline tests: what the command normalizer hears, the close-order
guarantee of issue #188 (task vdict7) - the window's close must never race the
native workers, the field SIGSEGV that arrived with every "Voxa closed" on
2026-12-19 - and the visible "Interrupted" of issue #143 (task vrel23).
"""

from __future__ import annotations

import faulthandler
import logging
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
from voxa import query_controller  # noqa: E402
from voxa.audio import AudioDevice  # noqa: E402
from voxa.conversation import ConversationController  # noqa: E402
from voxa.dictation import SpeechSegmenter  # noqa: E402
from voxa.endpoint import EndpointPolicy  # noqa: E402
from voxa.livedictation import LiveDictation  # noqa: E402
from voxa.ui.state import AssistantState  # noqa: E402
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

# ------------------------------------------- issue #188 step 3: never deaf, never stuck

class HangingBrain:
    """A fake Ollama client that produces no first word until it is cancelled: the
    field shape of "stuck on Thinking" (crhy/voxa#188, 2026-12-19). A real stream
    checks ``cancel_event`` per line and returns the moment it is set; this one has
    no lines, so the cancel is the only way out - which is exactly the wait the
    field run sat in for three minutes."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.done = threading.Event()

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str) -> bool:
        return True

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None, **_kwargs) -> str:
        self.started.set()
        deadline = time.monotonic() + 30.0
        while not self.release.is_set() and not cancel_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.done.set()
        if cancel_event.is_set():
            self.cancelled.set()
        return ""


def _pump_until(condition, timeout: float = 15.0) -> bool:
    """Run the GLib main loop until ``condition`` holds: the conversation's own
    callbacks (``on_prompt``, ``on_exit``) are queued with ``idle``."""
    ctx = GLib.MainContext.default()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ctx.iteration(False)
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_hearing_keeps_running_while_the_brain_thinks(close_window, monkeypatch) -> None:
    """Task vdict10 (issue #188): the brain thinks on its own thread, so the ear must
    keep working. The field run heard two later utterances and transcribed neither."""
    win = close_window
    brain = HangingBrain()
    monkeypatch.setattr(win, "_ai_client", lambda: brain)
    monkeypatch.setattr(win.audio, "reference_level", lambda: 0.0, raising=False)
    win.settings.ollama_model = "test-model"
    assert win.assistant.activate() is True
    win._on_conversation_prompt("what is the capital of france")
    assert brain.started.wait(10.0), "the request never reached the brain"

    heard_before = len(win._transcribe_calls)
    win.conversation.feed(b"\x00\x00" * 16000, 1000.0)  # one loud second
    deadline = time.monotonic() + 15.0
    while len(win._transcribe_calls) <= heard_before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(win._transcribe_calls) > heard_before, "hearing stopped while the brain was thinking"
    brain.release.set()
    assert brain.done.wait(5.0)


def test_a_spoken_stop_aborts_a_brain_that_is_thinking(close_window, monkeypatch) -> None:
    """Task vdict10 (issue #188): "Voxa, stop" while the brain thinks ends the
    request in flight; it must not queue behind it."""
    win = close_window
    brain = HangingBrain()
    monkeypatch.setattr(win, "_ai_client", lambda: brain)
    monkeypatch.setattr(win.audio, "reference_level", lambda: 0.0, raising=False)
    win.settings.ollama_model = "test-model"
    assert win.assistant.activate() is True
    win._on_conversation_prompt("what is the capital of france")
    assert brain.started.wait(10.0), "the request never reached the brain"

    def fake_transcribe(pcm_s16le, language="en", hint="", hotwords=""):
        win._transcribe_calls.append(time.monotonic())
        # Every pass over this utterance hears the same thing: the early check,
        # the pause cache and the final pass all read "Voxa, stop".
        return "Voxa, stop"

    monkeypatch.setattr(win.whisper, "transcribe", fake_transcribe)
    win.conversation.feed(b"\x00\x00" * 16000, 1000.0)

    assert _pump_until(lambda: brain.cancelled.is_set()), (
        f'a spoken "stop" never reached the request: transcribed={len(win._transcribe_calls)} '
        f'last_heard={win.conversation.last_heard!r} keep_prompt={win.conversation.keep_prompt} '
        f'waiting={win.conversation.waiting_for_prompt} cancel={win.query_cancel.is_set()}'
    )
    brain.release.set()
    assert brain.done.wait(5.0)


def test_thinking_has_a_hard_ceiling(close_window, monkeypatch) -> None:
    """Task vdict10 (issue #188): a brain that has said nothing for the ceiling is
    stuck, not slow. The wait is reported out loud and she is back to listening -
    the field run sat through the whole three-minute read timeout first."""
    win = close_window

    class RecordingSpeech:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None):
            self.spoken.append(text)

        def position(self) -> float:
            return 0.0

        def stop(self) -> None:
            pass

    monkeypatch.setattr(query_controller, "THINKING_CAP_SECONDS", 0.3, raising=False)
    monkeypatch.setattr(win, "speech", RecordingSpeech())
    brain = HangingBrain()
    monkeypatch.setattr(win, "_ai_client", lambda: brain)
    monkeypatch.setattr(win.audio, "reference_level", lambda: 0.0, raising=False)
    win.settings.ollama_model = "test-model"
    assert win.assistant.activate() is True
    win._on_conversation_prompt("what is the capital of france")
    assert brain.started.wait(10.0), "the request never reached the brain"

    assert _pump_until(lambda: brain.cancelled.is_set(), timeout=10.0), (
        "the ceiling never cancelled a request that had said nothing"
    )
    assert _pump_until(
        lambda: any(query_controller.THINKING_TIMEOUT_REPLY == text for text in win.speech.spoken),
        timeout=10.0,
    ), "the timed-out turn was never said out loud"
    brain.release.set()
    assert brain.done.wait(5.0)


def test_the_dictation_session_feeds_the_read_back(close_window) -> None:
    """Task vdict10 (crhy/voxa#188): "read that back" speaks the whole dictation
    session - every confirmed utterance joined, not just the newest segment - and an
    undo takes the last segment back out of what the read-back speaks."""
    from types import SimpleNamespace

    import voxa.agent.tools.typing as typing_mod
    from voxa.dictation_history import DictationHistory

    win = close_window
    win._live_dictation = SimpleNamespace(
        final=lambda text, on_success=None: on_success(),
        discard=lambda: None,
        edit=lambda action: action(),
    )
    # The undo's backspace is hermetic here: this test is about the read-back's
    # bookkeeping, not about X.
    win._dictation_history = DictationHistory(lambda count: None)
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

# ------------------------------------- issue #143 (task vrel23): a visible "Interrupted"

def _speak_a_reply(win) -> None:
    """Put the real window into SPEAKING with a reply in flight, as a real turn does."""
    assert win.assistant.activate() is True
    token = win.assistant.token()
    win.assistant.wake(token)
    win.assistant.prompt_accepted(token)
    win._conversation_speak("A long answer")
    assert win.assistant_model.state is AssistantState.SPEAKING


def test_a_spoken_cancel_during_speech_lands_on_interrupted_then_settles_ready(close_window) -> None:
    """Issue #143 (task vrel23): "cancel" said while Voxa is speaking used to abandon the
    reply with no visible "Interrupted". The state machine now lands INTERRUPTED first and
    only then settles back to READY - the assistant stays ACTIVE, the microphone stays on."""
    win = close_window
    _speak_a_reply(win)
    seen: list[AssistantState] = []
    win.assistant_model.on_state_changed = lambda state, _detail: seen.append(state)

    win._on_conversation_exit("cancel")

    assert seen == [AssistantState.INTERRUPTED, AssistantState.READY]
    assert win.assistant_model.state is AssistantState.READY
    assert win.audio.is_active


def test_a_spoken_stop_during_speech_lands_on_interrupted_then_settles_ready(close_window) -> None:
    """Issue #143 (task vrel23): the same for "stop" - the reply in flight is interrupted
    visibly before the interface is blanked and the assistant settles to READY."""
    win = close_window
    _speak_a_reply(win)
    seen: list[AssistantState] = []
    win.assistant_model.on_state_changed = lambda state, _detail: seen.append(state)

    win._on_conversation_exit("stop")

    assert seen == [AssistantState.INTERRUPTED, AssistantState.READY]
    assert win.assistant_model.state is AssistantState.READY


def test_pausing_mid_reply_lands_on_interrupted_then_paused(close_window) -> None:
    """Issue #143 (task vrel23): the pause path uses the same INTERRUPTED signalling when a
    reply was actually in flight: INTERRUPTED first, then the pause settles into PAUSED."""
    win = close_window
    _speak_a_reply(win)
    seen: list[AssistantState] = []
    win.assistant_model.on_state_changed = lambda state, _detail: seen.append(state)

    win._pause_now()

    assert seen == [AssistantState.INTERRUPTED, AssistantState.PAUSED]
    assert win.assistant_model.state is AssistantState.PAUSED


def test_a_spoken_cancel_while_idle_signals_nothing_interrupted(close_window) -> None:
    """Issue #143 (task vrel23): "not when idle" - a cancel with no reply in flight keeps
    the old behaviour: straight back to READY, no INTERRUPTED event and no toast."""
    win = close_window
    assert win.assistant.activate() is True
    assert win.assistant_model.state is AssistantState.READY
    toasts: list[str] = []
    seen: list[AssistantState] = []
    win._toast = toasts.append
    win.assistant_model.on_state_changed = lambda state, _detail: seen.append(state)

    win._on_conversation_exit("cancel")

    assert seen == []
    assert toasts == []
    assert win.assistant_model.state is AssistantState.READY


def test_a_paused_assistant_pause_signals_nothing_interrupted(close_window) -> None:
    """Issue #143 (task vrel23): pausing while already paused (or idle) interrupts nothing."""
    win = close_window
    assert win.assistant.activate() is True
    win._pause_now()  # idle pause: straight to PAUSED, no INTERRUPTED
    assert win.assistant_model.state is AssistantState.PAUSED
    seen: list[AssistantState] = []
    win.assistant_model.on_state_changed = lambda state, _detail: seen.append(state)

    win._pause_now()  # already paused: nothing happens, nothing is signalled

    assert seen == []
    assert win.assistant_model.state is AssistantState.PAUSED


def test_a_rejected_interrupted_is_logged_and_toasted(close_window, monkeypatch, caplog) -> None:
    """Issue #143 (task vrel23): a rejection of the INTERRUPTED move is never silent.
    OFFLINE refuses it, so this drives the rejection end to end: one logged WARNING and
    one user-visible toast, and the state does not move."""
    win = close_window
    toasts: list[str] = []
    monkeypatch.setattr(win, "_toast", toasts.append)

    with caplog.at_level(logging.WARNING):
        assert win._land_interrupted() is False

    assert win.assistant_model.state is AssistantState.OFFLINE
    assert toasts == ["Interrupted."]
    assert any("Interrupted" in record.getMessage() for record in caplog.records)


# ------------------------------------------- issue #147: the early endpoint must not cut mid-sentence

class _FixedSmartTurn:
    """Smart Turn stub with one fixed acoustic verdict, for the segmenter's endpoint probe."""

    def __init__(self, verdict: bool) -> None:
        self.verdict = verdict

    def is_complete(self, segment: bytes) -> bool:
        return self.verdict


class _GrowingTranscriber:
    """The continuation transcript only once the segment holds more than one utterance."""

    def __init__(self, first: str, full: str) -> None:
        self.first = first
        self.full = full
        self.calls = 0

    def transcribe(self, segment: bytes, language: str = "", hint: str = "",
                   hotwords: str = "", **_kwargs) -> str:
        self.calls += 1
        return self.full if len(segment) >= 16000 else self.first


def _make_vrel24_controller(transcriber, prompts: list[str]) -> ConversationController:
    return ConversationController(
        wake_whisper=transcriber,
        prompt_whisper=transcriber,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=700,
        voice_detector=False,
        early_silence_ms=300,
        max_segment_seconds=5.0,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
    )


def test_a_mid_sentence_pause_does_not_end_the_turn() -> None:
    """Issue #147: the early endpoint must not cut a mid-sentence pause. Smart Turn says the
    turn is not finished; the early check sees a complete-looking command in the audio so
    far and its verdict must VETO the cut. The speaker resumes and the whole turn is
    delivered once, with the continuation."""
    prompts: list[str] = []
    transcriber = _GrowingTranscriber("voxa open gmail", "voxa open gmail and then call a taxi")
    controller = _make_vrel24_controller(transcriber, prompts)
    controller._smart_turn = _FixedSmartTurn(False)
    controller.start()
    loud = (b"\x00\x10" * 1000, 1000.0)  # 62.5 ms of voice per chunk
    for _ in range(6):
        controller.feed(*loud)
    time.sleep(0.7)  # a mid-sentence pause, past the 0.3 s early floor
    for _ in range(6):
        controller.feed(*loud)  # the speaker resumes
    time.sleep(3.0)  # the incomplete wait (2.0 s) ends the turn
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=5.0)
    assert prompts == ["open gmail and then call a taxi"], prompts


def test_a_complete_command_is_still_delivered_promptly() -> None:
    """Issue #147 must not slow a genuine command: when Smart Turn AGREES the turn is
    complete, the early check ends it at the early floor and reuses the probe's transcript."""
    prompts: list[str] = []
    transcriber = _GrowingTranscriber("voxa open gmail", "voxa open gmail")
    controller = _make_vrel24_controller(transcriber, prompts)
    controller._smart_turn = _FixedSmartTurn(True)
    controller.start()
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(6):
        controller.feed(*loud)
    deadline = time.monotonic() + 3.0
    while not prompts and time.monotonic() < deadline:
        time.sleep(0.02)
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)
    assert prompts == ["open gmail"], prompts
    assert transcriber.calls == 1, "the probe's transcript must be reused, not paid for twice"


def test_dangling_ending_speech_waits_longer() -> None:
    """Issue #147 step 3: speech ending on a dangling word is unfinished even when
    Smart Turn's acoustics say "complete" - the dangling text vetoes the verdict and
    the early check with it, so the turn waits out the incomplete floor."""
    prompts: list[str] = []
    transcriber = _GrowingTranscriber("voxa open the light by", "voxa open the light by")
    controller = _make_vrel24_controller(transcriber, prompts)
    controller._smart_turn = _FixedSmartTurn(True)
    controller.start()
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(6):
        controller.feed(*loud)
    end_of_audio = time.monotonic()
    deadline = time.monotonic() + 5.0
    while not prompts and time.monotonic() < deadline:
        time.sleep(0.02)
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)
    assert prompts == ["open the light by"], prompts
    assert time.monotonic() - end_of_audio >= 1.5, (
        "the dangling turn did not wait out the incomplete floor")


def test_the_endpoint_verdict_vetoes_a_transcript_only_complete_answer() -> None:
    """Issue #147's veto, at the unit level: a transcript that reads as a complete
    command is not cut while the cached acoustic verdict says the turn is unfinished -
    and IS cut when the verdict agrees or no verdict exists."""
    controller = _make_vrel24_controller(_GrowingTranscriber("open gmail", "open gmail"), [])
    epoch = controller._early_epoch
    with controller._wake_transcript_lock:
        controller._wake_transcript_cache = (b"audio", "open gmail")
    controller._endpoint_verdict = False
    assert controller._early_check(b"audio", epoch) is False
    assert controller._early_text is None
    controller._endpoint_verdict = True
    assert controller._early_check(b"audio", epoch) is True
    assert controller._early_text == "open gmail"
    controller._endpoint_verdict = None
    assert controller._early_check(b"audio", epoch) is True


def test_an_exit_phrase_is_exempt_from_the_endpoint_veto() -> None:
    """Issue #147: the user's own way out - "stop" - must never wait for the pause
    floor, even when Smart Turn says the turn is not finished."""
    controller = _make_vrel24_controller(_GrowingTranscriber("stop", "stop"), [])
    with controller._wake_transcript_lock:
        controller._wake_transcript_cache = (b"audio", "stop")
    controller._endpoint_verdict = False
    assert controller._early_check(b"audio", controller._early_epoch) is True


def _drive_segmenter(policy: EndpointPolicy, probe, early) -> tuple[list[str], float | None]:
    """One utterance then a silence tail on the fake clock: the hook call order and the
    moment the turn ended (seconds of the segmenter's own clock past the last voice)."""
    order: list[str] = []

    def traced_probe(segment: bytes):
        order.append("probe")
        return probe(segment)

    def traced_early(segment: bytes) -> bool:
        order.append("early")
        return early(segment)

    seg = SpeechSegmenter(
        threshold=500,
        silence_seconds=0.7,
        max_segment_seconds=10.0,
        early_silence_seconds=0.3,
        early_check=traced_early,
        endpoint_probe=traced_probe,
        endpoint_policy=policy,
    )
    voice = b"\x02\x00" * 1600  # 100 ms of int16
    quiet = b"\x00\x00" * 1600
    now = 0.0
    for _ in range(10):  # 1 s of speech, the last chunk starting at 0.9
        seg.step(voice, 600.0, now)
        now += 0.1
    for _ in range(50):  # up to 5 s of pause
        out = seg.step(quiet, 100.0, now)
        if out is not None:
            return order, round(now - 1.0, 2)
        now += 0.1
    return order, None


def test_the_segmenter_reads_the_acoustic_verdict_before_the_early_cut() -> None:
    """Issue #147's ordering guarantee at the segmenter level: the probe for the pause
    is read BEFORE the early check decides, and an "incomplete" verdict vetoes the
    text-only cut - the turn waits out the incomplete floor for the speaker to resume."""
    verdicts: list[bool] = []
    order, cut = _drive_segmenter(
        EndpointPolicy("default"),
        probe=lambda _segment: (verdicts.append(False), False)[1],
        early=lambda _segment: not (verdicts and verdicts[-1] is False),
    )
    assert order == ["probe", "early"], order
    assert cut is not None and cut >= 1.9, f"mid-sentence pause cut the turn at {cut} s"


def test_the_early_check_waits_for_a_patient_endpoint_trigger() -> None:
    """Issue #147's gate at the segmenter level: with a patient endpoint the trigger (0.5 s)
    sits PAST the early floor (0.3 s) - the text cut must wait for the probe, never
    precede it."""
    order, cut = _drive_segmenter(
        EndpointPolicy("longest"),
        probe=lambda _segment: None,
        early=lambda _segment: True,
    )
    assert order == ["probe", "early"], order
    assert cut is not None and cut >= 0.35, f"the early check ran before the probe at {cut} s"


class _TypingScreen:
    """What a focused text field would show, for the live-dictation typing tests."""

    def __init__(self) -> None:
        self.text = ""

    def type(self, s: str) -> None:
        self.text += s

    def erase(self, n: int) -> None:
        self.text = self.text[:-n] if n else self.text


class _TimesOutOnceTyper:
    """Stands in for xdotool (issue #174): the first run longer than ``ok_up_to``
    characters times out after landing ``lands`` of them - a timed-out ``xdotool type``
    leaves part of its text on screen - and every later run lands in full."""

    def __init__(self, screen: _TypingScreen, ok_up_to: int = 24, lands: int = 10) -> None:
        self.screen = screen
        self.ok_up_to = ok_up_to
        self.lands = lands
        self.timed_out = False

    def __call__(self, text: str) -> None:
        if not self.timed_out and len(text) > self.ok_up_to:
            self.timed_out = True
            self.screen.type(text[: self.lands])
            raise TimeoutError("xdotool type timed out mid-chunk")
        self.screen.type(text)


def test_a_timeout_mid_chunk_does_not_duplicate_on_the_next_pass() -> None:
    """Issue #174: a timed-out xdotool type left ``typed`` stale, so the next pass
    re-typed what was already on screen ("the quick the quick "). With chunked typing
    the failed chunk still counts as landed, so the next pass types only the new tail."""
    screen = _TypingScreen()
    live = LiveDictation(_TimesOutOnceTyper(screen), screen.erase)
    live.partial("the quick brown fox jumps")            # first pass: nothing agreed yet
    with pytest.raises(TimeoutError):
        live.partial("the quick brown fox jumps over")   # second pass times out mid-chunk
    live.partial("the quick brown fox jumps over the lazy dog")
    assert screen.text.count("the quick") == 1, screen.text
    assert screen.text.endswith("over "), screen.text


def test_a_final_that_fails_still_resets_the_state() -> None:
    """Issue #174: a failed correction used to skip the reset, so the next utterance
    dictated from a stale ``typed``. The reset now runs in a finally even when the
    correction raises; the failure still surfaces once."""
    screen = _TypingScreen()
    calls = {"n": 0}

    def typer(text: str) -> None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("xdotool died")
        screen.type(text)

    live = LiveDictation(typer, screen.erase)
    live.partial("hello world")
    live.partial("hello world again")
    assert live.typed == "hello world "
    with pytest.raises(RuntimeError):
        live.final("hello world again.")
    assert live.typed == ""
    assert live._previous == []


@pytest.mark.parametrize("reported", [True, False])
def test_a_final_after_a_timeout_rebuilds_the_sentence_once(reported: bool) -> None:
    """An exact count allows an exact correction. An unknown fragment must
    survive rather than risk deleting the original document (#174, #197)."""
    screen = _TypingScreen()
    screen.type("Existing document. ")
    typer = _TimesOutOnceTyper(screen)

    def type_chunk(text: str) -> None:
        try:
            typer(text)
        except TimeoutError as error:
            if reported:
                error.landed = typer.lands
            raise

    live = LiveDictation(type_chunk, screen.erase)
    live.partial("the quick brown fox jumps")
    with pytest.raises(TimeoutError):
        live.partial("the quick brown fox jumps over")
    live.partial("the quick brown fox jumps over the lazy dog")
    result = live.final("the quick brown fox jumps over the lazy dog and kept going")
    assert result == "the quick brown fox jumps over the lazy dog and kept going "
    fragment = "" if reported else "the quick "
    assert screen.text == "Existing document. " + fragment + result
