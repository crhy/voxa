"""vfix1c: the 2026-12-11 filming misfires, replayed as tests.

rhY filmed Spaced Linux with Voxa 0.1.12 rc5 and heard her answer things she was never
asked. Claude read barge.log + actions.jsonl; these are the real cases:

  A. the follow-up window took camera narration and noise ("Box of paws.", a 37-second-old
     narration clip, a long "she's come a long way" monologue) instead of a short follow-up.
  B. a window / pending turn survived 27 minutes across a screen lock.
  C. "Voxa, pause" was heard as "Box of paws." and answered, not paused.
  D. "Voxa, go offline." ran lock_screen instead of pressing the red OFFLINE button.
  E. "Voxa can do so many different things. Voxa, list your capabilities." sent the whole
     sentence (first wake word kept) to the chat model instead of "list your capabilities".

Each test carries the exact transcript from the log. Timings use the monotonic clock the
code uses; the window logic is checked with synthetic timestamps (a fake clock) so the
inside/outside cases are exact.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.agent import intents  # noqa: E402
from voxa.agent.tools import windows  # noqa: E402
from voxa.audio import AudioDevice  # noqa: E402
from voxa.conversation import ConversationController, detect_exit_phrase, strip_wake_word  # noqa: E402
from voxa.ui.state import AssistantState  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

# --------------------------------------------------------------------------- case E

def test_two_wake_words_take_the_text_after_the_last_one() -> None:
    """15:29:24: "Voxa can do so many different things. Voxa, list your capabilities."

    The request is what follows the LAST wake word, not the first occurrence with the
    middle kept.
    """
    heard = "Voxa can do so many different things. Voxa, list your capabilities."
    assert strip_wake_word(heard, "voxa") == "list your capabilities"
    # A single wake word still behaves as before.
    assert strip_wake_word("Voxa, list your capabilities.", "voxa") == "list your capabilities"
    assert strip_wake_word("Voxa open Pluma", "voxa") == "open Pluma"


# --------------------------------------------------------------------------- case C

def test_pause_mishearings_at_the_start_of_the_utterance() -> None:
    """15:30:41: "Box of paws." was "Voxa, pause"."""
    from voxa.pausewords import is_pause_mishearing, is_pause_request

    for heard in ("Box of paws.", "box paws", "Fox pours", "Voks paused", "vox pass", "Box of a pause"):
        assert is_pause_mishearing(heard), heard
        assert is_pause_request(heard, media_playing=False), heard


def test_pause_mishearing_does_not_fire_on_ordinary_sentences() -> None:
    """The rhyme exclusion stays for ordinary sentences: only the exact short command."""
    from voxa.pausewords import is_pause_mishearing, is_pause_request

    for heard in (
        "the fox paws at the door",
        "box of gifts",
        "fox pass the salt",
        "what time is it",
        "pause the music",
        "I need a break",
        "paws",
        "she said the box is here",
    ):
        assert not is_pause_mishearing(heard), heard
        assert not is_pause_request(heard, media_playing=False), heard


# --------------------------------------------------------------------------- case A

def test_followup_needs_wake_for_long_or_third_person_speech() -> None:
    from voxa.endpoint import followup_needs_wake

    # 15:31:04 and 15:27:18 narrate about her in the third person; 12+ words is a monologue.
    assert followup_needs_wake(
        "Okay, I had to pause her manually. Anyway, I've been doing a lot of work on Voxa. "
        "She's definitely come a long way."
    )
    assert followup_needs_wake("And it also matched the skybox to each theme as well, and she can do almost")
    assert followup_needs_wake("Voxa can do so many different things")
    assert followup_needs_wake(" ".join(["word"] * 13))
    # A short addressed follow-up does not.
    assert not followup_needs_wake("and the hallway too")
    assert not followup_needs_wake("what is the weather")
    assert not followup_needs_wake("make it louder")


def test_onset_must_start_inside_the_window(fake_followup) -> None:
    """A clip whose speech began before the window opened (or after it closed) never counts;
    a continuation of a clip that hit the 20 s limit never counts."""
    controller = fake_followup
    controller.followup_started = 100.0
    controller.followup_deadline = 110.0

    controller._last_segment_onset = 105.0
    controller._last_after_limit = False
    assert controller._onset_in_followup_window() is True

    controller._last_segment_onset = 99.0  # speech began before the window opened
    assert controller._onset_in_followup_window() is False

    controller._last_segment_onset = 111.0  # window already closed
    assert controller._onset_in_followup_window() is False

    controller._last_segment_onset = 105.0
    controller._last_after_limit = True  # continuation of a clip that hit the limit
    assert controller._onset_in_followup_window() is False

    controller._last_segment_onset = None  # no speech measured
    assert controller._onset_in_followup_window() is False


# --------------------------------------------------------------------------- harnesses

@pytest.fixture
def fake_followup() -> ConversationController:
    """A controller with a controllable clock, for the pure window-logic checks."""
    return _make_controller(_ConstTranscriber("ignored"), voice_detector=False, max_segment_seconds=0.3)


class _ConstTranscriber:
    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, segment: bytes, language: str, hint: str = "", hotwords: str = "") -> str:
        return self.text


def _make_controller(wake_whisper, *, voice_detector: bool, max_segment_seconds: float):
    prompts: list[str] = []
    exits: list[str] = []
    controller = ConversationController(
        wake_whisper=wake_whisper,
        prompt_whisper=wake_whisper,
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=100,
        voice_detector=voice_detector,
        max_segment_seconds=max_segment_seconds,
        on_woken=lambda: None,
        on_prompt=prompts.append,
        on_status=lambda _status: None,
        on_error=lambda _error: None,
        on_exit=exits.append,
    )
    controller._prompts = prompts
    controller._exits = exits
    return controller


def _feed_utterance(controller: ConversationController) -> None:
    loud = (b"\x00\x10" * 1000, 1000.0)
    for _ in range(5):
        controller.feed(*loud)
    time.sleep(0.25)


def _drain(controller: ConversationController) -> None:
    controller.stop()
    if controller.thread is not None:
        controller.thread.join(timeout=3.0)


def test_narration_in_the_followup_window_is_ignored() -> None:
    """15:31:04: a third-person monologue inside the window must not be answered."""
    controller = _make_controller(_ConstTranscriber(
        "Okay, I had to pause her manually. Anyway, I've been doing a lot of work on Voxa. "
        "She's definitely come a long way."
    ), voice_detector=False, max_segment_seconds=0.3)
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert controller._prompts == []


def test_short_followup_inside_the_window_is_delivered() -> None:
    """The feature rhY keeps: a short addressed follow-up still works without the wake word."""
    controller = _make_controller(_ConstTranscriber("and the hallway too"),
                                  voice_detector=False, max_segment_seconds=0.3)
    controller.start()
    controller.open_followup(6.0)
    _feed_utterance(controller)
    _drain(controller)
    assert controller._prompts == ["and the hallway too"]


def test_narration_before_the_window_opened_is_ignored() -> None:
    """15:27:18: speech that began before the window (37 s after the last reply) never counts."""
    controller = _make_controller(_ConstTranscriber(
        "And it also matched the skybox to each theme as well. So that's a new thing."
    ), voice_detector=False, max_segment_seconds=0.3)
    controller.start()
    controller.open_followup(0.05)
    time.sleep(0.1)  # the window closed before the speech began
    _feed_utterance(controller)
    _drain(controller)
    assert controller._prompts == []


def test_box_of_paws_is_delivered_as_a_pause_not_answered() -> None:
    """15:30:41: "Box of paws." reaches the prompt path so the window pauses her."""
    from voxa.pausewords import is_pause_request

    controller = _make_controller(_ConstTranscriber("Box of paws."),
                                  voice_detector=False, max_segment_seconds=0.3)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert controller._prompts == ["Box of paws."]
    assert controller._exits == []
    # The window pauses on exactly this heard text.
    assert is_pause_request("Box of paws.", media_playing=False) is True


def test_go_offline_exits_instead_of_reaching_the_model() -> None:
    """14:58:43: "Voxa, go offline." ends the conversation (goodbye), never a prompt."""
    controller = _make_controller(_ConstTranscriber("Voxa, go offline."),
                                  voice_detector=False, max_segment_seconds=0.3)
    controller.start()
    _feed_utterance(controller)
    _drain(controller)
    assert controller._exits == ["goodbye"]
    assert controller._prompts == []
    assert detect_exit_phrase("Voxa, go offline.", "voxa") == "goodbye"
    assert detect_exit_phrase("go offline", "voxa") == "goodbye"


# --------------------------------------------------------------------------- window harness (cases B and D)

def _pump(iterations: int = 60) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class FakeAudio:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._active = False
        self.stuck = False
        self.pulse_source = None
        self.reference_source = None
        self.reference_decision = None
        self.canceller = None
        self.hearing_needs_calibration = False
        self.hearing_profile_stale = False
        self.delay_samples = 0
        self.epoch = 0

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def recovering(self) -> bool:
        return False

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        self.calls.append("start")
        self._active = True

    def stop(self) -> None:
        self.calls.append("stop")
        if not self.stuck:
            self._active = False

    def set_echo_mode(self, mode: str, source: str | None = None) -> None:
        self.calls.append(f"echo:{mode}")

    def note_echo_mode(self, mode: str) -> None:
        self._echo_mode = mode

    def reference_via(self) -> str:
        return "none"

    @property
    def timeline(self):
        return None

    @property
    def delay_frac(self):
        return 0.0

    @property
    def delay_confident(self):
        return False

    @property
    def delay_degraded(self):
        return False

    @property
    def pilot_prominence(self):
        return None

    def echo_travel_ms(self):
        return None

    def note_pilot_playback(self) -> None:
        return None

    def set_sink_identifier(self, source: str) -> None:
        self.sink_identifier = source

    def use_own_reference(self, timeline=None) -> None:
        self.reference_source = "own"

    def apply_clock_drift(self) -> None:
        return None

    def apply_hearing_profile(self, reference_source: str | None, microphone: str | None, level=None) -> bool:
        return False

    def echo_path_qualified(self) -> bool:
        return True

    def drain_joint_frames(self) -> list:
        return []

    def echo_measurements(self) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def reference_level(self) -> float:
        return 0.0

    def list_devices(self) -> list:
        return []

    def start_device_watch(self) -> None:
        return None


class FakeSpeech:
    def __init__(self) -> None:
        self.stops = 0
        self.callbacks: dict[str, object] = {}

    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None) -> None:
        self.callbacks = {"started": on_started, "done": on_done, "error": on_error}

    def position(self) -> float:
        return 0.0

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture(scope="module")
def application():
    return make_test_application("io.github.crhy.voxa.vfix1test")


@pytest.fixture
def window(application, tmp_path, monkeypatch):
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
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    win = MainWindow(application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = [AudioDevice(id="mic", name="Microphone")] if "id" in AudioDevice.__dataclass_fields__ else [object()]
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def _state(win) -> AssistantState:
    return win.assistant_model.state


def _open_followup_window(win) -> None:
    win.assistant.activate()
    assert win.conversation is not None
    win.conversation.open_followup(10.0)
    assert win.conversation._followup_open()


def test_screen_lock_closes_the_followup_window(window) -> None:
    """B: the 27-minute survivor. A lock must not leave the window or a pending turn open."""
    _open_followup_window(window)
    windows.ON_LOCK()  # what the lock_screen tool calls
    _pump()
    assert window.conversation is not None
    assert not window.conversation._followup_open()
    assert not window.conversation.waiting_for_prompt
    assert window._follow_up_token is None


def test_pause_closes_the_followup_window(window) -> None:
    _open_followup_window(window)
    window._pause_now()
    _pump()
    assert not window.conversation._followup_open()
    assert not window.conversation.waiting_for_prompt


def test_offline_closes_the_followup_window(window) -> None:
    _open_followup_window(window)
    window.assistant.go_offline()
    _pump()
    assert window.conversation is None
    assert not window.conversation_active


def test_pending_turn_does_not_survive_the_window_time(window) -> None:
    """B: more than followup_seconds of wall time, even while a request is in flight."""
    _open_followup_window(window)
    token = window.assistant.token()
    window._follow_up_token = token
    window.conversation.waiting_for_prompt = True
    window.assistant.prompt_accepted(token)  # THINKING, not LISTENING
    assert _state(window) is AssistantState.THINKING
    window._follow_up_expired(token)
    assert not window.conversation.waiting_for_prompt
    assert not window.conversation._followup_open()


def test_spoken_goodbye_presses_the_red_button_and_never_locks(window, monkeypatch) -> None:
    """D: "go offline" is the red OFFLINE button, never lock_screen."""
    ran: list[str] = []
    asked: list[str] = []
    monkeypatch.setattr(window, "_run_tool", lambda call, *a, **k: ran.append(call.tool))
    monkeypatch.setattr(window, "ask_ai", lambda text=None: asked.append(text))
    window.assistant.activate()

    window._on_conversation_exit("goodbye")
    _pump()
    assert _state(window) is AssistantState.OFFLINE
    assert not window.audio.is_active
    assert window.conversation is None
    assert ran == [] and asked == []
    # "go offline" is never a routed command; "lock the screen" still is.
    assert intents.route("go offline") is None
    assert intents.route("lock the screen") is not None
    assert intents.route("lock the screen").tool == "lock_screen"