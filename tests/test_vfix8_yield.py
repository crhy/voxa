"""vfix8: the rc8 self-yield of 2026-12-12 - her own echo took the floor, then she stayed deaf.

Two bugs, both reproduced here from the rc8 barge.log shape (docs/voxatest/live-rc8-20261212):

* ``16:21:34.910 gate-open level=0.159 ... echo=0.247 gain=0.175`` then
  ``16:21:34.914 yield``: the onset rule confirmed an "interruption" whose frame level (0.159)
  sat BELOW what her own learned echo path predicts at the microphone (0.247). A microphone
  quieter than her own playback cannot be a second source; the fast yield took the floor anyway.
* After the yield, NOTHING: ``own_speech.speaking`` stayed True and the barge turn stayed LIVE
  (``turn_ended_at`` never set), so ``speaking_now()`` never ended, the render timeline kept
  serving her own echo as the attribution reference, and every request from 16:21:50 to
  16:23:26 was held as ``self-command-held ... reason='unqualified-echo-at-playback'`` - ~100 s
  of deafness. The YIELD branch of ``_apply_barge_decision`` owes the reply-end bookkeeping the
  INTERRUPT branch has always had (``own_speech.finished()`` window.py:3595,
  ``_note_reply_end()`` window.py:3601); ``SpeechService.stop()`` never fires ``_on_done``, so
  nothing else could end the span.

Case 4b (the 16:48 "no-wake" lines) is NOT this bug - the follow-up window had already expired
(user-end 16:48:37.99 vs the 16:48:37.77 deadline); see the task notes.

The window tests drive the real ``MainWindow`` decision path on a bare instance (the pattern of
tests/test_window_word_timed_live.py): the hearing director's frame-clock half forwards turn
events straight to the REAL ``BargeInController``, so the turn state, the gate and the onset rule
are the shipping code; only the widgets, the audio devices and the transcript are fakes.
"""

from __future__ import annotations

import pytest

from voxa.attribution import USER
from voxa.bargectl import ECHO_TAIL_SECONDS, IGNORED, YIELD, BargeInController, BargeOutcome
from voxa.ownspeech import OwnSpeech
from voxa.refhealth import ReferenceHealth
from voxa.ui.state import AssistantModel, AssistantState

try:  # the window tests need the GTK import; the controller tests do not
    from voxa.window import MainWindow
    HAVE_WINDOW = True
except Exception:  # pragma: no cover
    HAVE_WINDOW = False


class _Clock:
    """A monotonic clock the test advances, shared by the controller and OwnSpeech."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _Hearing:
    """The hearing director's frame-clock half without its worker thread: turn events and the
    reply-end go straight to the real controller, exactly as ``HearingDirector._judge`` does."""

    def __init__(self, controller: BargeInController) -> None:
        self.controller = controller
        self._generation = 0

    def accept(self, outcome: BargeOutcome) -> bool:
        return outcome.generation == self._generation

    def generation(self) -> int:
        return self._generation

    def invalidate(self) -> int:
        self._generation += 1
        self.controller.invalidate()
        return self._generation

    def turn_started(self, text: str) -> None:
        self.controller.note_turn(text)
        self.controller.reply_started(text)

    def piece_spoken(self, text: str) -> None:
        self.controller.note_piece(text)
        self.controller.reply_started(text)

    def reply_ended(self) -> None:
        self.controller.reply_ended()


class _Detector:
    """The cleaned-stream VAD stand-in: the test owns the probability, as the other live-wiring
    tests do (the model itself is exercised in tests/test_voicedetect.py)."""

    last_prob = 0.9
    probs = [0.9]
    voiced = False


class _Conversation:
    def __init__(self) -> None:
        self.audio_evidence = None
        self.last_candidate_words: list = []
        self.last_candidate_span_start = None
        self.turn_from_accepted_overlap = False
        self.unmuted = 0
        self.armed = 0
        self.closed = 0
        self.onsets: list = []
        self._voice_detector = _Detector()

    def note_onset(self, seq=None, *, level_floor=None, onset_audio_ms=None) -> bool:
        self.onsets.append((level_floor, onset_audio_ms))
        return True

    def unmute(self) -> None:
        self.unmuted += 1

    def arm_prompt(self) -> None:
        self.armed += 1

    def close_span(self) -> None:
        self.closed += 1

    def give_floor(self, *, words_judged: bool) -> int:
        self.unmute()
        self.arm_prompt()
        return 0

    def promote_waiting(self) -> bool:
        return False

    def note_endpoint_evidence(self, **_kwargs) -> None:
        return None


class _Audio:
    """The capture path's attribution readings: while the controller says she is speaking, the
    reference carries her echo (the rc8 frame: explained -1.0 dB, residual -3.0 dB); once the
    turn is over and its tail has passed, the render tap has drained and reads silent."""

    timeline = None
    delay_confident = False
    delay_degraded = False

    def __init__(self, speaking) -> None:
        self._speaking = speaking

    def echo_measurements(self):
        if self._speaking():
            return 0.05, -1.0, -3.0
        return 0.0, None, None

    def echo_path_qualified(self) -> bool:
        return True

    def echo_travel_ms(self):
        return None

    @property
    def delay_frac(self) -> float:
        return 0.0

    @property
    def pilot_prominence(self) -> float:
        return 0.0


class _Baseline:
    """The echo path's baseline stand-in: the residual sits UNDER the path's own baseline - the
    rc8 shape, her echo with nothing added on top of it."""

    def note(self, residual):
        return -0.5


class _Speech:
    def __init__(self) -> None:
        self.tap = {"attached": False}
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1

    def position(self) -> float:
        return 0.5


class _Turn:
    ducked = False

    def yield_turn(self, speech, spoken_reply="", played_words=None):
        return None


class _Settings:
    wake_word = "voxa"


def _window():
    """A bare MainWindow (no widgets, no GTK loop) with the real decision path wired to fakes."""
    if not HAVE_WINDOW:
        pytest.skip("no GTK import for the window's decision path")
    clock = _Clock()
    controller = BargeInController(clock=clock)
    win = MainWindow.__new__(MainWindow)
    win._barge_ctl = controller
    # Issue #143: the decision path lands the INTERRUPTED state. A yield happens mid-reply, so
    # the model sits in SPEAKING - the landing is then applied, not refused from the OFFLINE
    # default (where the state table refuses it and the refusal is toasted, not silent).
    win.assistant_model = AssistantModel()
    win.assistant_model.set_state(AssistantState.READY)
    win.assistant_model.set_state(AssistantState.SPEAKING)
    win._hearing = _Hearing(controller)
    win.own_speech = OwnSpeech(clock=clock)
    win.speech = _Speech()
    win.conversation = _Conversation()
    win.audio = _Audio(controller.speaking_now)
    win._echo_baseline = _Baseline()
    win._turn = _Turn()
    win.settings = _Settings()
    win._latest_level = 636.0  # 0.159 on the 0..1 scale - the rc8 onset frame's level
    win._reply_audible_anchor = None
    win._early = None
    win._live_client = None
    win._echo_health_sum = [0.0, 0.0, 0.0, 0]
    win._ref_health = ReferenceHealth(clock=clock)
    win._promote_hold_try = lambda: None
    win._joint_verdicts = lambda: (None, None, None, None, None)
    win.traces: list = []
    win._barge_trace = lambda event, **fields: win.traces.append((event, fields))
    win._set_status = lambda text, busy=False: None
    return win


def _yield_outcome() -> BargeOutcome:
    """The rc8 yield decision: the onset confirmed mid-word while she read "walking"."""
    return BargeOutcome(action=YIELD, onset=True, generation=0, level=0.159,
                        onset_audio_ms=351.5, evidence_ms=351.5, margin_db=15.98)


def _rc8_frames(ctl: BargeInController) -> None:
    """Her reply reading out: 40 frames of reference 1.414 / mic 0.2474 teach the echo path its
    gain (0.2474 / 1.414 = 0.175, predicted echo 0.247 - the rc8 gate-open line's numbers).
    The alignment is degraded (travel -40.8 ms), so no joint verdict exists."""
    for _ in range(40):
        ctl.observe(0.2474, speaking=True, muted=True, mic_db=-30.0,
                    reference_db=-20.0, delay_ms=-40.8, dt_ms=20.0, ref_level01=1.414)


# --- the window's yield owes the reply-end bookkeeping -----------------------------------------

def test_yield_ends_the_own_speech_span() -> None:
    """The YIELD stopped her playback but left the span open: rc8's ~100 s of silence.

    ``SpeechService.stop()`` never fires ``_on_done`` (it only sets the cancel event), so the
    YIELD branch owes the bookkeeping itself. Without it ``own_speech.speaking`` stayed True and
    the barge turn stayed LIVE: ``speaking_now()`` never ended and the render timeline kept
    serving her own echo as the attribution reference.
    """
    win = _window()
    win._note_reply_start("Okay, walking to the kitchen and back in five minutes.")
    win.own_speech.started("Okay, walking to the kitchen and back in five minutes.")
    assert win.own_speech.speaking

    win._apply_barge_decision(_yield_outcome())

    # The span ended: the playback stopped, the reply's turn closed, the render tap reported.
    assert win.own_speech.speaking is False
    assert win._reply_end_noted is True
    assert win.speech.stopped == 1
    assert any(event == "render-tap" for event, _fields in win.traces)
    assert win._barge_ctl.turn_ended_at > 0.0
    # Her echo tail still belongs to her; past it she is no longer "speaking".
    win.own_speech.clock.advance(ECHO_TAIL_SECONDS + 0.5)
    assert not win._barge_ctl.speaking_now()
    # The reply end is a turn boundary: the held capture span does not survive into the next one.
    assert win.conversation.closed == 1
    # Issue #143: a mid-reply yield lands the visible INTERRUPTED state.
    assert win.assistant_model.state is AssistantState.INTERRUPTED


def test_a_request_three_seconds_after_the_yield_is_not_held() -> None:
    """The rc8 deafness: a non-wake request after the yield was held as her own echo.

    Pre-fix the yield left the turn LIVE, so ``_hearing_evidence`` kept reporting
    ``speaking=True`` over a live reference, attribution answered ECHO (explained -1.0 dB,
    residual under the baseline, VAD speech) and ``_prompt_is_self_echo`` held "what is the day
    today" - the ``self-command-held`` lines of 16:21:50..16:23:26. Post-fix the yield ended the
    turn; past its tail the reference reads silent and the same request attributes USER.
    """
    win = _window()
    win._note_reply_start("Okay, walking to the kitchen and back in five minutes.")
    win.own_speech.started("Okay, walking to the kitchen and back in five minutes.")
    win._apply_barge_decision(_yield_outcome())

    win.own_speech.clock.advance(3.0)  # past the 1.5 s tail, inside the 6 s own-speech memory
    assert win.own_speech.active()  # the tail is still hers: the hold check must not fire on it
    ev = win._hearing_evidence()
    assert ev is not None
    assert win.conversation.audio_evidence is not None
    assert win.conversation.audio_evidence.source == USER
    assert win._prompt_is_self_echo("what is the day today") is False


# --- the onset rule: a level below the learned echo is her echo, not a second source -----------

def test_the_rc8_self_yield_onset_is_recognised_as_her_echo() -> None:
    """The rc8 frame: the onset confirmed, but the frame's level (0.159) sat BELOW the 0.247 her
    own playback predicts at the microphone. The floor stays - the level gate and the words carry
    on, visibly (``onset-echo``), exactly like the joint gate's measured-echo block."""
    clock = _Clock()
    events: list = []
    ctl = BargeInController(clock=clock, trace=lambda event, **fields: events.append((event, fields)))
    ctl.note_turn("Okay, walking to the kitchen and back in five minutes.")
    ctl.reply_started("Okay, walking to the kitchen and back in five minutes.")
    _rc8_frames(ctl)
    assert ctl.gate.predicted_echo > 0.2, "the echo path never learned its gain"
    # The user starts talking over her: the mic holds -14.02 dBFS, 15.98 dB over the speaker
    # path's ceiling - the onset rule confirms after 320 ms of audio (16 frames at 20 ms).
    outcomes = [ctl.observe(0.159, speaking=True, muted=True, mic_db=-14.02,
                            reference_db=-20.0, delay_ms=-40.8, dt_ms=20.0, ref_level01=1.414)
                for _ in range(18)]
    predicted = ctl.gate.predicted_echo
    yielded = [index for index, outcome in enumerate(outcomes) if outcome.action == YIELD]
    assert not yielded, (f"frame(s) {yielded} yielded on her own echo: level 0.159 sits below "
                         f"the {predicted:.3f} her playback predicts at the microphone")
    # The floor stays and the level gate carries on, visibly: the same shape as the joint gate's
    # measured-echo block (the candidate path keeps collecting, the words are still judged).
    assert all(outcome.action == IGNORED for outcome in outcomes), [o.reason for o in outcomes]
    assert ctl.stats.get("onset_echo", 0) >= 1
    assert any(event == "onset-echo" for event, _fields in events)


def test_a_real_second_source_still_yields_with_a_learned_echo_path() -> None:
    """The same learned echo path, but the user's frame towers OVER it (0.6 > 0.247): the fast
    yield is unchanged - the guard must not swallow a real interruption."""
    ctl = BargeInController(clock=_Clock())
    ctl.note_turn("Okay, walking to the kitchen and back in five minutes.")
    ctl.reply_started("Okay, walking to the kitchen and back in five minutes.")
    _rc8_frames(ctl)
    assert ctl.gate.predicted_echo > 0.2
    yielded = None
    for _ in range(18):
        outcome = ctl.observe(0.6, speaking=True, muted=True, mic_db=-14.02,
                              reference_db=-20.0, delay_ms=-40.8, dt_ms=20.0, ref_level01=1.414)
        if outcome.action == YIELD:
            yielded = outcome
            break
    assert yielded is not None, "a level over the learned echo must still take the floor"
    assert yielded.onset


def test_the_degraded_path_still_yields() -> None:
    """No echo reference learned (predicted echo 0.0): the guard is inert and the fast yield
    stands - "the gate did not measure" is never evidence of echo (as test_bargein_joint_gate
    pins for the joint-None path)."""
    ctl = BargeInController(clock=_Clock())
    ctl.reply_started("The weather is clear today.")
    yielded = None
    for index in range(24):
        mic_db = -40.0 if index < 2 else -20.0
        outcome = ctl.observe(0.5, speaking=True, muted=True, mic_db=mic_db,
                              reference_db=-30.0, delay_ms=200.0, dt_ms=20.0)
        if outcome.action == YIELD:
            yielded = outcome
            break
    assert yielded is not None
    assert yielded.onset
    assert ctl.stats.get("onset_echo", 0) == 0, "the inert guard must not count anything"