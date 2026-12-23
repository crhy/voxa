"""Talking over her: nothing you say is lost (#231), and she stops for good, or carries on after a mere noise (#227).

The window's real decision path and the real listener run here. Only the sound, the speech recognition and the
widgets are stand-ins.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.test_vfix8_yield import _window, _yield_outcome
from voxa import interruption_mixin, pipeline_mixin, window
from voxa.attribution import USER, SourceEvidence
from voxa.bargectl import HOLD, INTERRUPT, BargeInController, BargeOutcome, is_acknowledgement
from voxa.controller import AssistantController, ControllerPorts
from voxa.conversation import ConversationController, ConversationHistory
from voxa.interruption_mixin import HESITATION_SECONDS, RESUME_AFTER_SECONDS, SpokenPiece
from voxa.turngate import LiveTurnDirector
from voxa.ui.state import AssistantState

FRAME = 0.04
LOUD = 5000.0


def _sound(marker: int) -> bytes:
    """40 ms of loud sound that can be told apart from every other frame."""
    return np.full(int(16000 * FRAME), 4000 + marker, dtype="<i2").tobytes()


class _Recogniser:
    """Reads the markers back, so a test sees exactly which sound was recognised, in which order."""

    ready = True

    def __init__(self) -> None:
        self.passes: list[list[int]] = []

    def transcribe(self, pcm: bytes, *_args, **_kwargs) -> str:
        frames = np.frombuffer(pcm, dtype="<i2").reshape(-1, int(16000 * FRAME))
        markers = [int(frame[0]) - 4000 for frame in frames if frame[0] >= 4000]
        self.passes.append(markers)
        return " ".join(f"w{marker}" for marker in markers)


@pytest.fixture
def listener():
    heard: list[str] = []
    recogniser = _Recogniser()
    controller = ConversationController(
        wake_whisper=recogniser, prompt_whisper=recogniser, language="en", wake_word="voxa", threshold=450,
        silence_ms=200, max_segment_seconds=20.0, early_silence_ms=100, voice_detector=False,
        on_woken=lambda: None, on_prompt=heard.append, on_status=lambda _text: None, on_error=pytest.fail,
    )
    controller.mute()  # she is speaking
    controller.heard, controller.recogniser = heard, recogniser
    yield controller
    controller.stop()


def _outcome(action: str) -> BargeOutcome:
    if action == "first sound":
        return _yield_outcome()
    return BargeOutcome(action=INTERRUPT, onset=True, generation=0, level=0.6, onset_audio_ms=400.0,
                        heard="no the", raw="no the", source=USER)


@pytest.mark.parametrize("action", ["first sound", "words"])
def test_the_words_that_stop_her_reach_the_request(listener, action) -> None:
    win = _window()
    win.conversation = listener
    listener.start()
    listener.mute()  # her answer begins
    win.assistant = SimpleNamespace(barge_in=lambda _token: True, token=lambda: 0)
    win._toast = lambda _text: None
    win._note_reply_start("Here is a long answer.")
    for _ in range(20):
        listener.feed(bytes(1280), 0.0)
    for marker in range(1, 13):  # "No, the", while she still speaks
        listener.feed(_sound(marker), LOUD)
    if action == "words":
        listener.note_onset(level_floor=1000.0, onset_audio_ms=400.0)
        listener.candidate_text()
        for marker in range(13, 17):  # spoken while those first words were being recognised
            listener.feed(_sound(marker), LOUD)
    listener.recogniser.passes.clear()

    win._apply_barge_decision(_outcome(action))

    first = 17 if action == "words" else 13
    for marker in range(first, first + 10):  # "other one", with the microphone open
        listener.feed(_sound(marker), LOUD)
    assert listener.hearing_someone()
    deadline = time.monotonic() + 5.0
    while (not listener.heard or listener.hearing_someone()) and time.monotonic() < deadline:
        assert listener.heard or listener.hearing_someone()  # without a gap until the words are out
        listener.feed(bytes(1280), 0.0)
        time.sleep(FRAME)
    assert listener.heard == [" ".join(f"w{marker}" for marker in range(1, first + 10))]
    assert not listener.hearing_someone()  # silence is not somebody speaking


def test_no_frame_is_lost_or_doubled_while_the_microphone_opens(listener) -> None:
    listener.feed(_sound(0), LOUD)
    listener.note_onset(level_floor=1000.0)
    talking = threading.Thread(target=lambda: [listener.feed(_sound(n), LOUD) for n in range(1, 2000)])
    talking.start()
    listener.give_floor(words_judged=False)
    talking.join()
    queued = [int(np.frombuffer(listener.queue.get()[0], dtype="<i2")[0]) - 4000 for _ in range(listener.queue.qsize())]
    assert queued == list(range(2000))


def test_words_left_from_an_earlier_check_are_not_put_in_the_users_mouth(listener) -> None:
    listener.feed(_sound(1), LOUD)
    listener.note_onset(level_floor=1000.0)
    assert listener.candidate_text() == "w1"
    listener.give_floor(words_judged=False)
    assert listener.take_turn_prefix()[0] == ""


# --- what she does with the rest of her answer (#227, #228) ----------------------------------------------------


class _Voice:
    """The speech service: a test says how far it got, and when a piece is finished."""

    def __init__(self) -> None:
        self.tap: dict = {}
        self.said: list[str] = []
        self.seconds = 0.0
        self.playing = None

    def speak(self, text, _rate, _voice, **callbacks) -> None:
        self.said.append(text)
        self.playing, self.seconds = callbacks, 0.0

    def prepare(self, text, _rate, _voice, on_ready=None):
        return SimpleNamespace(text=text, discard=lambda: None)

    def speak_prepared(self, item, *, before_play=None, **callbacks) -> None:
        self.speak(item.text, 0, "", **callbacks)

    def finish_piece(self) -> None:
        self.playing["on_done"]()

    def stop(self) -> None:
        self.playing = None

    def position(self) -> float:
        return self.seconds if self.playing else 0.0


class _Listener:
    muted = False
    waiting_for_prompt = False
    someone = False
    last_heard = ""

    def mute(self) -> None:
        self.muted = True

    def give_floor(self, *, words_judged: bool) -> int:
        self.muted, self.waiting_for_prompt = False, True
        return 0

    def arm_prompt(self) -> None:
        self.waiting_for_prompt = True

    def unmute(self) -> None:
        self.muted = False

    def hearing_someone(self) -> bool:
        return self.someone

    def note_onset(self, **_kwargs) -> None: ...

    def consume_request(self) -> None: ...

    def close_span(self) -> None: ...

    def promote_waiting(self) -> bool:
        return False

    @property
    def capture(self):
        return SimpleNamespace(span_seconds=0.0)


ANSWER = ["The Eiffel Tower is in Paris. ",
          "It was finished in 1889, and it is 330 metres tall with its antennas. ",
          "Nearly seven million people from all over the world visit it every year. "]
DOG = "Your dog is called Biscuit."


@pytest.fixture
def talk(monkeypatch):
    """She is in a conversation, one question is already answered, and the second one was just asked."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(interruption_mixin, "time", SimpleNamespace(monotonic=lambda: clock.now))
    for module in (interruption_mixin, pipeline_mixin, window):
        monkeypatch.setattr(module, "idle", lambda call, *args: call(*args))
    timers: list = []
    monkeypatch.setattr(interruption_mixin.GLib, "timeout_add", lambda _ms, call, *args: timers.append((call, args)))

    win = _window()
    win.speech, win.conversation, win._turn = _Voice(), _Listener(), LiveTurnDirector()
    win.assistant = AssistantController(win.assistant_model, ControllerPorts(*[lambda: None] * 5))
    win.assistant_model.set_state(AssistantState.READY)
    win.assistant_model.set_state(AssistantState.THINKING)
    win.conversation_active, win._closing, win._level_source, win._query_task_id = True, False, None, None
    win._query_generation, win.query_cancel = 7, threading.Event()
    win._query = SimpleNamespace(pending_user_generation=7, finish_action_record=lambda *_a, **_k: None,
                                 loading_model_since=None)
    win.response_view, win._get_text, win._scroll_to_end = MagicMock(), lambda _view: "", lambda _view: None
    win.settings = SimpleNamespace(wake_word="voxa", tts_rate=220, face_mode="static", followup_seconds=0)
    win.shell = MagicMock()
    win.ask_button = SimpleNamespace(set_sensitive=lambda _on: None)
    win._reply_voice = lambda: "voice"
    win._toast = lambda _text: None
    win._live_reset = lambda: None
    win.audio.recovering = False
    win._follow_up_token = None
    win.asked = []
    win.ask_ai = win.asked.append
    history = win._conversation_history = ConversationHistory("You are Voxa.", 20)
    history.add_user("What is my dog called?")
    history.add_assistant(DOG)
    history.add_user("Tell me about the Eiffel Tower.")

    def passes(seconds: float) -> None:
        for _ in range(round(seconds / 0.2)):
            clock.now += 0.2
            for timer in list(timers):
                if not timer[0](*timer[1]):
                    timers.remove(timer)

    def hears(words: str) -> None:
        win.conversation.last_heard, win.conversation.waiting_for_prompt = words, False
        win._on_conversation_prompt(words)

    win.passes, win.hears = passes, hears
    question = win.query_cancel
    win.write = lambda text: win._append_response(text, 7, question)
    win.remembers = lambda: [turn["content"] for turn in history.messages()[1:]]
    return win


def _interrupt_in_the_second_sentence(win) -> None:
    for sentence in ANSWER[:2]:
        win.write(sentence)
    win.speech.finish_piece()
    # The voice reports when each word starts, counted from the start of the piece.
    win.speech.playing["on_words"]([(word, index * 0.4, 0.3) for index, word in enumerate(ANSWER[1].split())])
    win.speech.seconds = 2.5  # "It was finished in 1889, and it" has started
    win._apply_barge_decision(_yield_outcome())


def test_she_does_not_go_on_talking_after_you_interrupt_her(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    talk.conversation.someone = True
    talk.write(ANSWER[2])  # the model is still writing
    talk.passes(3.0)
    said = list(talk.speech.said)
    talk.hears("How tall is Big Ben?")
    talk.conversation.someone = False
    talk.write("One more sentence of the old answer. ")
    talk.passes(5.0)
    assert talk.speech.said == said == [text.strip() for text in ANSWER[:2]]
    assert talk.query_cancel.is_set()
    assert talk._query_generation != 7  # what the model still sends is thrown away
    assert talk.asked == ["How tall is Big Ben?"]


def test_she_remembers_what_you_heard_and_her_earlier_answers(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    talk.hears("How tall is Big Ben?")
    assert talk.remembers() == ["What is my dog called?", DOG, "Tell me about the Eiffel Tower.",
                                "The Eiffel Tower is in Paris. It was finished in 1889, and it"]


def test_an_answer_that_was_already_complete_is_not_started_again(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    full = "".join(ANSWER).strip()
    talk._conversation_history.add_assistant(full)  # what the query controller does when the model is done
    talk._query.pending_user_generation = None
    assert talk._early_speech_finish(full, 7), "the whole answer would be read out from the start"
    talk.hears("How tall is Big Ben?")
    talk.passes(5.0)
    assert len(talk.speech.said) == 2
    assert talk.remembers()[1] == DOG
    assert talk.remembers()[-1] == "The Eiffel Tower is in Paris. It was finished in 1889, and it"


def test_after_a_mere_noise_she_carries_on_from_the_clause_she_was_in(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    talk.write(ANSWER[2])
    talk.passes(RESUME_AFTER_SECONDS - 0.4)
    assert len(talk.speech.said) == 2
    talk.passes(0.6)
    assert talk.speech.said[2:] == ["and it is 330 metres tall with its antennas."]
    assert talk.conversation.muted
    assert not talk.conversation.waiting_for_prompt
    assert talk.assistant_model.state is AssistantState.SPEAKING
    talk.speech.finish_piece()
    assert talk.speech.said[3:] == [ANSWER[2].strip()]
    assert not talk.query_cancel.is_set()


def test_a_second_interruption_does_not_make_her_remember_a_clause_twice(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    talk.passes(2.0)
    talk.speech.playing["on_words"]([("and", 0.0, 0.2), ("it", 0.3, 0.2), ("is", 0.6, 0.2), ("330", 0.9, 0.5)])
    talk.speech.seconds = 0.8
    talk._hearing.invalidate()
    talk._hearing._generation = 0
    talk._apply_barge_decision(_yield_outcome())
    talk.hears("Thank you, that is enough.")
    assert talk.remembers()[-1] == "The Eiffel Tower is in Paris. It was finished in 1889, and it is"


def test_a_noisy_room_does_not_make_her_stop_and_start_for_ever(talk) -> None:
    talk.write(ANSWER[0])
    for stops in range(1, 4):
        talk._hearing._generation = 0
        talk._apply_barge_decision(_yield_outcome())
        talk.passes(2.0)
        assert len(talk.speech.said) == min(stops, 2) + 1
        assert talk.speech.playing
    talk._hearing._generation = 0
    talk._apply_barge_decision(BargeOutcome(action=INTERRUPT, generation=0, heard="stop", raw="stop", source=USER))
    assert not talk.speech.playing  # words always stop her


def test_she_waits_while_you_look_for_words(talk) -> None:
    _interrupt_in_the_second_sentence(talk)
    talk.conversation.someone = True
    talk.passes(3.0)
    talk.conversation.someone = False
    talk.hears("Um.")
    assert talk.conversation.waiting_for_prompt  # the next words need no "Voxa"
    talk.passes(HESITATION_SECONDS)
    assert len(talk.speech.said) == 2
    talk.hears("How tall is Big Ben?")
    assert talk.asked == ["How tall is Big Ben?"]


def test_a_result_read_in_one_go_is_held_and_continued_too(talk) -> None:
    talk._query.pending_user_generation = None
    talk._conversation_speak("You have three meetings today. The first one is at nine. The last one is at four.")
    talk.speech.playing["on_words"]([(word, index * 0.4, 0.3) for index, word in enumerate(
        "You have three meetings today The first one is at nine The last one is at four".split())])
    talk.speech.seconds = 2.7  # "The first" has started
    talk._apply_barge_decision(_yield_outcome())
    talk.passes(2.0)
    assert talk.speech.said[1:] == ["The first one is at nine. The last one is at four."]
    assert talk.remembers()[1] == DOG


def test_words_that_are_proven_end_the_answer_at_once(talk) -> None:
    for sentence in ANSWER[:2]:
        talk.write(sentence)
    talk.speech.finish_piece()
    talk._apply_barge_decision(BargeOutcome(action=INTERRUPT, generation=0, heard="no wait", raw="no wait", source=USER))
    talk.passes(5.0)
    assert len(talk.speech.said) == 2
    assert talk.query_cancel.is_set()
    assert talk.remembers()[-1] == "The Eiffel Tower is in Paris."


def test_her_own_echo_changes_nothing_she_remembers(talk) -> None:
    before = talk.remembers()
    talk._conversation_speak("Your timer is done.")
    talk._turn.resume_turn = lambda *_a, **_k: "Your"
    talk.conversation.note_rejected = lambda: None
    talk._apply_barge_decision(BargeOutcome(action="own-voice", generation=0))
    assert talk.remembers() == before


@pytest.mark.parametrize(("text", "words", "seconds", "heard", "again"), [
    ("Well, it is late. Go to bed.", [("Well", 0.0), ("it", 0.5), ("is", 0.7), ("late", 0.9), ("Go", 1.5)], 1.0,
     "Well, it is late.", "it is late. Go to bed."),
    ("Well, it is late. Go to bed.", [], 0.0, "", "Well, it is late. Go to bed."),
    ("Well, it is late. Go to bed.", [("Well", 0.0), ("it", 0.5)], 60.0, "Well, it", "it is late. Go to bed."),
    ("It costs 3.50 euros, tax included.", [("It", 0.0), ("costs", 0.2), ("3.50", 0.5)], 0.6, "It costs 3.50",
     "It costs 3.50 euros, tax included."),
    ("今日は晴れです。明日は雨です。", [("今日", 0.0), ("は", 0.4), ("晴れ", 0.6), ("です", 0.9), ("明日", 1.6)], 1.7,
     "今日は晴れです。明日", "明日は雨です。"),
    # A voice that reports no word times: the speaking rate has to do.
    ("One two three four five six seven eight nine ten.", [], 60.0, "One two three four five six seven eight nine ten.",
     "One two three four five six seven eight nine ten."),
])
def test_where_she_stopped_and_where_she_picks_up_again(text, words, seconds, heard, again) -> None:
    piece = SpokenPiece(text)
    piece.note_words([(word, start, 0.2) for word, start in words])
    stopped, start = piece.split(seconds, 220)
    assert (text[:stopped], text[start:]) == (heard, again)


# --- "yeah", "mm-hm": somebody is listening (#229) -------------------------------------------------------------


@pytest.mark.parametrize("heard", ["Yeah.", "Okay.", "Mm-hm.", "Uh-huh", "Mhm.", "I see.", "Right, right.", "Oh, okay, I see.",
                                   "Sure.", "That makes sense.", "Genau.", "Sí, sí.", "D'accord.", "なるほど。", "嗯。"])
def test_showing_that_you_listen_is_not_an_interruption(talk, heard) -> None:
    assert is_acknowledgement(heard)
    _interrupt_in_the_second_sentence(talk)  # its first sound still stops her for a moment
    talk.hears(heard)
    assert talk.speech.said[2:] == ["and it is 330 metres tall with its antennas."]
    assert talk.asked == []


@pytest.mark.parametrize("heard", ["Yeah, but why?", "Okay stop.", "No.", "Wait.", "Stop.", "Thanks.", "Really?", "Yes or no?",
                                   "Right side", "Okay Voxa, what time is it?", "What?", ""])
def test_anything_more_than_that_still_is(heard) -> None:
    assert not is_acknowledgement(heard)


@pytest.mark.parametrize("stopped_by", ["first sound", "words"])
def test_after_her_own_question_yes_is_the_answer(talk, stopped_by) -> None:
    talk.write("The film starts at eight. Shall I book two seats for you and Sam? ")
    if stopped_by == "words":
        talk._apply_barge_decision(BargeOutcome(action=INTERRUPT, generation=0, heard="Yes.", raw="Yes.", source=USER))
    else:
        talk._apply_barge_decision(_yield_outcome())
    talk.hears("Yes.")
    assert talk.asked == ["Yes."]


@pytest.mark.parametrize(("saying", "heard", "stops"), [
    ("The Eiffel Tower is in Paris.", "Yeah.", False),
    ("The Eiffel Tower is in Paris.", "Mm-hm.", False),
    ("The Eiffel Tower is in Paris.", "Yeah, but why?", True),
    ("Shall I book two seats?", "Yeah.", True),
])
def test_the_word_check_lets_her_go_on_too(saying, heard, stops) -> None:
    now = [0.0]
    control = BargeInController(clock=lambda: now[0], listen_ms=100.0)
    control.note_turn(saying)
    control.reply_started(saying)
    # Measured: a voice that her own playback does not explain.
    user = SourceEvidence(reference_active=True, speaking=True, joint_suspect=True, vad_prob=0.95,
                          echo_explained_db=0.5, residual_db=-20.0, residual_margin_db=15.0)
    decided = []
    for tick in range(200):
        now[0] += 0.02
        outcome = control.observe(0.02 if tick < 100 else 0.9, speaking=True, muted=True,
                                  candidate=lambda: (heard, heard), evidence=user)
        if outcome.action in (HOLD, INTERRUPT):
            decided.append((outcome.action, outcome.reason))
    assert decided
    assert (decided[0][0] == INTERRUPT) is stops
    assert stops or set(decided) == {(HOLD, "backchannel")}
