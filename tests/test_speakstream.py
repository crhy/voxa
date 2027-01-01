"""Speak-while-writing: sentences are released as soon as they are complete."""

from __future__ import annotations

import pytest

from voxa.speakstream import SentenceFeeder, is_thinking_model, looks_like_reasoning


def test_first_sentence_is_released_as_soon_as_it_is_complete() -> None:
    feeder = SentenceFeeder()
    assert feeder.feed("Spaced Linux is a ") == []
    assert feeder.feed("Devuan-based distribution. It uses") == ["Spaced Linux is a Devuan-based distribution."]
    assert feeder.released_any


def test_a_tiny_opening_fragment_waits_for_more() -> None:
    feeder = SentenceFeeder()
    assert feeder.feed("Sure. ") == []  # too short to be worth a separate utterance
    assert feeder.feed("Here is what I found about it. More") == ["Sure. Here is what I found about it."]


def test_later_pieces_are_longer_and_nothing_is_lost_or_repeated() -> None:
    feeder = SentenceFeeder()
    text = "The first sentence is here. Short one. Another short. " + "This later sentence is long enough to be released on its own merits. Tail"
    out: list[str] = []
    for index in range(0, len(text), 7):
        out += feeder.feed(text[index:index + 7])
    out += feeder.finish()
    assert " ".join(out) == text
    assert out[0] == "The first sentence is here."


def test_the_rest_of_a_sentence_she_has_begun_does_not_wait_for_more_text() -> None:
    """The later-piece minimum held it back, so she went silent in mid-sentence (#147)."""
    feeder = SentenceFeeder()
    assert feeder.feed("I'm not sure about that, but I ") == ["I'm not sure about that,"]
    assert feeder.feed("can look it up. ") == ["but I can look it up."]
    assert feeder.feed("Give me a second. ") == []  # a new short sentence still joins the next one
    feeder = SentenceFeeder()
    assert feeder.feed("明日の東京の天気については、") == ["明日の東京の天気については、"]
    assert feeder.feed("晴れです。") == ["晴れです。"]


def test_a_long_sentence_without_a_breath_still_starts_before_it_is_complete() -> None:
    feeder = SentenceFeeder()
    text = "For the sauce you will want ripe tomatoes, a large onion, two cloves of garlic, olive oil and plenty of fresh basil leaves"
    out = [piece for word in text.split() for piece in feeder.feed(word + " ")]
    assert len(out) == 1 and out[0].endswith(",") and text.startswith(out[0])


def test_finish_uses_the_cleaned_answer_and_keeps_what_was_already_spoken() -> None:
    feeder = SentenceFeeder()
    spoken = feeder.feed("Paris is the capital of France. It is")
    rest = feeder.finish("Paris is the capital of France. It is on the Seine.")
    assert spoken == ["Paris is the capital of France."]
    assert rest == ["It is on the Seine."]


def test_finish_with_nothing_left_returns_nothing() -> None:
    feeder = SentenceFeeder()
    feeder.feed("One complete sentence here. ")
    assert feeder.finish() == []


def test_decimal_points_and_abbreviations_inside_a_sentence_do_not_split_it_early() -> None:
    feeder = SentenceFeeder()
    assert feeder.feed("Version 3.14 was") == []  # "3.14" has no space after the dot


def test_thinking_models_and_scratchpads_are_recognised() -> None:
    assert is_thinking_model("hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S")
    assert is_thinking_model("deepseek-r1:14b")
    assert not is_thinking_model("qwen2.5:0.5b") and not is_thinking_model("phi4:14b")
    assert looks_like_reasoning("<think>hmm") and looks_like_reasoning("so the answer</think>") and not looks_like_reasoning("Hello.")


def test_the_first_piece_is_the_first_clause_of_the_reply() -> None:
    """vs1 (#147/#148): she speaks the first clause, not the first full stop."""
    sentence = "Well, the capital of France is Paris, and it has about two million people."
    for chunks in ([word + " " for word in sentence.split()],
                   [sentence[i:i + 5] for i in range(0, len(sentence), 5)]):
        feeder = SentenceFeeder()
        pieces: list[str] = []
        for chunk in chunks:
            pieces += feeder.feed(chunk)
        pieces += feeder.finish()
        assert pieces[0] == "Well, the capital of France is Paris,", chunks
        assert " ".join(pieces) == sentence


def test_a_number_or_an_abbreviation_is_never_split() -> None:
    feeder = SentenceFeeder()
    pieces = feeder.feed("It costs about 3.5 million euros in total for the whole project")
    assert any("3.5 million" in piece for piece in pieces), pieces
    assert not any(piece.endswith("3.") or piece.startswith("5 ") for piece in pieces), pieces
    feeder = SentenceFeeder()
    pieces = feeder.feed("Use tools e.g. a hammer and a drill to fix the shelf today")
    assert any("e.g." in piece for piece in pieces), pieces
    assert not any(piece.endswith("e.") or piece.startswith("g.") for piece in pieces), pieces


def test_a_long_comma_free_sentence_is_cut_at_ten_words() -> None:
    feeder = SentenceFeeder()
    pieces: list[str] = []
    for word in "The report covers every quarter of the year and summarises the results".split():
        pieces += feeder.feed(word + " ")
    assert pieces and pieces[0] == "The report covers every quarter of the year and summarises"
    assert len(pieces[0].split()) == 10


def test_piece_order_is_preserved() -> None:
    text = ("The capital of France is Paris, and it has about two million people. "
            "The river Seine runs through the city. It is 777 kilometres long.")
    feeder = SentenceFeeder()
    pieces: list[str] = []
    for index in range(0, len(text), 6):
        pieces += feeder.feed(text[index:index + 6])
    pieces += feeder.finish()
    assert " ".join(pieces) == text
    assert pieces[0] == "The capital of France is Paris,"


def test_a_cancelled_reply_speaks_nothing_more() -> None:
    """vs1: a reply cancelled mid-stream speaks only what was already released; the rest is gone."""
    pytest.importorskip("gi")  # the window pump needs GTK, which the plain unit-test job lacks
    from types import SimpleNamespace

    from voxa.interruption_mixin import InterruptionMixin
    from voxa.window import MainWindow

    class _FakeSpeech:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        def speak(self, text, rate, voice, *, on_started, on_done, on_error, on_words=None, before_play=None):  # noqa: ANN001
            self.spoken.append(text)

        def speak_prepared(self, item, *, on_started, on_done, on_error, on_words=None, before_play=None):  # noqa: ANN001
            self.spoken.append(item[1])

        def prepare(self, text, rate, voice, on_ready=None):  # noqa: ANN001
            return ("prepared", text)

    class _FakeWindow(InterruptionMixin):
        _early_speech_feed = MainWindow._early_speech_feed
        _early_speech_pump = MainWindow._early_speech_pump
        _early_speech_part_done = MainWindow._early_speech_part_done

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
            self._speaking = None
            self._hearing = SimpleNamespace(piece_spoken=lambda *_a: None, piece_started=lambda *_a: None)
            self._turn = SimpleNamespace(note_reply=lambda *_a: None)
            self.own_speech = SimpleNamespace(started=lambda *_a: None)
            self._early = None

        def _reply_voice(self):  # noqa: ANN001
            return "en-US-AriaNeural"

        def _note_reply_start(self, _piece):  # noqa: ANN001
            pass

        def _stage_piece_transition(self) -> None:
            pass

        def _stage_piece_end(self) -> None:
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

    win = _FakeWindow()
    win._early_speech_feed("Well, the capital of France ", 1)  # nothing speakable yet
    win._early = None  # the reply is cancelled before its first piece
    win._early_speech_feed("The river Seine runs through Paris, ", 2)  # a new reply starts fresh
    win._early_speech_feed("and it is 777 kilometres long.", 2)
    win._early_speech_part_done(2)  # the first piece finished playing; the next one follows
    assert win.speech.spoken == ["The river Seine runs through Paris,", "and it is 777 kilometres long."]
    assert not any("Well, the capital" in piece for piece in win.speech.spoken)
