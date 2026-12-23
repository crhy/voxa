"""How she speaks, and what "that" is: "speak slower" (#245), "say that again" (#246), "write that down" (#247)."""

from __future__ import annotations

import pytest

from voxa.agent.intents import route_spoken
from voxa.agent.result import ToolResult
from voxa.agent.tools import memory_facts, notes, talking, typing


@pytest.mark.parametrize(("said", "change", "how_much"), [
    ("Speak slower", "slower", ""), ("Can you talk more slowly?", "slower", ""), ("Slow down a little", "slower", "a little"), ("Speak a bit slower, please", "slower", "a bit"),
    ("You're talking too fast", "slower", ""), ("You are way too fast", "slower", "way"), ("That was too fast for me", "slower", ""), ("Not so fast!", "slower", ""),
    ("Speak faster", "faster", ""), ("You're too slow", "faster", ""), ("Speed up a bit", "faster", "a bit"), ("Talk a lot faster", "faster", "a lot"),
    ("Speak normally again", "normal", ""), ("Go back to your normal speed", "normal", ""),
])
def test_her_speed(said, change, how_much) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("speaking_speed", {"change": change, "how_much": how_much})


@pytest.mark.parametrize(("said", "action"), [
    ("Speak louder", "louder"), ("You're too quiet", "louder"), ("Talk a bit louder", "louder"), ("Lower your voice", "quieter"), ("Speak more softly", "quieter"), ("You're too loud", "quieter"),
])
def test_her_loudness(said, action) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("system_volume", {"action": action})


@pytest.mark.parametrize("said", ["The car is too fast", "It is too slow", "Why do you speak so fast?", "How fast is a cheetah?", "He is talking too fast", "Remember that?", "Remember it?",
                                  "Remember that time we went to the beach?", "You speak", "Quickly"])
def test_ordinary_sentences_stay_ordinary(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.fixture
def voice(monkeypatch):
    kept = [220]
    monkeypatch.setattr(talking, "get_rate", lambda: kept[-1])
    monkeypatch.setattr(talking, "set_rate", kept.append)
    return kept


def test_slower_faster_and_normal_are_kept(voice) -> None:
    for change, how_much, rate in (("slower", "", 190), ("slower", "a little", 175), ("slower", "a lot", 115), ("slower", "way", 80), ("faster", "", 110), ("normal", "", 220)):
        assert talking.speaking_speed({"change": change, "how_much": how_much}).ok
        assert voice[-1] == rate


def test_she_says_so_when_there_is_nothing_slower(voice) -> None:
    voice.append(80)
    assert talking.speaking_speed({"change": "slower"}).speech == "I can't speak any slower than this."
    assert voice[-1] == 80


@pytest.mark.parametrize("said", ["Say that again slower", "Can you repeat that a bit slower?", "Say it again, but more slowly", "Repeat that slowly"])
def test_the_same_again_but_slower(voice, monkeypatch, said) -> None:
    monkeypatch.setattr(typing, "LAST_REPLY", "The train leaves at nine.")
    call = route_spoken(said)[0]
    assert (call.tool, talking.say_again(call.args).speech, voice[-1]) == ("say_again", "The train leaves at nine.", 190)


@pytest.fixture
def written(monkeypatch):
    seen = []
    done = lambda name, key: lambda args: (seen.append((name, args[key])), ToolResult.success(""))[1]  # noqa: E731
    monkeypatch.setattr(notes, "_take_note_handler", done("note", "text"))
    monkeypatch.setattr(typing, "_type_text_handler", done("type", "text"))
    monkeypatch.setattr(memory_facts, "_remember_fact_handler", done("remember", "fact"))
    monkeypatch.setattr(typing, "LAST_REPLY", "Everest is 8,849 meters high.")
    return seen


@pytest.mark.parametrize(("before", "said", "result"), [
    ("How high is Everest?", "Write that down", ("note", "Everest is 8,849 meters high")),
    ("Tell me how high Everest is", "Make a note of that", ("note", "Everest is 8,849 meters high")),
    ("I want to know how high Everest is", "Take that down", ("note", "Everest is 8,849 meters high")),
    ("My car is parked on level three.", "Remember that", ("remember", "My car is parked on level three")),
    ("The plumber comes on Friday", "Please write it down", ("note", "The plumber comes on Friday")),
    ("The plumber comes on Friday", "Write down what you said", ("note", "Everest is 8,849 meters high")),
    ("How high is Everest?", "Type that", ("type", "Everest is 8,849 meters high.")),
    ("How high is Everest?", "Type what I said", ("type", "How high is Everest?")),
    ("", "Type your last answer", ("type", "Everest is 8,849 meters high.")),
])
def test_that_is_what_was_just_said(written, monkeypatch, before, said, result) -> None:
    monkeypatch.setattr(talking, "before", before)
    call = route_spoken(said)[0]
    assert call.tool == "use_that" and talking.use_that(call.args).ok
    assert written == [result]


def test_with_nothing_said_yet_she_asks(written, monkeypatch) -> None:
    monkeypatch.setattr(typing, "LAST_REPLY", "")
    monkeypatch.setattr(talking, "before", "")
    assert talking.use_that({"how": "note"}).speech == "What should I write down?"
    assert written == []


@pytest.mark.parametrize(("said", "tool", "text"), [
    ("Write that down: buy milk", "take_note", "buy milk"), ("Note that the car needs oil", "take_note", "the car needs oil"), ("Type hello world", "type_text", "hello world"),
    ("Remember that my car is on level three", "remember_fact", "my car is on level three"), ("Say that you love me", "say_text", "that you love me"),
])
def test_with_the_words_themselves_nothing_changes(said, tool, text) -> None:
    call = route_spoken(said)[0]
    assert call.tool == tool and text in call.args.values()
