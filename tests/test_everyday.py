"""Everyday ways to ask for something reach the right tool, and ordinary talk does not (#234)."""

from __future__ import annotations

import pytest

from voxa.agent import everyday
from voxa.agent.everyday import plain_request
from voxa.agent.intents import route, route_spoken
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import default_registry


@pytest.mark.parametrize(("said", "tool"), [
    ("It's way too loud in here.", "system_volume"), ("I can barely hear you", "system_volume"), ("I could use some music", "play_music"),
    ("Some jazz would be nice", "play_music"), ("Who sings this song?", "now_playing"), ("Skip this song", "media_control"),
    ("Say that one more time", "repeat_last"), ("I didn't catch that", "repeat_last"),
    ("The pasta needs ten minutes", "set_timer"), ("How long until the timer goes off?", "timer_left"),
    ("Give me a shout in ten minutes to check the oven", "set_reminder"),
    ("We're out of milk", "list_add"), ("We need eggs and bread", "list_add"), ("What do we need from the store?", "list_read"),
    ("Do I need an umbrella today?", "local_weather"), ("Is it going to be cold tonight?", "local_weather"),
    ("What's going on in the world today?", "local_news"), ("Read me the news", "local_news"),
    ("Do I have anything on tomorrow?", "calendar_day"), ("Did anyone email me?", "mail_summary"),
    ("Is my battery okay?", "battery_level"), ("Why is my computer so slow?", "top_cpu"), ("Am I running out of space?", "disk_space"),
    ("My eyes hurt, the screen is so bright", "change_theme"), ("I'm hungry, where's the closest pizza place?", "find_nearby"),
    ("Could you maybe put some music on please?", "play_music"), ("There are too many windows open", "minimize_all"),
])
def test_an_everyday_way_to_ask(said, tool) -> None:
    call = route_spoken(said)[0]
    assert call is not None and call.tool == tool


@pytest.mark.parametrize("said", [
    "My eyes hurt from crying.", "We're out of time.", "I'm out of ideas.", "We need to talk.", "I need some time alone.", "I need a friend.",
    "It's getting dark in here.", "The party was too loud.", "It was cold in Norway.", "I feel like jazz is dying.", "Tell me something about whales.",
    "What do you think about dark chocolate?", "I love the radio.", "My sister is out of hospital.", "He said he would email me.",
    "I had chicken for dinner.", "Time flies.", "What is love?", "Let me know what you think.", "I'm tired and it's too loud at work.",
    "The news makes me sad.", "I saw a video about whales yesterday.", "How cold was the war?", "I need your advice.",
])
def test_ordinary_talk_stays_talk(said) -> None:
    assert plain_request(said) is None
    assert route_spoken(said)[0] is None


def test_every_plain_command_is_one_her_rules_know_and_none_does_harm() -> None:
    """A guess may only do what is easily undone: nothing here deletes, sends or buys."""
    registry = default_registry()
    slots = {"when": "ten minutes", "n": "five", "u": "minutes", "l": "shopping", "s": "on", "k": "place", "r": "dollars", "day": "today"}
    for _pattern, target in everyday._ASKS:
        if isinstance(target, str):
            slots["q"] = {"what time is it in {q}": "Tokyo", "exchange rate {q} to {r}": "euros"}.get(target, "jazz")
            command = everyday.re.sub(r"\{(\w+)(?:\|\w*)?\}", lambda slot: slots[slot[1]], target)
            if command.startswith("remind me"):
                command = "remind me in ten minutes to stretch"
            call = route(command)
            assert call is not None, command
            tool = call.tool
        else:
            tool = target[0]
        assert registry.get(tool).risk <= RiskLevel.REVERSIBLE, (target, tool)


def test_the_words_reach_the_tool_whole() -> None:
    assert route("I'm hungry, where's the closest pizza place?").args == {"what": "pizza place"}
    assert route("Where is the nearest pharmacy?").args == {"what": "pharmacy"}
    assert route("We need eggs and bread").args["item"] == "eggs and bread"
