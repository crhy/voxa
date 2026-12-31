"""Ordinary sentences that begin like a command belong to the conversation (#235)."""

from __future__ import annotations

import pytest

from voxa.agent.intents import route, route_spoken
from voxa.agent.talk import is_talk
from voxa.apps import plausible_app_name


@pytest.mark.parametrize("said", [
    # These changed or deleted something the user had saved.
    "My address is the same as before.", "My address is still the same.", "Remember when we went to the beach?", "Remember me?",
    "Remember the time we got lost?", "Forget about it.", "Forget about him.",
    "My name is Sam and my dog is called Biscuit.", "My name is on the list.", "My name is not important.",
])
def test_talk_changes_nothing_that_is_saved(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.mark.parametrize("said", [
    "I read a great book about the sea.", "The book was better than the film.", "I have some reservations about this plan.",
    "What would you do?", "How do I get to know new people?", "She booked a flight to Rome.", "Open minds are rare these days.",
    "Launch day was stressful.", "Start with the basics.", "Open up to me.", "Close friends are hard to find.",
    "Quit smoking is my goal.", "Close enough.", "Play is important for children.", "Watch out!", "Watch your mouth.",
    "Type two diabetes runs in my family.", "Write what you know, they say.", "Look, I'm not angry.",
    "Stop, you're making me laugh.", "Look at that, it's snowing.", "Go on.", "Go ahead, I'm listening.",
])
def test_talk_runs_no_tool(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.mark.parametrize("said", [
    "The ride home was long",
    "I got a ride home from my brother",
    "She gave me a ride home",
    "The taxi ride was cheap",
    "He drove me home",
    "We rode home together",
    "The Uber ride was smooth",
    "She called me a cab",
    "I liked the ride",
    "The cab driver was friendly",
])
def test_ride_talk_is_not_a_request(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.mark.parametrize(("said", "tool", "args"), [
    ("My address is 12 Oak Street.", "set_home_address", {"home_address": "12 Oak Street"}),
    ("My name is Sam, by the way.", "set_name", {"name": "Sam"}),
    ("My name is Dr. Jane Smith.", "set_name", {"name": "Dr. Jane Smith"}),
    ("Remember that the gate is locked.", "remember_fact", {"fact": "the gate is locked"}),
    ("Remember the day of the party is Friday.", "remember_fact", {"fact": "the day of the party is Friday"}),
    ("Forget about the spare key.", "forget_fact", {"topic": "the spare key"}),
    ("I'd like to book a table for two at Luigi's.", "reservation_plan", {"request": "I'd like to book a table for two at Luigi's"}),
    ("We'd like a table for two at Luigi's, can you book it?", "reservation_plan", None),
    ("What would you do next?", "suggest_next_action", {}),
    ("How do I get to work?", "directions", {"destination": "work"}),
    ("Book a flight to Rome.", "find_deal", {"request": "Book a flight to Rome"}),
    ("Open Firefox.", "open_app", {"name": "Firefox"}),
    ("Close Firefox.", "close_app", {"name": "Firefox"}),
    ("Turn on the lights.", "home_turn", {"name": "lights", "state": "on"}),
])
def test_the_real_request_next_to_it_still_works(said, tool, args) -> None:
    call = route(said)
    assert call is not None and call.tool == tool
    assert args is None or call.args == args


@pytest.mark.parametrize("said", [
    "open the file that is on my desktop", "check what is on my calendar", "run the program that was open", "start the timer",
    "look at this and tell me what it is", "stop the music", "stop, it's too loud", "look it up", "save the file", "turn around the image", "go on YouTube",
])
def test_a_command_is_not_talk(said) -> None:
    assert not is_talk(said)


def test_a_piece_of_a_sentence_is_no_app_name() -> None:
    assert not plausible_app_name("minds are rare these days")
    assert not plausible_app_name("with the basics")
    assert plausible_app_name("LibreOffice Writer")
