"""Sentences that reached a tool, but not the right one (#243)."""

from __future__ import annotations

import json

import pytest

from voxa.agent.intents import route_spoken
from voxa.agent.lookups import money
from voxa.agent.tools import lookups as tool
from voxa.agent.tools.rides import ride_quote


@pytest.mark.parametrize("said", ["Order a taxi.", "Call me a cab", "Order me an Uber", "Book me a cab to the station", "I need a taxi to the airport", "Get me a taxi"])
def test_a_taxi_is_not_shopping(said) -> None:
    assert route_spoken(said)[0].tool == "ride_quote"


@pytest.mark.parametrize("said", [
    "Get me a ride home",
    "I need a ride home",
    "Can you get me a ride home?",
    "Order me a ride to the airport",
    "Get me a ride to the station",
    "I want a ride downtown",
    "Could you get me a ride to work",
    "Book me a ride to the airport",
    "Find me a ride home",
    "Hail me a ride to the train station",
])
def test_a_ride_is_not_shopping(said) -> None:
    assert route_spoken(said)[0].tool == "ride_quote"


def test_without_a_place_she_asks_for_it() -> None:
    result = ride_quote({"request": "order a taxi"})
    assert not result.ok and result.speech.startswith("Where do you want to go?")


@pytest.mark.parametrize(("said", "items"), [("Order milk and eggs", "milk and eggs"), ("Order me a pizza", "a pizza"), ("Order some taxi magazines", "taxi magazines")])
def test_shopping_stays_shopping(said, items) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args["items"]) == ("grocery_order", items)


@pytest.mark.parametrize(("said", "query"), [
    ("Play a video about whales", "whales"), ("Play me a video of cats", "cats"), ("Play some videos about volcanoes", "volcanoes"), ("Play the trailer for Dune", "Dune"),
])
def test_a_video_is_not_music(said, query) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("play_video", {"query": query})


@pytest.mark.parametrize(("said", "base", "quote", "amount"), [
    ("What's 50 euros in dollars?", "EUR", "USD", "50"), ("Convert fifty euros to dollars", "EUR", "USD", "50"), ("How many dollars is 20 pounds?", "GBP", "USD", "20"),
    ("How much is $1,200 in euros?", "USD", "EUR", "1200"), ("Change 100 dollars into yen", "USD", "JPY", "100"), ("50 euros in dollars", "EUR", "USD", "50"),
    ("What is the exchange rate from euros to dollars?", "EUR", "USD", None), ("How much is one euro in dollars?", "EUR", "USD", None),
    ("How much is a pound in dollars?", "GBP", "USD", None),
])
def test_money_keeps_its_amount(said, base, quote, amount) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("exchange_rate", {"base": base, "quote": quote, **({"amount": amount} if amount else {})})


@pytest.mark.parametrize("said", ["Convert 5 miles to kilometers", "Put a note in my diary", "How many people live in Rome?", "The man in black", "How many cups is a liter?"])
def test_other_questions_are_not_about_money(said) -> None:
    call = route_spoken(said)[0]
    assert call is None or call.tool != "exchange_rate"


def test_how_an_amount_is_understood() -> None:
    assert money("two hundred euros") == ("200", "EUR")
    assert money("\u20ac12.50") == ("12.5", "EUR")
    assert money("a bag of pounds") == ("", None)


@pytest.mark.parametrize(("args", "said"), [
    ({"base": "EUR", "quote": "USD", "amount": "50"}, "50 euros is about 54.25 U.S. dollars."),
    ({"base": "EUR", "quote": "JPY", "amount": "12.50"}, "12.50 euros is about 14 Japanese yen."),
    ({"base": "EUR", "quote": "USD", "amount": "4000"}, "4,000 euros is about 4,340 U.S. dollars."),
])
def test_what_she_says(monkeypatch, args, said) -> None:
    monkeypatch.setattr(tool, "fetch", lambda url: json.dumps({"date": "2026-12-22", "rate": 1.085}))
    assert tool.exchange_rate(args).speech == said
