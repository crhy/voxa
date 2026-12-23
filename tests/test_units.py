"""Questions about units (#249). "In" was read as "inch", so "What is 5 miles in kilometers?" had three units and went to the model."""

from __future__ import annotations

import pytest

from voxa.agent import calc, units
from voxa.agent.intents import route_spoken


@pytest.mark.parametrize(("said", "answer"), [
    ("What is 5 miles in kilometers?", "5 miles is 8.05 kilometers."), ("Convert 5 miles to kilometers", "5 miles is 8.05 kilometers."), ("How many cups in a liter?", "A liter is 4.23 cups."),
    ("How many cups are there in a gallon?", "A gallon is 16 cups."), ("How many ounces in a pound?", "A pound is 16 ounces."), ("How many ounces per pound?", "A pound is 16 ounces."),
    ("How many ounces are in half a pound?", "Half a pound is 8 ounces."), ("How many minutes is an hour and a half?", "1.5 hours is 90 minutes."), ("How many grams is 2 1/2 pounds?", "2.5 pounds is 1,134 grams."),
    ("How many feet in three quarters of a mile?", "0.75 miles is 3,960 feet."), ("What's 70 degrees Fahrenheit in Celsius?", "70 degrees Fahrenheit is 21.1 degrees Celsius."),
    ("What is 20 degrees in Fahrenheit?", "20 degrees Celsius is 68 degrees Fahrenheit."), ("What's 72\u00b0F in Celsius?", "72 degrees Fahrenheit is 22.2 degrees Celsius."),
    ("What's minus 10 Celsius in Fahrenheit?", "Minus 10 degrees Celsius is 14 degrees Fahrenheit."), ("How many days does a week have?", "A week is 7 days."), ("How many seconds in an hour?", "An hour is 3,600 seconds."),
    ("How fast is 60 miles an hour in kilometers per hour?", "60 miles per hour is 96.56 kilometers per hour."), ("How many litres in a gallon?", "A gallon is 3.79 liters."),
    ("How many square feet in an acre?", "An acre is 43,560 square feet."), ("Can you convert 20 pounds to kilograms please?", "20 pounds is 9.07 kilograms."), ("10 in to cm", "10 inches is 25.4 centimeters."),
])
def test_unit_questions(said, answer) -> None:
    call = route_spoken(said)[0]
    assert call.tool == "calculate"
    assert calc.answer(call.args["expression"]) == answer


@pytest.mark.parametrize(("said", "answer"), [
    ("How tall is 180 centimeters in feet?", "180 centimeters is 5 feet 11 inches."), ("What's 5'11\" in centimeters?", "5 feet 11 inches is 180.3 centimeters."),
    ("How tall is 5 foot 11 in centimeters?", "5 feet 11 inches is 180.3 centimeters."), ("What is 6 feet 2 inches in centimeters?", "6 feet 2 inches is 188 centimeters."),
])
def test_how_tall_somebody_is(said, answer) -> None:
    assert calc.answer(said) == answer


@pytest.mark.parametrize(("said", "answer"), [
    ("How many ounces in a cup?", "A cup is 8 fluid ounces."), ("How many ounces are in a cup of water?", "A cup is 8 fluid ounces."), ("How many cups of milk are in a gallon?", "A gallon is 16 cups."),
    ("How many ounces in a cup of flour?", None), ("How many grams in a cup of sugar?", None),  # that depends on the flour
])
def test_an_ounce_next_to_a_cup_is_a_fluid_ounce(said, answer) -> None:
    assert calc.answer(said) == answer


@pytest.mark.parametrize("said", [
    "How many cups of coffee is too much?", "How many people live in a mile of the coast?", "How many pounds should I lose?", "How many hours until 5 minutes to 3?", "What is 5 miles in pounds?",
    "What is 5 pounds in dollars?", "How many feet in miles?", "In a second", "Two feet", "How many kilometers is a marathon?", "Set a timer for 5 minutes",
])
def test_what_is_not_a_question_about_units(said) -> None:
    assert calc.answer(said) is None


def test_every_pair_of_a_kind_goes_there_and_back() -> None:
    known = list({unit.one: unit for unit in units.WORDS.values() if unit.one != "degree"}.values())
    for src in known:
        for dst in known:
            assert (units.same_kind(src, dst) is not None) == (src.kind == dst.kind or "volume" in {src.kind, dst.kind} and "ounce" in {src.one, dst.one})
            if src.kind == dst.kind:
                assert units.change(units.change(7.0, src, dst), dst, src) == pytest.approx(7.0)
    assert units.change(1, units.WORDS["mile"], units.WORDS["feet"]) == pytest.approx(5280)
    assert units.WORDS["kilometre"] is units.WORDS["km"]


@pytest.mark.parametrize(("said", "tool", "percent"), [
    ("Set the volume to fifty percent", "system_volume", "50"), ("Turn the volume to twenty-five percent", "system_volume", "25"), ("Turn the volume down to 30", "system_volume", "30"),
    ("Set the brightness to a hundred percent", "screen_brightness", "100"), ("Volume thirty percent", "system_volume", "30"),
])
def test_percent_in_words(said, tool, percent) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args["percent"]) == (tool, percent)
