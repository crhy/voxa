"""Guard the never-tested budget/trip helpers of voxa/agent/expenses.py (f533).

These pin what the code measures today for tagged/budgets/set_budget/
spoken_budget/spoken_trip; they are not new expectations. parse_amount,
category_for and add are already covered elsewhere; add(...) builds the
valid expense content used here.
"""

from __future__ import annotations

from datetime import date

from voxa.agent import expenses


def content() -> str:
    text = expenses.add("", date(2026, 11, 2), 12.50, "lunch", "food trip")
    text = expenses.add(text, date(2026, 11, 2), 8.00, "coffee", "")
    text = expenses.add(text, date(2026, 11, 5), 40.00, "gas", "food trip")
    text = expenses.add(text, date(2026, 11, 25), 5.00, "uber", "")
    return text


# --- tagged ---------------------------------------------------------------


def test_tagged_returns_only_trip_tagged_lines():
    assert expenses.tagged(content(), "food trip") == [
        (date(2026, 11, 2), 12.5, "food", "Lunch"),
        (date(2026, 11, 5), 40.0, "transport", "Gas"),
    ]


def test_tagged_empty_tag_matches_nothing():
    assert expenses.tagged(content(), "") == []


def test_tagged_category_word_is_not_a_trip_tag():
    assert expenses.tagged(content(), "food") == []


# --- budgets / set_budget --------------------------------------------------


def test_budgets_without_budget_lines_is_empty():
    assert expenses.budgets(content()) == {}


def test_set_budget_appends_the_exact_budget_line():
    updated = expenses.set_budget(content(), "food", 50.0)
    assert "- budget | food | 50\n" in updated


def test_set_budget_then_budgets_reads_the_category():
    updated = expenses.set_budget(content(), "food", 50.0)
    assert expenses.budgets(updated) == {"food": 50.0}


# --- spoken_budget ----------------------------------------------------------


def test_spoken_budget_without_any_budgets():
    assert expenses.spoken_budget([], {}, date(2026, 11, 25)) == (
        "You have not set any budgets yet."
    )


# --- spoken_trip -------------------------------------------------------------


def test_spoken_trip_sums_categories_of_the_tagged_lines():
    assert expenses.spoken_trip(expenses.tagged(content(), "food trip"), "food trip") == (
        "The Food Trip trip has cost 52 dollars and 50 cents so far: "
        "food 12.5, transport 40."
    )


def test_spoken_trip_without_entries():
    assert expenses.spoken_trip([], "food trip") == (
        "I have nothing logged for the Food Trip trip."
    )
