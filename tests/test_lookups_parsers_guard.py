"""Guard the never-tested spoken-lookup parsers of voxa/agent/lookups.py (f590).

These pin what the code measures today for flight_code, tracking_number,
market_target, private_company and person_words_ok; they are not new
expectations. currency_code, stock_name, stock_target and STOCK_SYMBOLS
already carry test refs in tests/test_agent_tools_lookups.py and are not
re-guarded here. Pure stdlib re module: no GTK, no audio, no network.
"""

from __future__ import annotations

from voxa.agent import lookups


# --- flight_code ---------------------------------------------------------------


def test_flight_code_spoken_airline_name_with_digits():
    assert lookups.flight_code("united 123") == "UA123"


def test_flight_code_bare_two_char_code_uppercases_airline():
    assert lookups.flight_code("UA 123") == "UA123"
    assert lookups.flight_code("aa 100") == "AA100"


def test_flight_code_strips_leading_flight_word():
    assert lookups.flight_code("delta flight 45") == "DL45"


def test_flight_code_digits_may_be_spoken_as_words():
    assert lookups.flight_code("united one two three") == "UA123"


def test_flight_code_dash_is_normalised_to_a_space():
    assert lookups.flight_code("AA-100") == "AA100"


def test_flight_code_multiword_airline_matches_longest_first():
    assert lookups.flight_code("british airways 3") == "BA3"
    assert lookups.flight_code("jet blue nine") == "B69"
    assert lookups.flight_code("JetBlue 5") == "B65"


def test_flight_code_airline_alone_without_digits_is_none():
    assert lookups.flight_code("lufthansa") is None


def test_flight_code_oh_is_not_a_digit_word():
    assert lookups.flight_code("air france three oh one") is None


def test_flight_code_digits_without_airline_is_none():
    assert lookups.flight_code("one two three") is None


def test_flight_code_empty_is_none():
    assert lookups.flight_code("") is None


# --- tracking_number -----------------------------------------------------------


def test_tracking_number_strips_spaces_and_uppercases():
    assert lookups.tracking_number("1z 3 x 5 5 77 9") == "1Z3X55779"
    assert lookups.tracking_number("1 2 3 4 5 6 7 8") == "12345678"


def test_tracking_number_too_short_is_none():
    assert lookups.tracking_number("abc") is None


def test_tracking_number_non_alnum_is_none():
    assert lookups.tracking_number("a-b-c-d-e-f-g-h") is None


def test_tracking_number_words_are_cleaned():
    assert lookups.tracking_number("too long string") == "TOOLONGSTRING"


def test_tracking_number_exactly_eight_chars_passes_boundary():
    assert lookups.tracking_number("1z3x5577") == "1Z3X5577"
    assert lookups.tracking_number("1z3x557") is None


# --- market_target --------------------------------------------------------------


def test_market_target_generic_prompts_return_empty():
    assert lookups.market_target("") == ""
    assert lookups.market_target("The market") == ""
    assert lookups.market_target("the stock market") == ""
    assert lookups.market_target("Stocks") == ""
    assert lookups.market_target("  Market ") == ""


def test_market_target_normalises_the_requested_thing():
    assert lookups.market_target("apple") == "apple"
    assert lookups.market_target("  the apple  ") == "apple"


# --- private_company ------------------------------------------------------------


def test_private_company_resolves_general_atomics():
    assert lookups.private_company("General Atomics") == "General Atomics"
    assert lookups.private_company("the general atomics stock price") == "General Atomics"
    assert lookups.private_company("general atomics") == "General Atomics"


def test_private_company_public_company_is_none():
    assert lookups.private_company("Lockheed") is None


# --- person_words_ok ------------------------------------------------------------


def test_person_words_ok_real_names_are_true():
    assert lookups.person_words_ok("Ada Lovelace") is True
    assert lookups.person_words_ok("B.B. King") is True


def test_person_words_ok_small_words_are_false():
    assert lookups.person_words_ok("the Rock") is False
    assert lookups.person_words_ok("the of a x") is False


def test_person_words_ok_word_count_bounds_are_two_to_four():
    assert lookups.person_words_ok("a b c d e") is False
    assert lookups.person_words_ok("the") is False
