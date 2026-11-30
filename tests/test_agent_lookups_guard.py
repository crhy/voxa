"""Guard the never-tested pure look-up helpers of voxa/agent/lookups.py (issue f532).

These pin what flight_code, tracking_number, market_target, private_company and
person_words_ok measure today; they are not new expectations. currency_code,
stock_name and stock_target already have test refs and are not re-guarded here.
Offline import: re only, no GTK, no audio, no network, no display.
"""

from __future__ import annotations

from voxa.agent import lookups


# --- flight_code -------------------------------------------------------------------


def test_flight_code_named_airline_with_digits():
    assert lookups.flight_code("united 123") == "UA123"


def test_flight_code_spoken_two_letter_code():
    assert lookups.flight_code("UA 123") == "UA123"


def test_flight_code_drops_the_word_flight():
    assert lookups.flight_code("delta flight 45") == "DL45"


def test_flight_code_two_word_airline_name():
    assert lookups.flight_code("jet blue 8") == "B68"


def test_flight_code_digits_spoken_as_words():
    assert lookups.flight_code("united one two three") == "UA123"


def test_flight_code_british_airways():
    assert lookups.flight_code("british airways 249") == "BA249"


def test_flight_code_air_canada():
    assert lookups.flight_code("air canada 101") == "AC101"


def test_flight_code_unknown_airline_is_none():
    assert lookups.flight_code("nope 999") is None


def test_flight_code_empty_is_none():
    assert lookups.flight_code("  ") is None


def test_flight_code_letters_after_the_name_are_not_digits():
    assert lookups.flight_code("lufthansa lh7") is None


def test_flight_code_two_letter_code_without_space_is_none():
    assert lookups.flight_code("BA0") is None


def test_flight_code_airline_without_digits_is_none():
    assert lookups.flight_code("delta") is None


def test_flight_code_non_digit_token_is_none():
    assert lookups.flight_code("aa 12b3") is None


# --- tracking_number ----------------------------------------------------------------


def test_tracking_number_uppercases_and_joins_spaces():
    assert lookups.tracking_number("1Z 999 AA1 013 4567 8901") == "1Z999AA101345678901"


def test_tracking_number_short_letters_and_digits():
    assert lookups.tracking_number("ab cd ef 12") == "ABCDEF12"


def test_tracking_number_plain_eight_digits():
    assert lookups.tracking_number("12345678") == "12345678"


def test_tracking_number_six_alnum_is_too_short():
    assert lookups.tracking_number("1z9999") is None


def test_tracking_number_six_letters_digits_is_too_short():
    assert lookups.tracking_number("abc123") is None


def test_tracking_number_seven_digits_is_too_short():
    assert lookups.tracking_number("1234567") is None


def test_tracking_number_punctuation_is_not_alnum():
    assert lookups.tracking_number("!bad0000") is None


# --- market_target -------------------------------------------------------------------


def test_market_target_empty_is_generic():
    assert lookups.market_target("") == ""


def test_market_target_bare_market_is_generic():
    assert lookups.market_target("market") == ""


def test_market_target_stock_market_is_generic():
    assert lookups.market_target("stock market") == ""


def test_market_target_stocks_is_generic():
    assert lookups.market_target("stocks") == ""


def test_market_target_the_stock_market_is_generic():
    assert lookups.market_target("the stock market") == ""


def test_market_target_strips_leading_the_and_lowercases():
    assert lookups.market_target("The  Apple") == "apple"


def test_market_target_collapses_surrounding_spaces_before_stripping_the():
    assert lookups.market_target("  the Microsoft  ") == "microsoft"


def test_market_target_non_generic_word_survives():
    assert lookups.market_target("gold") == "gold"


# --- private_company -----------------------------------------------------------------


def test_private_company_exact_name_returns_display_name():
    assert lookups.private_company("General Atomics") == "General Atomics"


def test_private_company_funnels_through_stock_name():
    assert lookups.private_company("general atomics stock price") == "General Atomics"


def test_private_company_public_company_is_none():
    assert lookups.private_company("apple") is None


def test_private_company_empty_is_none():
    assert lookups.private_company("") is None


# --- person_words_ok -----------------------------------------------------------------


def test_person_words_ok_two_words():
    assert lookups.person_words_ok("Ada Lovelace") is True


def test_person_words_ok_two_word_name():
    assert lookups.person_words_ok("Neil Armstrong") is True


def test_person_words_ok_three_words():
    assert lookups.person_words_ok("Marie Curie Sanger") is True


def test_person_words_ok_four_words_is_the_upper_bound():
    assert lookups.person_words_ok("Y T V W") is True


def test_person_words_ok_one_word_is_false():
    assert lookups.person_words_ok("Bob") is False


def test_person_words_ok_stop_word_rejected():
    assert lookups.person_words_ok("the rock") is False
