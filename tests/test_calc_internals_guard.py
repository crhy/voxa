"""Guard the never-tested calc grammar internals (issue f526).

These pin what voxa/agent/calc.py measures today for its private helpers;
they are not new expectations. The public API (evaluate/answer/parse_number)
is covered by test_calculator.py and test_calc_instruction_forms.py.
"""

from __future__ import annotations

import pytest

from voxa.agent import calc


# --- number-word value helpers -------------------------------------------


def test_words_value_hundred_and_five():
    assert calc._words_value(["three", "hundred", "and", "five"]) == 305.0


def test_words_value_and_needs_a_hundred_first():
    # an "and" without a preceding "hundred" refuses
    assert calc._words_value(["five", "and", "six"]) is None


def test_words_value_empty_is_none():
    assert calc._words_value([]) is None


def test_words_value_hundred_five_without_and():
    assert calc._words_value(["three", "hundred", "five"]) == 305.0


def test_words_to_value_hundred_five():
    assert calc._words_to_value(["three", "hundred", "five"]) == 305.0


def test_words_to_value_point_fraction():
    assert calc._words_to_value(["three", "point", "one", "four"]) == 3.14


def test_words_to_value_empty_is_none():
    assert calc._words_to_value([]) is None


def test_words_to_value_fraction_digits_must_be_below_ten():
    # "hundred" is not a fraction digit
    assert calc._words_to_value(["three", "point", "one", "hundred"]) is None


# --- lead-in stripping and instruction rewrites ---------------------------


def test_strip_lead_in_plain():
    assert calc._strip_lead_in("what is 2+2?") == "2+2"


def test_strip_lead_in_the_and_equals():
    # lead-in removed, leading "the " removed, trailing "equals" removed
    assert calc._strip_lead_in("what is the square root of 81 equals") == "square root of 81"


def test_rewrite_divide_by():
    assert calc._rewrite_instructions("divide 100 by 4") == "100 divided by 4"


def test_rewrite_add_and():
    assert calc._rewrite_instructions("add 15 and 20") == "15 plus 20"


def test_rewrite_subtract_from_swaps_operands():
    assert calc._rewrite_instructions("subtract 10 from 50") == "50 minus 10"


def test_rewrite_sum_of():
    assert calc._rewrite_instructions("the sum of five and seven") == "five plus seven"


def test_rewrite_difference_between():
    assert calc._rewrite_instructions("the difference between 9 and 4") == "9 minus 4"


def test_rewrite_polite_lead():
    assert calc._rewrite_instructions("please divide 100 by 4") == "100 divided by 4"


def test_rewrite_polite_trailing():
    assert calc._rewrite_instructions("divide 100 by 4 please") == "100 divided by 4"


def test_rewrite_capital_is_unchanged():
    # the regexes are lowercase: a capital M is left alone
    assert calc._rewrite_instructions("Multiply 7 by 8") == "Multiply 7 by 8"


def test_rewrite_hyphenated_word_is_unchanged():
    # hyphenated words are not number words
    assert calc._rewrite_instructions("add twenty-one and two") == "add twenty-one and two"


# --- tokeniser and written multiplication signs --------------------------------------


def test_tokenise_well_formed():
    assert calc._tokenise("3 + 4 times 2") == [
        ("num", 3.0),
        ("+", None),
        ("num", 4.0),
        ("*", None),
        ("num", 2.0),
    ]


def test_tokenise_junk_word_is_none():
    assert calc._tokenise("3 + banana") is None


def test_tokenise_number_words_fold_into_one_value():
    assert calc._tokenise("three hundred plus four") == [("num", 300.0), ("+", None), ("num", 4.0)]


def test_tokenise_empty_string_is_empty_list():
    assert calc._tokenise("") == []


def test_written_times_x_and_percent():
    assert calc._written_times("7x8 and 5x 3 and 50% of 20") == "7 times 8 and 5 times 3 and 50 percent of 20"


def test_written_times_multiplication_sign():
    # the multiplication sign U+00D7 is read the same way as x
    assert calc._written_times("7\u00d78") == "7 times 8"


# --- unit table trio ------------------------------------------------------------------


def test_unit_kind_table():
    assert calc._unit_kind("km") == "length"
    assert calc._unit_kind("kg") == "mass"
    assert calc._unit_kind("l") == "volume"
    assert calc._unit_kind("mph") == "speed"
    assert calc._unit_kind("c") == "temp"


def test_unit_kind_unknown_word_is_none():
    assert calc._unit_kind("foo") is None


def test_unit_name_renames_and_passes_through():
    assert calc._unit_name("km") == "kilometers"
    assert calc._unit_name("miles") == "miles"
    # unknown words pass through
    assert calc._unit_name("foo") == "foo"


def test_unit_key_canonicalises():
    assert calc._unit_key("kilometers") == "km"
    assert calc._unit_key("cups") == "cup"


def test_unit_key_no_british_spelling():
    # no British spelling in the table
    assert calc._unit_key("kilometre") is None


def test_unit_key_unknown_is_none():
    assert calc._unit_key("zz") is None


# --- value conversion -----------------------------------------------------------------


def test_convert_value_miles_to_km():
    assert calc._convert_value(1.0, "mi", "km") == pytest.approx(1.609344)


def test_convert_value_celsius_to_fahrenheit():
    assert calc._convert_value(100.0, "c", "f") == pytest.approx(212.0)


def test_convert_value_fahrenheit_to_celsius():
    assert calc._convert_value(32.0, "f", "c") == pytest.approx(0.0)


def test_convert_value_same_unit_is_identity():
    assert calc._convert_value(7.0, "km", "km") == 7.0


def test_convert_value_different_kinds_is_none():
    assert calc._convert_value(1.0, "mi", "kg") is None


def test_convert_value_unmapped_pair_is_none():
    # same kind, but no pair in the table
    assert calc._convert_value(1.0, "km", "cm") is None


# --- word stripping -------------------------------------------------------------------


def test_strip_words_removes_with_word_boundaries():
    assert calc._strip_words("two miles to km in", ("to", "in")) == "two miles km"
