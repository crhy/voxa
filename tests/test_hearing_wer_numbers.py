"""Number normalisation in the hearing benchmark never crashes on stray dots.

The gate crashed on mic A (v18, 2026-11-30): the base model heard "ten fifteen
a.m." as "10.2.0.", and _words() turned the "." inside the fraction into
int("."): ValueError: invalid literal for int() with base 10: '.'.
"""

from tools.hearing_wer import _words, normalise, wer


def test_plain_decimal_still_becomes_point_words():
    assert _words("4.2") == ["four", "point", "two"]
    assert _words("0.07") == ["zero", "point", "zero", "seven"]


def test_decimal_with_two_dots_does_not_crash():
    assert _words("10.2.0") == ["ten", "point", "two", "point", "zero"]
    assert _words("1.250.000") == ["one", "point", "two", "five", "zero",
                                   "point", "zero", "zero", "zero"]


def test_normalise_survives_the_misheard_timestamp_from_the_gate():
    heard = "The menu moved to Friday the 12th at 10.2.0. And, we launched the grow."
    words = normalise(heard)
    assert "point" in words
    expected = ("The meeting moved to Friday the twelfth at ten fifteen a.m., "
                "and afterwards we lunch at the Globe.")
    assert normalise(expected).count("point") == 0
    assert "ten" in words and "twelfth" in words


def test_written_currency_reads_backwards_like_speech():
    # "$1,250" stands for "one thousand two hundred and fifty dollars".
    assert wer([("the price was one thousand two hundred and fifty dollars",
                 "the price was $1,250")]) == 0.0


def test_long_bare_digit_run_is_spoken_digit_by_digit():
    # A phone number heard as "190,843" must not be read as one big number.
    spoken = "zero seven seven six two one nine zero eight four three"
    heard = "zero seven seven six two, 190843"
    assert wer([(spoken, heard)]) == 0.0


def test_british_and_in_numbers_is_dropped_on_both_sides():
    assert wer([("two hundred seventy thousand", "two hundred and seventy thousand")]) == 0.0
    assert wer([("two hundred and fifty", "two hundred fifty")]) == 0.0


def test_percent_spelled_one_way_matches_the_other():
    assert normalise("up four point two per cent") == normalise("up four point two percent")
    assert normalise("up 4.2%") == normalise("up four point two percent")
