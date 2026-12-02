"""Never-tested pure itinerary parsers in voxa/agent/tools/trips.py.

The trip-document tool HANDLERS are already driven by
tests/test_trips_tools.py, but the five helpers they reach - _day_count,
_place_title, _section_header, _parse_day_lines and _find_section - had ZERO
word-boundary references in tests/ at this tip. This guards what those helpers
themselves measure at their boundaries: the full spoken day-word table with
the 3-day fallback for anything else (including None and the empty string),
the capitalise-and-collapse place title with its empty/None cases, the exact
"## place (N days)" header, the section index triples of _find_section
(header-with-no-body (0, 1), missing header (-1, -1)), and every marker shape,
drop branch and measured quirk of _parse_day_lines - the digit-strip that
leaves "00 am tea house" from "10.00 am tea house", the case-insensitive
duplicate drop, the days cut checked after appending, and the days=0 -> one
line quirk. These are not new expectations. stdlib only (one re), no GTK, no
audio, no network, no model.
"""

from __future__ import annotations

from voxa.agent.tools.trips import (
    _DAY_WORDS,
    _day_count,
    _find_section,
    _parse_day_lines,
    _place_title,
    _section_header,
)


# --- _day_count ----------------------------------------------------------------


def test_day_count_walks_the_whole_spoken_table():
    assert _DAY_WORDS == {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "weekend": 2,
    }
    for word, days in _DAY_WORDS.items():
        assert _day_count(word) == days


def test_day_count_weekend_is_two_days():
    assert _day_count("weekend") == 2


def test_day_count_is_case_insensitive_and_trims():
    assert _day_count("SEVEN") == 7
    assert _day_count("  weekend ") == 2


def test_day_count_falls_back_to_three_for_anything_else():
    assert _day_count("") == 3
    assert _day_count(None) == 3
    assert _day_count("a week") == 3
    assert _day_count("fortnight") == 3
    assert _day_count("ten") == 3


# --- _place_title ----------------------------------------------------------------


def test_place_title_empty_and_none_are_empty():
    assert _place_title("") == ""
    assert _place_title(None) == ""


def test_place_title_capitalizes_and_collapses_words():
    assert _place_title("  kyoto  japan ") == "Kyoto Japan"
    assert _place_title("mt  FUJI stopover") == "Mt Fuji Stopover"


# --- _section_header -------------------------------------------------------------


def test_section_header_is_the_exact_markdown_line():
    assert _section_header("Kyoto", 3) == "## Kyoto (3 days)"


# --- _find_section ---------------------------------------------------------------

CONTENT = "intro\n## Kyoto (3 days)\nline\nmore\n## Osaka (2 days)\nlast\n"


def test_find_section_spans_to_the_next_header():
    assert _find_section(CONTENT, "Kyoto") == (1, 4)
    assert _find_section(CONTENT, "Osaka") == (4, 6)


def test_find_section_missing_header_is_minus_one_pair():
    assert _find_section(CONTENT, "Nara") == (-1, -1)


def test_find_section_header_with_no_body():
    assert _find_section("## A (2 days)\n", "A") == (0, 1)


# --- _parse_day_lines -------------------------------------------------------------


def test_parse_day_lines_day_marker_keeps_text_after_the_match():
    assert _parse_day_lines("Day 1 - Arrival\nDay 2) Arashiyama\nday 1: a\n", 9) == [
        "Arrival",
        "Arashiyama",
        "a",
    ]


def test_parse_day_lines_drops_lines_without_a_marker():
    assert _parse_day_lines("no marker line\nwalk\n", 9) == []


def test_parse_day_lines_digit_marker_drops_leading_digits_and_punctuation():
    assert _parse_day_lines("1. arrival\n03. museums\n", 9) == ["arrival", "museums"]


def test_parse_day_lines_digit_strip_measured_quirk_leaves_minutes_alone():
    # "10.00 am tea house" -> the digit strip eats "10", the punctuation strip
    # eats ".", and the second digit run survives: "00 am tea house".
    assert _parse_day_lines("10.00 am tea house\n", 9) == ["00 am tea house"]


def test_parse_day_lines_bullet_marker_drops_bullets_and_spaces():
    assert _parse_day_lines("- Morning: tea\n* Evening: onsen\n", 9) == [
        "Morning: tea",
        "Evening: onsen",
    ]


def test_parse_day_lines_skips_blank_lines():
    assert _parse_day_lines("Day 1: a\n\nDay 2: b\n", 9) == ["a", "b"]


def test_parse_day_lines_drops_lines_that_become_empty():
    assert _parse_day_lines("Day 1:\n1.\n", 9) == []


def test_parse_day_lines_drops_duplicates_case_insensitively():
    assert _parse_day_lines("Day 1: A\nday 1: a\n", 9) == ["A"]


def test_parse_day_lines_cuts_at_days():
    assert _parse_day_lines("Day 1: Fushimi\nDay 2: Arishiyama\nDay 3: Nara\n", 2) == [
        "Fushimi",
        "Arishiyama",
    ]


def test_parse_day_lines_days_zero_still_yields_one_line():
    # the count is checked AFTER appending, so days=0 still yields one line
    assert _parse_day_lines("Day 1: only\n", 0) == ["only"]
