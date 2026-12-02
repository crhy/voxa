"""Never-tested pure travel-document helpers in voxa/agent/traveldocs.py.

The public entry points (parse, render, add, when, forget, spoken_when,
spoken_list) are already guarded by tests/test_traveldocs_tools.py, but the
five helpers they reach - _clean_name, parse_expiry, _join, _soon and
spoken_saved - had ZERO word-boundary references in tests/ at this tip. This
guards what those helpers themselves measure at their boundaries: the
whitespace collapse with only the first character capitalized, the ISO path
(plain dates, leap days, month 13) against the parse_day path ("tomorrow"
resolves to the day after today, an incomplete "jan 5" is not a full date),
the one/two/three-item joins and the IndexError on the empty list, the 183-day
"soon" window (inclusive) and its negative side, and the exact soon / not-soon
sentences of spoken_saved with its lowercased name.

Measured at the tip (re-probed in the task) with today = date(2026, 11, 30):
_clean_name("  john paul  ") -> "John paul" and _clean_name("the   passport")
-> "The passport"; parse_expiry("2027-02-29") -> None but "2028-02-29" ->
date(2028, 2, 29) and "2026-13-01" -> None (the regex matches, the date()
raises ValueError); parse_expiry("tomorrow") -> date(2026, 12, 1); _soon
bounds date(2027, 6, 1) (delta 183) in and date(2027, 6, 2) (184) out;
spoken_saved lowercases the name and appends the renew reminder only inside
the window. stdlib only (re, datetime, voxa.agent.dates), no GTK, no audio,
no network, no display.
"""

from __future__ import annotations

from datetime import date

import pytest

from voxa.agent.traveldocs import (
    _clean_name,
    _join,
    _soon,
    parse_expiry,
    spoken_saved,
)

TODAY = date(2026, 11, 30)


def test_clean_name_trims_and_collapses_whitespace():
    assert _clean_name("  john paul  ") == "John paul"


def test_clean_name_capitalizes_only_the_first_character():
    assert _clean_name("the   passport") == "The passport"


def test_clean_name_empty_input():
    assert _clean_name("") == ""


def test_parse_expiry_iso_valid_date():
    assert parse_expiry("2028-06-05", TODAY) == date(2028, 6, 5)


def test_parse_expiry_iso_leap_day_in_leap_year_is_valid():
    assert parse_expiry("2028-02-29", TODAY) == date(2028, 2, 29)


def test_parse_expiry_iso_leap_day_in_non_leap_year_is_none():
    # Day 29 in a non-leap year never falls back: no clamping to Feb 28.
    assert parse_expiry("2027-02-29", TODAY) is None


def test_parse_expiry_iso_month_13_is_none():
    # The \d{2} regex matches "13", then date() raises ValueError.
    assert parse_expiry("2026-13-01", TODAY) is None


def test_parse_expiry_tomorrow_resolves_against_today():
    assert parse_expiry("tomorrow", TODAY) == date(2026, 12, 1)


def test_parse_expiry_incomplete_month_and_day_is_none():
    assert parse_expiry("jan 5", TODAY) is None


def test_parse_expiry_unparseable_text_is_none():
    assert parse_expiry("banana", TODAY) is None


def test_parse_expiry_blank_is_none():
    assert parse_expiry("   ", TODAY) is None


def test_join_single_item():
    assert _join(["a"]) == "a"


def test_join_two_items():
    assert _join(["a", "b"]) == "a and b"


def test_join_three_items():
    assert _join(["a", "b", "c"]) == "a, b and c"


def test_join_empty_list_raises_index_error():
    with pytest.raises(IndexError):
        _join([])


def test_soon_day_after_today_is_soon():
    assert _soon(date(2026, 12, 1), TODAY) is True


def test_soon_upper_edge_183_days_is_soon():
    assert (date(2027, 6, 1) - TODAY).days == 183
    assert _soon(date(2027, 6, 1), TODAY) is True


def test_soon_just_past_the_183_day_window_is_not_soon():
    assert (date(2027, 6, 2) - TODAY).days == 184
    assert _soon(date(2027, 6, 2), TODAY) is False


def test_soon_one_year_out_is_soon():
    assert _soon(date(2027, 5, 31), TODAY) is True


def test_soon_yesterday_is_not_soon():
    assert _soon(date(2026, 11, 29), TODAY) is False


def test_spoken_saved_inside_window_adds_renew_reminder():
    assert spoken_saved("passport", "2026-12-15", TODAY) == (
        "I noted that your passport expires on December 15th. "
        "That's soon, so renew it in time."
    )


def test_spoken_saved_outside_window_has_no_reminder():
    assert spoken_saved("Passport", "2027-12-15", TODAY) == (
        "I noted that your passport expires on December 15th 2027."
    )


def test_spoken_saved_reuses_clean_name():
    # "  passport " -> _clean_name -> "Passport" -> lowered in speech:
    # the same sentence as the trimmed, already-lowered name.
    assert spoken_saved("  passport ", "2026-12-15", TODAY) == (
        "I noted that your passport expires on December 15th. "
        "That's soon, so renew it in time."
    )
