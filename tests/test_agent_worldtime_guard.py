"""Guard the never-tested helpers of voxa/agent/worldtime.py (f539).

These pin what the code measures today for _title_case/difference_hours/
_spoken_hours; they are not new expectations. zone_for/time_in/
spoken_time_in/spoken_difference already carry test refs in
tests/test_worldtime*.py and are not re-guarded here. The probe timestamp
is now_utc = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc) as measured.
"""

from __future__ import annotations

from datetime import datetime, timezone

from voxa.agent import worldtime as w

NOW_UTC = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


# --- _title_case --------------------------------------------------------------


def test_title_case_titlecases_words():
    assert w._title_case("new york") == "New York"


def test_title_case_strips_surrounding_whitespace():
    assert w._title_case("  San Francisco ") == "San Francisco"


# --- difference_hours ---------------------------------------------------------


def test_difference_hours_new_york_edt_minus_four():
    assert w.difference_hours("new york", NOW_UTC, -5.0) == 1.0


def test_difference_hours_tokyo_plus_nine():
    assert w.difference_hours("tokyo", NOW_UTC, -5.0) == 14.0


def test_difference_hours_london_bst_plus_one():
    assert w.difference_hours("london", NOW_UTC, -5.0) == 6.0


def test_difference_hours_utc_zero():
    assert w.difference_hours("utc", NOW_UTC, -5.0) == 5.0


def test_difference_hours_unknown_place_is_none():
    assert w.difference_hours("atlantis", NOW_UTC, -5.0) is None


# --- _spoken_hours ------------------------------------------------------------


def test_spoken_hours_zero_whole_half_is_half_an_hour():
    assert w._spoken_hours(0.5) == "half an hour"


def test_spoken_hours_one_and_half():
    assert w._spoken_hours(1.5) == "1 and a half hours"


def test_spoken_hours_two_and_half():
    assert w._spoken_hours(2.5) == "2 and a half hours"


def test_spoken_hours_whole_one_is_one_hour():
    assert w._spoken_hours(1.0) == "1 hour"


def test_spoken_hours_whole_three_is_three_hours():
    assert w._spoken_hours(3.0) == "3 hours"


def test_spoken_hours_whole_zero_is_zero_hours():
    assert w._spoken_hours(0.0) == "0 hours"


def test_spoken_hours_lower_half_boundary_is_half_an_hour():
    assert w._spoken_hours(0.25) == "half an hour"


def test_spoken_hours_upper_half_boundary_is_half_an_hour():
    assert w._spoken_hours(0.75) == "half an hour"


def test_spoken_hours_round_down_at_zero_point_nine():
    assert w._spoken_hours(0.9) == "0 hours"


def test_spoken_hours_one_point_seven_five_is_one_and_a_half():
    assert w._spoken_hours(1.75) == "1 and a half hours"
