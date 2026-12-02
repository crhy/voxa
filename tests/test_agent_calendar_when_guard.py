"""Guard the never-tested time/day helpers of voxa/agent/calendar_local.py (f536).

These pin what the code measures today for _hour_value/_fix/parse_time/
split_when/_entry_key/on_day/_day_word/spoken_day; they are not new
expectations. add/add_weekly/entries/entries_on/remove/conflicts/spoken_time/
weekly_entries/person_of/week/spoken_week/spoken_count/spoken_next are
covered in test_calendar_local.py, test_calendar_plus.py and
test_calendar_week.py. today = date(2026, 11, 29) as measured.
"""

from __future__ import annotations

from datetime import date

from voxa.agent import calendar_local

TODAY = date(2026, 11, 29)


# --- _hour_value -----------------------------------------------------------


def test_hour_value_digits_and_word_hours():
    assert calendar_local._hour_value("3") == 3
    assert calendar_local._hour_value("three") == 3
    assert calendar_local._hour_value("twelve") == 12


# --- _fix ------------------------------------------------------------------


def test_fix_pm_bumps_morning_hours():
    assert calendar_local._fix(3, 0, "pm", None) == (15, 0)


def test_fix_am_midnight_is_zero():
    assert calendar_local._fix(12, 0, "am", None) == (0, 0)


def test_fix_morning_twelve_is_zero():
    assert calendar_local._fix(12, 30, None, "morning") == (0, 30)


def test_fix_afternoon_and_evening_bump():
    assert calendar_local._fix(3, 0, None, "afternoon") == (15, 0)
    assert calendar_local._fix(3, 0, None, "evening") == (15, 0)


def test_fix_out_of_range_hour_is_none():
    assert calendar_local._fix(24, 0, None, None) is None


# --- parse_time -------------------------------------------------------------


def test_parse_time_noon_words():
    assert calendar_local.parse_time("noon") == (12, 0)
    assert calendar_local.parse_time("midday") == (12, 0)
    assert calendar_local.parse_time("twelve noon") == (12, 0)


def test_parse_time_midnight_words():
    assert calendar_local.parse_time("midnight") == (0, 0)
    assert calendar_local.parse_time("twelve midnight") == (0, 0)


def test_parse_time_numeric_branches():
    assert calendar_local.parse_time("3") == (3, 0)
    assert calendar_local.parse_time("3:30") == (3, 30)
    assert calendar_local.parse_time("3 30 pm") == (15, 30)


def test_parse_time_half_past_branch():
    assert calendar_local.parse_time("half past nine am") == (9, 30)


def test_parse_time_in_the_part_branch():
    assert calendar_local.parse_time("8 in the morning") == (8, 0)


def test_parse_time_tonight_acts_like_evening():
    assert calendar_local.parse_time("9 tonight") == (21, 0)


def test_parse_time_word_hour_alone():
    assert calendar_local.parse_time("eleven") == (11, 0)


def test_parse_time_word_hour_with_spoken_minute_is_none():
    assert calendar_local.parse_time("three thirty") is None


def test_parse_time_unparsable_and_blank_are_none():
    assert calendar_local.parse_time("blue") is None
    assert calendar_local.parse_time(" ") is None


# --- split_when --------------------------------------------------------------


def test_split_when_tomorrow_at_time():
    assert calendar_local.split_when("tomorrow at 3", TODAY) == (date(2026, 11, 30), (3, 0))


def test_split_when_year_missing_still_ahead_this_year():
    assert calendar_local.split_when("december 15", TODAY) == (date(2026, 12, 15), None)


def test_split_when_year_missing_and_past_rolls_to_next_year():
    assert calendar_local.split_when("january 5 at 9", TODAY) == (date(2027, 1, 5), (9, 0))


def test_split_when_today_at_noon():
    assert calendar_local.split_when("today at noon", TODAY) == (date(2026, 11, 29), (12, 0))


def test_split_when_not_a_date_and_blank_are_none():
    assert calendar_local.split_when("blursday", TODAY) is None
    assert calendar_local.split_when("", TODAY) is None


# --- _entry_key ---------------------------------------------------------------


def test_entry_key_real_time_line():
    m = calendar_local._LINE.fullmatch("- 2026-12-01 09:30 | Dentist")
    assert calendar_local._entry_key(m) == (date(2026, 12, 1), (9, 30))


def test_entry_key_all_day_marker_sorts_last():
    m = calendar_local._LINE.fullmatch("- 2026-12-01 --:-- | Ski")
    assert calendar_local._entry_key(m) == (date(2026, 12, 1), (99, 99))


# --- on_day -------------------------------------------------------------------


def test_on_day_keeps_only_matching_day_including_untimed():
    items = [
        (TODAY, (9, 0), "Dentist"),
        (date(2026, 11, 30), None, "Ski"),
        (TODAY, None, "Gala"),
    ]
    assert calendar_local.on_day(items, TODAY) == [
        (TODAY, (9, 0), "Dentist"),
        (TODAY, None, "Gala"),
    ]


# --- _day_word ---------------------------------------------------------------


def test_day_word_today_and_tomorrow():
    assert calendar_local._day_word(TODAY, TODAY) == "Today"
    assert calendar_local._day_word(date(2026, 11, 30), TODAY) == "Tomorrow"


def test_day_word_within_six_days_uses_weekday_name():
    assert calendar_local._day_word(date(2026, 12, 4), TODAY) == "On Friday"


def test_day_word_far_date_uses_month_and_ordinal():
    assert calendar_local._day_word(date(2026, 12, 16), TODAY) == "On December 16th"


# --- spoken_day ---------------------------------------------------------------


def test_spoken_day_one_hit_uses_one_thing():
    assert calendar_local.spoken_day([(TODAY, (9, 0), "Dentist")], TODAY, TODAY) == (
        "Today you have 1 thing: Dentist at 9 AM."
    )


def test_spoken_day_two_hits_join_with_and_untimed_shows_bare_title():
    tomorrow = date(2026, 11, 30)
    items = [(tomorrow, None, "Ski"), (tomorrow, (15, 30), "Car wash")]
    assert calendar_local.spoken_day(items, tomorrow, TODAY) == (
        "Tomorrow you have 2 things: Ski, and Car wash at 3:30 PM."
    )


def test_spoken_day_no_hits_announces_nothing_on_the_day():
    assert calendar_local.spoken_day([], date(2026, 12, 3), TODAY) == (
        "You have nothing on your calendar on thursday."
    )
