"""Never-tested monthly/ordinal date helpers in voxa/agent/dates.py.

These calendar helpers back recurring "every Nth day of the month" reminders
(voxa#55). They are not a hearing module, so this is a plain offline guard of
what the code measures at this tip: the six private helpers _valid, _clamped,
_ordinal, _next_day_of_month, _monthly_occurrence and _spoken_date_short.
stdlib datetime only, no GTK, no network.
"""

from __future__ import annotations

from datetime import date

from voxa.agent.dates import (
    _clamped,
    _monthly_occurrence,
    _next_day_of_month,
    _ordinal,
    _spoken_date_short,
    _valid,
)


def test_valid_leap_and_out_of_range() -> None:
    assert _valid(2024, 2, 29)  # leap Feb 29
    assert not _valid(2023, 2, 29)  # no Feb 29 in a non-leap year
    assert not _valid(2024, 4, 31)  # April has 30 days
    assert _valid(2024, 1, 1)  # ordinary day
    assert not _valid(2024, 13, 1)  # month 13
    assert not _valid(2024, 0, 1)  # month 0


def test_clamped_day_past_month_length() -> None:
    assert _clamped(2024, 2, 31) == date(2024, 2, 29)  # Feb leap clamps to 29
    assert _clamped(2024, 4, 31) == date(2024, 4, 30)  # April clamps to 30
    assert _clamped(2024, 2, 29) == date(2024, 2, 29)  # real leap day stays
    assert _clamped(2023, 2, 28) == date(2023, 2, 28)  # real non-leap day stays


def test_ordinal_suffixes() -> None:
    assert _ordinal(1) == "1st"
    assert _ordinal(2) == "2nd"
    assert _ordinal(3) == "3rd"
    assert _ordinal(4) == "4th"
    assert _ordinal(11) == "11th"  # teens trap: "th", not "st/nd/rd"
    assert _ordinal(12) == "12th"
    assert _ordinal(13) == "13th"
    assert _ordinal(21) == "21st"
    assert _ordinal(22) == "22nd"
    assert _ordinal(31) == "31st"


def test_next_day_of_month_on_or_after_today() -> None:
    assert _next_day_of_month(15, date(2024, 3, 10)) == (2024, 3, 15)
    assert _next_day_of_month(15, date(2024, 3, 15)) == (2024, 3, 15)  # today counts
    assert _next_day_of_month(31, date(2024, 1, 31)) == (2024, 1, 31)  # day 31 stays
    assert _next_day_of_month(99, date(2024, 1, 10)) is None  # no such day ever


def test_monthly_occurrence_clamps_to_month_length() -> None:
    assert _monthly_occurrence(31, date(2024, 1, 10)) == date(2024, 1, 31)
    assert _monthly_occurrence(31, date(2024, 2, 10)) == date(2024, 2, 29)  # Feb clamps
    assert _monthly_occurrence(31, date(2024, 1, 31)) == date(2024, 1, 31)  # today edge


def test_spoken_date_short_never_mentions_year() -> None:
    assert _spoken_date_short(date(2024, 3, 10), date(2024, 3, 10)) == "today"
    assert _spoken_date_short(date(2024, 3, 10), date(2024, 3, 9)) == "tomorrow"
    assert _spoken_date_short(date(2024, 3, 11), date(2024, 3, 10)) == "tomorrow"
    assert _spoken_date_short(date(2024, 3, 10), date(2024, 3, 12)) == "on March 10th"
