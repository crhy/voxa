"""Never-tested time/unit/join helpers in voxa/agent/sysinfo.py.

The public entry points (spoken_time, spoken_date, human_size, spoken_disk,
spoken_memory, spoken_top_cpu) are already guarded by tests/test_system_info.py,
but the three private helpers they reach - _part_of_day, _unit and _and_join -
had ZERO word-boundary references in tests/ at this tip. This guards what those
helpers themselves return at their boundaries: the eight hour bands and the
ignored minute argument, banker's rounding, the singular-"1" rule for both
decimals modes, the ".0"-strip that makes 1.04 singular while 0.05 stays plural,
the one/two/three-item joins, and the IndexError on the empty list.

Measured at the tip (re-confirmed in the task): hour 0 and 11 -> "in the
morning"; 12 and 17 -> "in the afternoon"; 18 and 21 -> "in the evening"; 22 and
23 -> "at night"; the minute argument is never read. _unit(2.7, gb, 0) ->
"3 gigabytes" but _unit(2.5, gb, 0) -> "2 gigabytes" (round() is banker's
rounding); the singular form fires only when the printed number is exactly "1"
for both decimals modes, and _unit(1.04, tb, 1) -> "1 terabyte" because the
".0" of "1.0" is stripped before the singular check while _unit(0.05, gb, 1) ->
"0.1 gigabytes" stays plural. _and_join([]) raises IndexError. stdlib only
(sysinfo imports only re), no GTK, no network, no filesystem.
"""

from __future__ import annotations

import pytest

from voxa.agent.sysinfo import _and_join, _part_of_day, _unit


def test_part_of_day_morning_band():
    assert _part_of_day(0, 0) == "in the morning"
    assert _part_of_day(11, 0) == "in the morning"


def test_part_of_day_afternoon_band():
    assert _part_of_day(12, 0) == "in the afternoon"
    assert _part_of_day(17, 0) == "in the afternoon"


def test_part_of_day_evening_band():
    assert _part_of_day(18, 0) == "in the evening"
    assert _part_of_day(21, 0) == "in the evening"


def test_part_of_day_night_band():
    assert _part_of_day(22, 0) == "at night"
    assert _part_of_day(23, 0) == "at night"


def test_part_of_day_ignores_minute():
    # The minute argument is never read: same hour yields same band regardless.
    assert _part_of_day(11, 59) == "in the morning"
    assert _part_of_day(23, 59) == "at night"


def test_unit_int_mode_rounds_half_down_banker():
    assert _unit(2.7, "gigabytes", 0) == "3 gigabytes"
    # round() is banker's rounding, so 2.5 rounds to the even 2, not up to 3.
    assert _unit(2.5, "gigabytes", 0) == "2 gigabytes"


def test_unit_int_mode_singular_only_for_exactly_one():
    assert _unit(1.0, "gigabytes", 0) == "1 gigabyte"
    assert _unit(10.0, "gigabytes", 0) == "10 gigabytes"


def test_unit_decimal_mode_strips_dot_zero_before_singular_check():
    # "1.04" -> "1.0" -> ".0" stripped to "1" -> singular.
    assert _unit(1.04, "terabytes", 1) == "1 terabyte"
    assert _unit(1.0, "gigabytes", 1) == "1 gigabyte"


def test_unit_decimal_mode_rounds_and_keeps_plural():
    assert _unit(9.56, "terabytes", 1) == "9.6 terabytes"
    # 0.05 -> "0.1": printed number is not "1", so the name stays plural.
    assert _unit(0.05, "gigabytes", 1) == "0.1 gigabytes"


def test_and_join_single_item():
    assert _and_join(["a"]) == "a"


def test_and_join_two_items():
    assert _and_join(["a", "b"]) == "a and b"


def test_and_join_three_items():
    assert _and_join(["a", "b", "c"]) == "a, b and c"


def test_and_join_empty_list_raises_index_error():
    with pytest.raises(IndexError):
        _and_join([])
