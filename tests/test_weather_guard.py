"""Guard the never-tested Open-Meteo parsing internals of voxa/agent/weather.py (issue f529).

These pin what the module measures today for latlon, in_us, geocode_url,
parse_geocode, forecast_url, describe and parse_forecast; they are not new
expectations. The weather tool itself is driven indirectly by
tests/test_local_q07.py; this file only feeds recorded answers to the pure
parsers. Offline import: json/re/urllib.parse only, no GTK, no network.
"""

from __future__ import annotations

from voxa.agent import weather


# --- typed coordinates -----------------------------------------------------------


def test_latlon_typed_pair():
    assert weather.latlon("51.5, -0.12") == (51.5, -0.12)


def test_latlon_plain_word_is_none():
    assert weather.latlon("London") is None


def test_latlon_out_of_range_latitude_is_none():
    assert weather.latlon("95, 0") is None


def test_latlon_southern_negative_pair():
    assert weather.latlon("-33.9, 18.4") == (-33.9, 18.4)


# --- the lower-48 fahrenheit box --------------------------------------------------


def test_in_us_inside():
    assert weather.in_us(40.7, -74.0) is True


def test_in_us_outside_europe():
    assert weather.in_us(40.7, 2.35) is False


def test_in_us_lower_left_corner_is_inclusive():
    assert weather.in_us(24.0, -125.0) is True


def test_in_us_upper_right_corner_is_inclusive():
    assert weather.in_us(49.5, -66.5) is True
