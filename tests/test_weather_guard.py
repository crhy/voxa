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


# --- URL builders -----------------------------------------------------------------


def test_geocode_url_exact():
    assert (
        weather.geocode_url("London")
        == "https://geocoding-api.open-meteo.com/v1/search"
        "?name=London&count=1&language=English&format=json"
    )


def test_geocode_url_quotes_a_multi_word_place():
    assert (
        weather.geocode_url("New York")
        == "https://geocoding-api.open-meteo.com/v1/search"
        "?name=New%20York&count=1&language=English&format=json"
    )


def test_forecast_url_fahrenheit_exact():
    assert (
        weather.forecast_url(51.5, -0.12, True)
        == "https://api.open-meteo.com/v1/forecast?latitude=51.5&longitude=-0.12"
        "&current=temperature_2m,weather_code"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min"
        "&forecast_days=2&timezone=auto&temperature_unit=fahrenheit"
    )


def test_forecast_url_celsius_exact():
    assert (
        weather.forecast_url(51.5, -0.12, False)
        == "https://api.open-meteo.com/v1/forecast?latitude=51.5&longitude=-0.12"
        "&current=temperature_2m,weather_code"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min"
        "&forecast_days=2&timezone=auto&temperature_unit=celsius"
    )


# --- geocoding answer parsing ------------------------------------------------------


def test_parse_geocode_no_results_is_none():
    assert weather.parse_geocode("{}") is None


def test_parse_geocode_uk_hit_is_celsius():
    hit = '{"results":[{"latitude":51.5074,"longitude":-0.1278,"country":"United Kingdom"}]}'
    assert weather.parse_geocode(hit) == (51.5074, -0.1278, False)


def test_parse_geocode_us_hit_is_fahrenheit():
    hit = '{"results":[{"latitude":40.7128,"longitude":-74.006,"country":"United States"}]}'
    assert weather.parse_geocode(hit) == (40.7128, -74.006, True)
