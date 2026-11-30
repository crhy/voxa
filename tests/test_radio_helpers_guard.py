"""Never-tested radio helpers in voxa/agent/radio.py: Station, clean_request, parse_soma, squash.

The existing radio tests (test_radio.py, test_radio_more_stations.py, test_radio_picker.py,
test_radio_popup.py) exercise the find/catalogue/pick/numbered/chosen path end to end, but the
four helpers below had ZERO word-boundary references in tests/ at this tip (measured:
`git grep -cw <name> -- tests` returned nothing for each of Station, clean_request, parse_soma
and squash). The other radio helpers (norm, catalogue, find, is_station, spoken_list, describe,
numbered, chosen, pick) stay as they are - existing tests cover them - so this file guards only
the four names above.

This guards what those helpers measure at their boundaries. Station is a frozen, slotted
dataclass whose fields store name/genre/description/stream unchanged and whose listeners
defaults to 0. clean_request strips a leading article ("the"/"some"/"a"/"my"), a trailing
radio/station/channel/fm (with an optional "internet" and the "radio station" pair), and any
remaining leading "some"/"the", so a spoken request reduces to the bare name. squash is norm()
with every space removed and a trailing radio/station/somafm/soma dropped. parse_soma reads
SomaFM's channel list: it sorts stations by listeners descending, caps the result at `top`,
rewrites a pipe-separated genre to spaces, defaults listeners to 0 and description to "",
builds the exact ice1.somafm.com mp3 stream URL from the id, and returns [] for any unexpected
input (invalid JSON, non-list channels, a channel missing the required title or id).

Measured at the tip (re-probed in the task): Station("a","g","d","s").listeners == 0;
clean_request("some ska radio") -> "ska", clean_request("the groove salad station") ->
"groove salad", clean_request("the bossa beyond radio") -> "bossa beyond", clean_request("the some x")
-> "x", clean_request("channel FM") -> "channel", and "a radio station"/"my internet radio"/
"some radio station" -> ""; squash(" Groove Salad radio ") -> "groovesalad",
squash("Bob Ska Radio") -> "bobska", squash("Cowpoke Station") -> "cowpoke", squash("SomaFM radio")
-> "somafm", squash("HPR2") -> "hpr2"; parse_soma over channels B/A/C with listeners "3"/4/missing
returns A (4), B (3), C (0) with B's genre "a|b" -> "a b", empty descriptions, streams
https://ice1.somafm.com/<id>-128-mp3, top=2 -> A,B, and invalid JSON / non-list channels / missing
title or id -> []. Pure in-memory, no filesystem, no network, no GTK, no audio, no display.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from voxa.agent import radio


# --- Station ----------------------------------------------------------------


def test_station_stores_fields_and_defaults_listeners_to_zero():
    station = radio.Station("a", "g", "d", "s")
    assert station.name == "a"
    assert station.genre == "g"
    assert station.description == "d"
    assert station.stream == "s"
    assert station.listeners == 0


def test_station_is_frozen():
    station = radio.Station("a", "g", "d", "s")
    with pytest.raises(dataclasses.FrozenInstanceError):
        station.name = "changed"


# --- clean_request ----------------------------------------------------------


def test_clean_request_reduces_spoken_request_to_bare_name():
    assert radio.clean_request("some ska radio") == "ska"
    assert radio.clean_request("the groove salad station") == "groove salad"
    assert radio.clean_request("the bossa beyond radio") == "bossa beyond"


def test_clean_request_drops_leading_article_and_trailing_terms():
    assert radio.clean_request("the some x") == "x"
    assert radio.clean_request("channel FM") == "channel"


def test_clean_request_bare_request_words_are_empty():
    assert radio.clean_request("a radio station") == ""
    assert radio.clean_request("my internet radio") == ""
    assert radio.clean_request("some radio station") == ""


# --- squash -----------------------------------------------------------------


def test_squash_removes_spaces_and_drops_trailing_words():
    assert radio.squash(" Groove Salad radio ") == "groovesalad"
    assert radio.squash("Bob Ska Radio") == "bobska"
    assert radio.squash("Cowpoke Station") == "cowpoke"
    assert radio.squash("SomaFM radio") == "somafm"
    assert radio.squash("HPR2") == "hpr2"


# --- parse_soma -------------------------------------------------------------

_CHANNELS = json.dumps(
    {
        "channels": [
            {"id": "B", "title": "Bee", "genre": "a|b", "listeners": "3"},
            {"id": "A", "title": "Ay", "genre": "c", "listeners": 4},
            {"id": "C", "title": "Cee", "genre": "d"},
        ]
    }
)


def test_parse_soma_sorts_by_listeners_descending():
    stations = radio.parse_soma(_CHANNELS)
    assert [s.name for s in stations] == ["Ay", "Bee", "Cee"]
    assert [s.listeners for s in stations] == [4, 3, 0]


def test_parse_soma_rewrites_pipe_genre_to_space():
    by_name = {s.name: s for s in radio.parse_soma(_CHANNELS)}
    assert by_name["Bee"].genre == "a b"


def test_parse_soma_defaults_missing_description_and_listener_fields():
    by_name = {s.name: s for s in radio.parse_soma(_CHANNELS)}
    assert by_name["Cee"].listeners == 0
    for station in by_name.values():
        assert station.description == ""


def test_parse_soma_builds_exact_stream_url_from_id():
    by_name = {s.name: s for s in radio.parse_soma(_CHANNELS)}
    assert by_name["Ay"].stream == "https://ice1.somafm.com/A-128-mp3"
    assert by_name["Bee"].stream == "https://ice1.somafm.com/B-128-mp3"
    assert by_name["Cee"].stream == "https://ice1.somafm.com/C-128-mp3"


def test_parse_soma_top_limits_result():
    assert [s.name for s in radio.parse_soma(_CHANNELS, top=2)] == ["Ay", "Bee"]


def test_parse_soma_returns_empty_for_bad_inputs():
    assert radio.parse_soma("not json") == []
    assert radio.parse_soma(json.dumps({"channels": {"x": 1}})) == []
    assert radio.parse_soma(json.dumps({"channels": [{"id": "z"}]})) == []
    assert radio.parse_soma(json.dumps({"channels": [{"title": "t"}]})) == []
