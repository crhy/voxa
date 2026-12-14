"""rhY 2026-12-13: Voxa did not know the HyprSpaced theme ("hyper spaced") nor the default theme named just
"Spaced" - theme_words() drops "spaced" as filler, so those names could not be matched."""
from voxa.agent.desktoptheme import find_theme

THEMES = [
    {"id": "spaced-clear", "name": "Spaced"},
    {"id": "linux-dark", "name": "Spaced Linux Dark"},
    {"id": "hyprland", "name": "Hyprland"},
    {"id": "hyprspaced", "name": "HyprSpaced"},
    {"id": "win311", "name": "Windows 3.11"},
    {"id": "win7-aero-dark", "name": "Windows 7 Dark"},
]


def _id(spoken):
    theme = find_theme(spoken, THEMES)
    return theme and theme["id"]


def test_hyprspaced_spoken_as_two_words():
    assert _id("hyper spaced") == "hyprspaced"
    assert _id("Hyper Spaced") == "hyprspaced"
    assert _id("hyperspaced") == "hyprspaced"


def test_hyprland_still_its_own_theme():
    assert _id("hyprland") == "hyprland"
    assert _id("hyper land") == "hyprland"


def test_the_theme_named_just_spaced():
    assert _id("Spaced") == "spaced-clear"
    assert _id("the spaced theme") == "spaced-clear"
    assert _id("spaced clear") == "spaced-clear"


def test_longer_names_still_match():
    assert _id("spaced linux dark") == "linux-dark"
    assert _id("Windows 3 11") == "win311"
    assert _id("win 7 dark") == "win7-aero-dark"
