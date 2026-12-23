""" "Dim the screen" is about the computer's screen (#249). It was no rule at all, and with a number it looked for a lamp."""

from __future__ import annotations

import subprocess

import pytest

from voxa.agent.intents import route_spoken
from voxa.agent.tools import brightness


@pytest.mark.parametrize(("said", "args"), [
    ("Dim the screen", {"action": "down", "how_much": ""}), ("Dim my laptop screen a bit", {"action": "down", "how_much": "a bit"}), ("Make the screen darker", {"action": "down", "how_much": ""}),
    ("Turn the brightness down", {"action": "down", "how_much": ""}), ("The screen is too bright", {"action": "down", "how_much": ""}), ("My eyes hurt", {"action": "down", "how_much": ""}),
    ("Can you make the screen brighter?", {"action": "up", "how_much": ""}), ("Turn up the brightness a lot", {"action": "up", "how_much": "a lot"}), ("The display is too dark", {"action": "up", "how_much": ""}),
    ("I can't see anything on the screen", {"action": "up", "how_much": ""}), ("Set the brightness to 50 percent", {"action": "set", "percent": "50"}), ("Dim the screen to 30%", {"action": "set", "percent": "30"}),
    ("Set the screen to 80 percent", {"action": "set", "percent": "80"}), ("Full brightness", {"action": "set", "percent": "100"}), ("Turn the brightness all the way down", {"action": "set", "percent": "0"}),
    ("Set the brightness to half", {"action": "set", "percent": "50"}), ("How bright is the screen?", {"action": "ask"}),
])
def test_the_screen(said, args) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("screen_brightness", args)


@pytest.mark.parametrize(("said", "tool", "name"), [
    ("Dim the lights", "home_set", "the lights"), ("Dim the kitchen lights", "home_set", "the kitchen lights"), ("Dim the lamp to 50 percent", "home_set", "the lamp"), ("The lights are too bright", "home_set", "the lights"),
    ("Dark mode", "change_theme", "dark"), ("Make the screen dark", "change_theme", "dark"), ("Turn off the screen", "computer_switch", "screen"),
])
def test_lamps_and_the_dark_theme_stay_what_they_are(said, tool, name) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args["name"]) == (tool, name)


@pytest.fixture
def screen(monkeypatch):
    """Stands in for the host: ``lines`` is what the look at the screens prints."""
    ran, lines = [], ["lamp intel_backlight raw 9600 19200"]

    def run(command, *, timeout):
        if command[:2] == ["sh", "-c"]:
            return subprocess.CompletedProcess(command, 0, "\n".join(lines) + "\n", "")
        ran.append(command)
        return subprocess.CompletedProcess(command, 0, "()\n", "")

    monkeypatch.setattr(brightness, "run_on_host", run)
    return ran, lines


def say(**args) -> str:
    return brightness.screen_brightness(args).speech


def test_the_lamp_of_a_laptop(screen) -> None:
    ran, lines = screen
    assert say(action="ask") == "The screen is at 50 percent."
    for args, percent, value in (({"action": "down"}, 32, 6144), ({"action": "down", "how_much": "a bit"}, 40, 7680), ({"action": "down", "how_much": "way"}, 20, 3840),
                                 ({"action": "up"}, 77, 14784), ({"action": "up", "how_much": "a lot"}, 100, 19200), ({"action": "set", "percent": "80"}, 80, 15360), ({"action": "set", "percent": "0"}, 5, 960)):
        assert say(**args) == f"Screen at {percent} percent."
        assert ran[-1][-4:] == ["org.freedesktop.login1.Session.SetBrightness", "backlight", "intel_backlight", str(value)]
    lines[:] = ["lamp intel_backlight raw 960 19200"]
    count = len(ran)
    assert say(action="down") == "The screen is at 5 percent, that's as dark as I make it."
    lines[:] = ["lamp intel_backlight raw 19200 19200"]
    assert say(action="up") == "The screen is already as bright as it gets."
    assert len(ran) == count


def test_the_best_of_several_lamps_and_the_picture_without_one(screen) -> None:
    ran, lines = screen
    lines[:] = ["lamp amdgpu_bl0 raw 100 255", "lamp acpi_video0 firmware 5 10"]
    assert say(action="set", percent="70") == "Screen at 70 percent." and [command[-2:] for command in ran] == [["acpi_video0", "7"]]
    ran.clear()
    lines[:] = ["picture HDMI-1 picture 100 100", "picture DP-1 picture 100 100"]
    assert say(action="set", percent="10") == "Screen at 30 percent."  # a darker picture cannot be read
    assert ran == [["xrandr", "--output", name, "--brightness", "0.30"] for name in ("HDMI-1", "DP-1")]
    lines[:] = []
    assert say(action="down") == "I can't change the brightness of this screen."


def test_a_refusal_is_not_reported_as_done(screen, monkeypatch) -> None:
    look = brightness.run_on_host
    monkeypatch.setattr(brightness, "run_on_host", lambda command, *, timeout: look(command, timeout=timeout) if command[0] == "sh" else subprocess.CompletedProcess(command, 1, "", "Access denied"))
    assert say(action="down") == "I couldn't change the brightness of the screen."


def test_the_look_at_real_files(tmp_path, monkeypatch) -> None:
    lamp = tmp_path / "intel_backlight"
    lamp.mkdir()
    for name, text in (("type", "raw"), ("brightness", "300"), ("max_brightness", "1200")):
        (lamp / name).write_text(text + "\n")
    monkeypatch.setattr(brightness, "_LOOK", brightness._LOOK.replace("/sys/class/backlight", str(tmp_path)))
    assert brightness._screens() == [("lamp", "intel_backlight", 25.0, 1200)]
