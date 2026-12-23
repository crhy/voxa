"""The computer's own switches: "turn on Bluetooth" is not a lamp called Bluetooth (#241)."""

from __future__ import annotations

import subprocess

import pytest

from voxa.agent.intents import route_spoken
from voxa.agent.tools import switches


@pytest.mark.parametrize(("said", "name", "state"), [
    ("Turn on Bluetooth.", "bluetooth", "on"), ("Can you turn the Wi-Fi off please?", "wifi", "off"), ("Turn Bluetooth back on", "bluetooth", "on"),
    ("Switch off the internet", "internet", "off"), ("Turn on airplane mode", "airplane mode", "on"), ("Turn on do not disturb", "do not disturb", "on"),
    ("Turn off my notifications", "notifications", "off"), ("Turn off the screen", "screen", "off"), ("Turn on power saving mode", "power saving", "on"),
    ("Enable Bluetooth", "bluetooth", "on"), ("Disable notifications", "notifications", "off"), ("Is the wifi on?", "wifi", "ask"),
    ("Is Bluetooth on?", "bluetooth", "ask"), ("Is the internet working?", "internet", "ask"), ("Disconnect from the Wi-Fi", "wifi", "off"),
    ("Turn off the microphone", "microphone", "off"), ("Mute my mic", "microphone", "off"), ("Unmute the microphone", "microphone", "on"), ("Is my mic muted?", "microphone", "ask"),
    ("Turn off the camera", "camera", "off"), ("Is my webcam on?", "camera", "ask"), ("Is something using my camera?", "camera", "ask"), ("Who is watching me through my camera?", "camera", "ask"),
])
def test_a_part_of_the_computer(said, name, state) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args) == ("computer_switch", {"name": name, "state": state})


@pytest.mark.parametrize(("said", "tool"), [
    ("Turn on dark mode", "change_theme"), ("Turn off dark mode", "change_theme"), ("Turn on noise cancellation", "set_noise_cancellation"),
    ("Turn off the sound", "system_volume"), ("Turn the sound back on", "system_volume"), ("Turn off the music", "media_control"),
    ("Turn off the radio", "media_control"), ("Turn on focus mode", "focus_start"), ("Turn off focus mode", "focus_stop"),
])
def test_what_another_tool_already_does(said, tool) -> None:
    assert route_spoken(said)[0].tool == tool


@pytest.mark.parametrize(("said", "tool", "name"), [
    ("Turn on the kitchen light", "home_turn", "kitchen light"), ("Turn the bedroom lamp off", "home_turn", "bedroom lamp"),
    ("Turn off the fan", "home_turn", "fan"), ("Turn on the night light", "home_turn", "night light"), ("Is the garage door open?", "home_status", "garage door"),
    ("Turn on the monitor light", "home_turn", "monitor light"), ("Turn the lights off", "home_turn", "lights"), ("Switch the desk lamp on", "home_turn", "desk lamp"),
])
def test_a_lamp_stays_a_lamp(said, tool, name) -> None:
    call = route_spoken(said)[0]
    assert (call.tool, call.args["name"]) == (tool, name)


@pytest.fixture
def computer(monkeypatch):
    """Stands in for the programs: ``says`` maps the start of a command to what it prints and its code."""
    ran, says = [], {}

    def run(command, *, timeout):
        ran.append(" ".join(command))
        text, code = next((says[start] for start in sorted(says, key=len, reverse=True) if ran[-1].startswith(start)), ("", 0))
        return subprocess.CompletedProcess(command, code, text, "")

    monkeypatch.setattr(switches, "run_on_host", run)
    return ran, says


def turn(name, state):
    result = switches.computer_switch({"name": name, "state": state})
    return result.ok, result.speech


def test_wifi(computer) -> None:
    ran, says = computer
    says["nmcli -t"] = ("enabled:disabled\n", 0)
    assert turn("wifi", "ask") == (True, "Wi-Fi is off.")
    assert turn("wifi", "on") == (True, "Wi-Fi is on.")
    assert ran[-1] == "nmcli radio wifi on"
    says["nmcli -t"] = ("missing:enabled\n", 0)
    assert turn("wifi", "on") == (False, "This computer has no Wi-Fi.")
    assert ran.count("nmcli radio wifi on") == 1


def test_bluetooth_is_also_unlocked(computer) -> None:
    ran, says = computer
    says["bluetoothctl show"] = ("Controller 00:11\n\tPowered: no\n", 0)
    assert turn("bluetooth", "ask") == (True, "Bluetooth is off.")
    assert turn("bluetooth", "on") == (True, "Bluetooth is on.")
    assert "/dev/rfkill" in ran[-1] and ran[-1].endswith("bluetoothctl power on")
    says["bluetoothctl power off"] = ("Failed to set power: org.bluez.Error.Failed", 1)
    assert turn("bluetooth", "off") == (False, "I couldn't turn Bluetooth off.")
    says["bluetoothctl show"] = ("No default controller available\n", 1)
    assert turn("bluetooth", "on") == (False, "This computer has no Bluetooth, or it is not plugged in.")


def test_airplane_mode_turns_off_what_there_is(computer) -> None:
    ran, says = computer
    says["nmcli -t"], says["bluetoothctl show"] = ("enabled:enabled\n", 0), ("No default controller available\n", 1)
    assert turn("airplane mode", "on") == (True, "Airplane mode is on.")
    assert "nmcli radio wifi off" in ran
    assert turn("airplane mode", "ask") == (True, "Airplane mode is off.")
    says["nmcli -t"] = ("missing:enabled\n", 0)
    assert turn("airplane mode", "on") == (False, "This computer has no Wi-Fi or Bluetooth to turn off.")


def test_notifications_are_do_not_disturb_the_other_way_round(computer) -> None:
    ran, says = computer
    assert turn("notifications", "off") == (True, "Notifications are off.")
    assert ran[-1] == "gsettings set org.mate.NotificationDaemon do-not-disturb true"
    says["gsettings set org.mate"] = ("No such schema", 1)
    assert turn("do not disturb", "on") == (True, "Do not disturb is on.")
    assert ran[-1] == "gsettings set org.gnome.desktop.notifications show-banners false"


def test_a_program_that_is_missing_is_a_failure_and_not_a_promise(computer) -> None:
    _ran, says = computer
    says["sh -c if command -v powerprofilesctl"] = ("missing\n", 0)
    assert turn("power saving", "on") == (False, "This computer has no power saving switch that I can use.")
    says["nmcli radio"] = ("not found", 127)
    says["nmcli -t"] = ("enabled:enabled\n", 0)
    assert turn("wifi", "off") == (False, "I couldn't turn Wi-Fi off.")
    says["sh -c xset"] = ("SERVER DOES NOT HAVE EXTENSION FOR DPMS OPTION", 0)
    assert turn("screen", "off") == (False, "This screen can't be turned off from here.")
    says["nmcli networking connectivity"] = ("none\n", 0)
    assert turn("internet", "ask") == (True, "There is no internet connection right now.")
    says["nmcli networking connectivity"] = ("unknown\n", 0)
    assert turn("internet", "ask") == (False, "I can't tell whether the internet connection is on.")


def test_the_microphone_is_off_for_every_program(computer, monkeypatch) -> None:
    """Every real microphone, but not the "monitor" that hears what the speakers play; and on again only what she switched off (#249)."""
    ran, says = computer
    monkeypatch.setattr(switches, "_microphones_off", [])
    says["pactl list"] = ("1\talsa_output.pci.monitor\tmodule\ts16le\tIDLE\n2\tusb_mic\tmodule\ts16le\tRUNNING\n", 0)
    ok, speech = turn("microphone", "off")
    assert ok and speech.startswith("The microphone is off. I can't hear you now.")
    says["pactl list"] = ("1\talsa_output.pci.monitor\tmodule\n2\tusb_mic\tmodule\n3\theadset\tmodule\n", 0)
    assert turn("microphone", "on") == (True, "The microphone is on.")
    assert [line for line in ran if "set-source-mute" in line] == ["pactl set-source-mute usb_mic 1", "pactl set-source-mute usb_mic 0"]
    says["env LC_ALL=C pactl get-source-mute"] = ("Mute: yes\n", 0)
    assert turn("microphone", "ask") == (True, "The microphone is off.")
    says["env LC_ALL=C pactl get-source-mute headset"] = ("Mute: no\n", 0)
    assert turn("microphone", "ask") == (True, "The microphone is on.")
    says["pactl list"] = ("1\talsa_output.pci.monitor\tmodule\n", 0)
    assert turn("microphone", "off") == (False, "This computer has no microphone.")


def test_the_camera_cannot_be_switched_but_she_says_who_uses_it(computer) -> None:
    _ran, says = computer
    look = "sh -c ls /dev/video"
    says[look] = ("none\n", 0)
    assert turn("camera", "ask") == (False, "This computer has no camera.")
    says[look] = ("", 0)
    assert turn("camera", "ask") == turn("camera", "off") == (True, "The camera is off, no program is using it.")
    says[look] = ("firefox-esr\ncheese\nfirefox-esr\n", 0)
    assert turn("camera", "ask") == (True, "Cheese and Firefox are using the camera.")
    says[look] = ("cheese\n", 0)
    assert turn("camera", "off") == (False, 'Cheese is using the camera. Say "close Cheese" to turn it off.')


def test_who_holds_a_camera_open(tmp_path, monkeypatch) -> None:
    """The real look, with a file of this very process in place of a camera."""
    camera = tmp_path / "video0"
    camera.write_text("")
    monkeypatch.setattr(switches, "_CAMERA", switches._CAMERA.replace("/dev/video", str(tmp_path / "video")))
    assert switches._camera("ask").speech == "The camera is off, no program is using it."
    with camera.open():
        assert switches._camera("ask").speech.endswith(" is using the camera.")
