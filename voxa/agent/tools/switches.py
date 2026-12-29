"""The switches of the computer itself (#241, #249): Wi-Fi, Bluetooth, internet, notifications, the screen, power saving, microphone, camera."""

from __future__ import annotations

import logging
import re
import subprocess

from voxa import simulation
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult

log = logging.getLogger(__name__)

# The longest a step may take (crhy/voxa#161): switching power mode is one host command.
SWITCH_COMMAND_TIMEOUT = 8.0
COMPUTER_SWITCH_WORK_SECONDS = SWITCH_COMMAND_TIMEOUT

SPOKEN = {
    "wifi": "Wi-Fi", "bluetooth": "Bluetooth", "internet": "the internet connection", "airplane mode": "airplane mode",
    "do not disturb": "do not disturb", "notifications": "notifications", "screen": "the screen", "power saving": "power saving",
    "microphone": "the microphone", "camera": "the camera",
}
# MATE first; GNOME turns it round and calls it "show banners".
_QUIET = ((["org.mate.NotificationDaemon", "do-not-disturb"], True), (["org.gnome.desktop.notifications", "show-banners"], False))
# A lock in the kernel (rfkill) keeps bluetoothctl from switching it on. Eight bytes to /dev/rfkill undo it for all Bluetooth.
_UNLOCK_BLUETOOTH = r"[ -w /dev/rfkill ] && printf '\0\0\0\0\2\3\0\0' > /dev/rfkill; sleep 0.2; exec bluetoothctl power on"


class _Missing(Exception):
    """This computer does not have it; the text says so."""


def _run(command: list[str]) -> str:
    """What the command printed; OSError when it cannot be run or says that it failed."""
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return ""
    done = run_on_host(command, timeout=SWITCH_COMMAND_TIMEOUT)
    if done.returncode:
        raise OSError((done.stdout + done.stderr).strip() or f"{command[0]} failed")
    return done.stdout


def _wifi(on: bool | None) -> bool:
    hardware, _, radio = _run(["nmcli", "-t", "-f", "WIFI-HW,WIFI", "radio"]).strip().partition(":")
    if hardware == "missing":
        raise _Missing("This computer has no Wi-Fi.")
    if on is None:
        return radio == "enabled"
    _run(["nmcli", "radio", "wifi", "on" if on else "off"])
    return on


def _bluetooth(on: bool | None) -> bool:
    try:
        shown = _run(["bluetoothctl", "show"])
    except OSError as exc:
        if "No default controller" in str(exc):
            raise _Missing("This computer has no Bluetooth, or it is not plugged in.") from exc
        raise
    if on is None:
        return "Powered: yes" in shown
    _run(["sh", "-c", _UNLOCK_BLUETOOTH] if on else ["bluetoothctl", "power", "off"])
    return on


def _internet(on: bool | None) -> bool:
    if on is None:
        reach = _run(["nmcli", "networking", "connectivity"]).strip()
        if reach == "unknown":
            raise OSError("NetworkManager does not check the connection")
        return reach == "full"
    _run(["nmcli", "networking", "on" if on else "off"])
    return on


def _airplane(on: bool | None) -> bool:
    states = []
    for radio in (_wifi, _bluetooth):
        try:
            states.append(radio(None if on is None else not on))
        except _Missing:
            continue
    if not states:
        raise _Missing("This computer has no Wi-Fi or Bluetooth to turn off.")
    return not any(states)


def _quiet(on: bool | None) -> bool:
    for key, value in _QUIET:
        try:
            if on is None:
                return (_run(["gsettings", "get", *key]).strip() == "true") is value
            _run(["gsettings", "set", *key, "true" if on is value else "false"])
            return on
        except OSError as exc:
            log.info("no %s here: %s", key[0], exc)
    raise _Missing("I can't quiet the notifications on this desktop.")


def _notifications(on: bool | None) -> bool:
    return not _quiet(None if on is None else not on)


def _screen(on: bool | None) -> bool:
    if on is not None and "DPMS" in _run(["sh", "-c", f"xset dpms force {'on' if on else 'off'} 2>&1 | tr a-z A-Z"]):
        raise _Missing("This screen can't be turned off from here.")
    return on is not False


# Without powerprofilesctl the firmware may offer the same choice itself, if this user may write it.
_PROFILE = r"""if command -v powerprofilesctl >/dev/null; then
  if [ "$1" = ask ]; then exec powerprofilesctl get; else exec powerprofilesctl set "$1"; fi
fi
cd /sys/firmware/acpi 2>/dev/null && [ -r platform_profile ] || { echo missing; exit; }
if [ "$1" = ask ]; then exec cat platform_profile; fi
[ -w platform_profile ] || { echo missing; exit; }
[ "$1" = power-saver ] && set -- low-power
echo "$1" > platform_profile"""


def _power_saving(on: bool | None) -> bool:
    said = _run(["sh", "-c", _PROFILE, "sh", "ask" if on is None else "power-saver" if on else "balanced"]).strip()
    if said == "missing":
        raise _Missing("This computer has no power saving switch that I can use.")
    return said in {"power-saver", "low-power"} if on is None else on


_microphones_off: list[str] = []  # the ones she switched off, to switch on just those again


def _microphone(on: bool | None) -> bool:
    """Off for every program on the computer, not only for her."""
    listed = [line.split("\t")[1] for line in _run(["pactl", "list", "sources", "short"]).splitlines() if line.count("\t") > 1]
    there = [name for name in listed if not name.endswith(".monitor")]  # a monitor is what the speakers play
    if not there:
        raise _Missing("This computer has no microphone.")
    if on is None:
        return any("yes" not in _run(["env", "LC_ALL=C", "pactl", "get-source-mute", name]) for name in there)
    for name in there if not on else [name for name in there if name in _microphones_off] or there:
        _run(["pactl", "set-source-mute", name, "0" if on else "1"])
    _microphones_off[:] = [] if on else there
    return on


# The programs of this user that hold a camera open. Other users' programs cannot be seen.
_CAMERA = r"""ls /dev/video* >/dev/null 2>&1 || { echo none; exit; }
find /proc/[0-9]*/fd -lname '/dev/video*' 2>/dev/null | cut -d/ -f3 | sort -u | while read -r pid; do cat "/proc/$pid/comm"; done"""


def _camera(state: str) -> ToolResult:
    """A camera has no switch that a program may use, but she can say who is looking."""
    found = _run(["sh", "-c", _CAMERA]).split("\n")
    if "none" in found:
        return ToolResult.failure("This computer has no camera.")
    names = sorted({re.split(r"[-_. ]", name)[0].capitalize() for name in found if name.strip()})
    if state == "on":
        return ToolResult.success("The camera turns on by itself when a program uses it.")
    if not names:
        return ToolResult.success("The camera is off, no program is using it.")
    using = f"{' and '.join(names)} {'is' if len(names) == 1 else 'are'} using the camera."
    if state == "ask":
        return ToolResult.success(using)
    return ToolResult.failure(f"{using} Say \"close {names[0]}\" to turn it off.")


_SWITCHES = {
    "wifi": _wifi, "bluetooth": _bluetooth, "internet": _internet, "airplane mode": _airplane,
    "do not disturb": _quiet, "notifications": _notifications, "screen": _screen, "power saving": _power_saving,
    "microphone": _microphone,
}


def computer_switch(args: dict[str, str]) -> ToolResult:
    name, state = args["name"].strip().casefold(), args["state"].strip().casefold()
    if name not in SPOKEN or state not in {"on", "off", "ask"}:
        return ToolResult.failure("I can't switch that on this computer.")
    said, verb = SPOKEN[name], "are" if name == "notifications" else "is"
    try:
        if name == "camera":
            return _camera(state)
        is_on = _SWITCHES[name]({"on": True, "off": False, "ask": None}[state])
    except _Missing as exc:
        return ToolResult.failure(str(exc))
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("%s %s: %s", name, state, exc)
        if state == "ask":
            return ToolResult.failure(f"I can't tell whether {said} {verb} on.")
        return ToolResult.failure(f"I couldn't turn {said} {state}.")
    if name == "internet" and state == "ask":
        return ToolResult.success("The internet is working." if is_on else "There is no internet connection right now.")
    done = f"{said[0].upper()}{said[1:]} {verb} {'on' if is_on else 'off'}."
    if name == "microphone" and state == "off":
        done += " I can't hear you now. To turn it on again, type \"turn on the microphone\" or use the sound settings."
    return ToolResult.success(done)


def switch_tools() -> list[Tool]:
    return [
        work_tool(
            name="computer_switch",
            description="Turn a part of this computer on or off, or say whether it is on: Wi-Fi, Bluetooth, internet, airplane mode, do not disturb, notifications, the screen, power saving, the microphone. For the camera, say which program is using it.",
            parameters={"name": "one of " + ", ".join(SPOKEN), "state": "on, off or ask"},
            risk=RiskLevel.REVERSIBLE,
            handler=computer_switch,
            required=("name", "state"),
            work_seconds=COMPUTER_SWITCH_WORK_SECONDS,
        ),
    ]
