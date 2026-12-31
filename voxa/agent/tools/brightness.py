"""How bright the screen is (#249): the lamp behind a laptop's screen, or the picture itself where there is no such lamp.

The login service sets the lamp for whoever sits at the computer: no password and no extra program.
"""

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

# The longest a step may take (crhy/voxa#161): reading or setting the brightness is one
# host command.
BRIGHTNESS_COMMAND_TIMEOUT = 5.0
SCREEN_BRIGHTNESS_WORK_SECONDS = BRIGHTNESS_COMMAND_TIMEOUT

# Name, kind, value and highest value of each lamp; without one, what xrandr says about the connected screens.
_LOOK = r"""cd /sys/class/backlight 2>/dev/null && for d in *; do [ -r "$d/brightness" ] && echo "lamp $d $(cat "$d/type" "$d/brightness" "$d/max_brightness" | tr '\n' ' ')"; done
[ -n "$(ls /sys/class/backlight 2>/dev/null)" ] || xrandr --verbose 2>/dev/null | awk '/ connected/ {name=$1} /^\tBrightness:/ && $2 > 0 {print "picture", name, "picture", $2 * 100, 100}'"""
_KINDS = ("firmware", "platform", "raw", "picture")  # the first one that is there is the one to use (kernel documentation)
_LOWEST = {"lamp": 5, "picture": 30}  # never dark: then nobody would find the way back
_STEP = {"": 0.65, "little": 0.8, "lot": 0.4}  # the eye judges light by proportion: 100, 65, 42, 27 …


def _run(command: list[str]) -> str:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return ""
    done = run_on_host(command, timeout=BRIGHTNESS_COMMAND_TIMEOUT)
    if done.returncode:
        raise OSError((done.stdout + done.stderr).strip() or f"{command[0]} failed")
    return done.stdout


def _screens() -> list[tuple[str, str, float, int]]:
    """("lamp" or "picture", name, percent now, highest value) of the screens to change, all of the best kind."""
    found = [line.split() for line in _run(["sh", "-c", _LOOK + "\ntrue"]).splitlines()]
    found = [parts for parts in found if len(parts) == 5 and parts[2] in _KINDS and float(parts[4]) > 0]
    best = min((_KINDS.index(parts[2]) for parts in found), default=None)
    return [(how, name, 100 * float(now) / float(top), int(float(top))) for how, name, kind, now, top in found if _KINDS.index(kind) == best]


def _set(screens: list[tuple[str, str, float, int]], percent: int) -> None:
    for how, name, _now, top in screens:
        if how == "picture":
            _run(["xrandr", "--output", name, "--brightness", f"{percent / 100:.2f}"])
        else:
            _run(["gdbus", "call", "--system", "--dest", "org.freedesktop.login1", "--object-path", "/org/freedesktop/login1/session/auto",
                  "--method", "org.freedesktop.login1.Session.SetBrightness", "backlight", name, str(max(1, round(top * percent / 100)))])


def _wanted(action: str, much: str, percent: str, now: float, lowest: int) -> int | None:
    if action == "set":
        number = re.search(r"\d+", percent)
        return max(lowest, min(100, int(number[0]))) if number else None
    size = "" if not much else "little" if re.search(r"\b(?:bit|little|tad)\b", much) else "lot"
    new = round(now * _STEP[size] if action == "down" else now / _STEP[size])
    if action == "up":
        new = max(new, round(now) + 5)
    return max(lowest, min(100, new))


def screen_brightness(args: dict[str, str]) -> ToolResult:
    action = args["action"].strip().casefold()
    try:
        screens = _screens()
        if not screens:
            return ToolResult.failure("I can't change the brightness of this screen.")
        now = max(screen[2] for screen in screens)
        if action == "ask":
            return ToolResult.success(f"The screen is at {round(now)} percent.")
        new = _wanted(action, (args.get("how_much") or "").casefold(), args.get("percent") or "", now, _LOWEST[screens[0][0]])
        if new is None:
            return ToolResult.failure("How bright should the screen be? Say, for example, 50 percent.")
        if new == round(now):
            return ToolResult.success("The screen is already as bright as it gets." if new == 100 else f"The screen is at {new} percent, that's as dark as I make it."
                                      if new == _LOWEST[screens[0][0]] else f"The screen is already at {new} percent.")
        _set(screens, new)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("brightness: %s", exc)
        return ToolResult.failure("I couldn't change the brightness of the screen.")
    return ToolResult.success(f"Screen at {new} percent.")


def brightness_tools() -> list[Tool]:
    return [
        work_tool(
            name="screen_brightness", description="Dim or brighten the computer's screen, set it to a percentage, or say how bright it is.",
            parameters={"action": "up, down, set or ask", "how_much": "for up and down: empty, a little or a lot", "percent": "for set: 5 to 100"},
            risk=RiskLevel.REVERSIBLE, handler=screen_brightness, required=("action",),
            work_seconds=SCREEN_BRIGHTNESS_WORK_SECONDS,
        ),
    ]
