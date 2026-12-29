from __future__ import annotations

import logging
import os
import subprocess

from voxa import simulation
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import filemanage

log = logging.getLogger(__name__)

# The longest a step may take (crhy/voxa#161): one host command, looking up the Pictures
# folder, and each screenshot program being probed, run and checked.
SCREENSHOT_COMMAND_TIMEOUT = 10.0
FOLDER_LOOKUP_SECONDS = filemanage.FOLDER_LOOKUP_SECONDS

GRABBERS = (
    ("scrot", ["scrot", "{path}"]),
    ("gnome-screenshot", ["gnome-screenshot", "-f", "{path}"]),
    ("import", ["import", "-window", "root", "{path}"]),
    ("grim", ["grim", "{path}"]),
)

NO_GRABBER = "I could not take a screenshot on this computer."

# The folder, the timestamp, then every program probed and run, and the picture checked.
TAKE_SCREENSHOT_WORK = FOLDER_LOOKUP_SECONDS + (2 + 2 * len(GRABBERS) + 1) * SCREENSHOT_COMMAND_TIMEOUT

def _run(command: list[str], stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, stdin=stdin, timeout=SCREENSHOT_COMMAND_TIMEOUT, check=check)


def screenshot_name(stamp: str) -> str:
    return f"Screenshot {stamp}.png"


def take_screenshot() -> ToolResult:
    try:
        folder = filemanage._folder("pictures")
        if folder is None:
            return ToolResult.failure(NO_GRABBER)
        stamp = _run(["date", "+%Y-%m-%d %H-%M-%S"]).stdout.strip()
        path = os.path.join(folder, screenshot_name(stamp))
        for program, template in GRABBERS:
            probe = _run(["sh", "-c", 'command -v "$1"', "sh", program], check=False)
            if probe.returncode != 0:
                continue
            command = [part.replace("{path}", path) for part in template]
            if _run(command, check=False).returncode != 0:
                continue
            if _run(["test", "-s", path], check=False).returncode == 0:
                return ToolResult.success("Screenshot saved to Pictures.", detail=path)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(NO_GRABBER)
    return ToolResult.failure(NO_GRABBER)


def _take_screenshot_handler(args: dict[str, str]) -> ToolResult:
    return take_screenshot()


def screenshot_tools() -> list[Tool]:
    return [
        work_tool(
            name="take_screenshot",
            description="Take a screenshot of the screen and save it to the Pictures folder.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_take_screenshot_handler,
            work_seconds=TAKE_SCREENSHOT_WORK,
        ),
    ]
