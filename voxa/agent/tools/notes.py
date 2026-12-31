from __future__ import annotations

import logging
import os
import subprocess
from datetime import datetime

from voxa import simulation
from voxa.agent.host import run as run_on_host
from voxa.agent.notes import FILE_NAME, note_line, parse_notes, spoken_notes, without_last
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import filemanage

log = logging.getLogger(__name__)

# The longest a step may take (crhy/voxa#161): looking up the Documents folder runs two
# host commands, reading or writing the file runs one more.
FOLDER_LOOKUP_SECONDS = filemanage.FOLDER_LOOKUP_SECONDS
NOTE_STEP_SECONDS = 6.0
NOTE_READ_WORK_SECONDS = FOLDER_LOOKUP_SECONDS + NOTE_STEP_SECONDS
NOTE_WRITE_WORK_SECONDS = NOTE_READ_WORK_SECONDS
NOTE_READ_WRITE_WORK_SECONDS = NOTE_READ_WORK_SECONDS + NOTE_WRITE_WORK_SECONDS

REACH_ERROR = "I could not reach your notes."

# Stamping the note and appending it: two steps after the folder lookup.
TAKE_NOTE_WORK_SECONDS = FOLDER_LOOKUP_SECONDS + 2 * NOTE_STEP_SECONDS


def _run(command: list[str], stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, stdin=stdin, timeout=NOTE_STEP_SECONDS, check=check)


def _path() -> str | None:
    folder = filemanage._folder("documents")
    if folder is None:
        return None
    return os.path.join(folder, FILE_NAME)


# The manifest grants the Documents folder to the sandbox, so its files are read and
# written directly; a host program per read or write cost 26 ms each (#226).
def _read_file(path: str) -> str:
    if simulation.actions_simulated():
        return ""
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _write_file(path: str, content: str) -> None:
    if simulation.actions_simulated():
        return
    # A temporary name first, then rename: a crash cannot leave half a file.
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(temporary, path)


def _append_note(path: str, line: str) -> None:
    if simulation.actions_simulated():
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{line}\n")


def _take_note_handler(args: dict[str, str]) -> ToolResult:
    text = args["text"].strip()
    if not text:
        return ToolResult.failure("What should the note say?")
    try:
        path = _path()
        if path is None:
            return ToolResult.failure(REACH_ERROR)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        line = note_line(text, stamp)
        _append_note(path, line)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    # Say the note back: a bare "Noted." does not tell the user what was understood.
    return ToolResult.success(f"I made a note: {text}.")


def _read_notes_handler(args: dict[str, str]) -> ToolResult:
    try:
        path = _path()
        if path is None:
            return ToolResult.failure(REACH_ERROR)
        content = _read_file(path)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    return ToolResult.success(spoken_notes(parse_notes(content)))


def _delete_last_note_handler(args: dict[str, str]) -> ToolResult:
    try:
        path = _path()
        if path is None:
            return ToolResult.failure(REACH_ERROR)
        content = _read_file(path)
        new_content, text = without_last(content)
        if text is None:
            return ToolResult.failure("You have no notes.")
        _write_file(path, new_content)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    return ToolResult.success(f"Deleted the note: {text}")


def _open_notes_handler(args: dict[str, str]) -> ToolResult:
    try:
        path = _path()
        if path is None:
            return ToolResult.failure(REACH_ERROR)
        content = _read_file(path)
        if not content.strip():
            return ToolResult.failure("You have no notes yet.")
        _run(["gio", "open", path], check=False)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    return ToolResult.success("Opening your notes.")


def notes_tools() -> list[Tool]:
    return [
        work_tool(
            name="take_note",
            description="Add a note to the Voxa Notes text file in the Documents folder.",
            parameters={"text": "what the note should say"},
            risk=RiskLevel.REVERSIBLE,
            handler=_take_note_handler,
            required=("text",),
            work_seconds=TAKE_NOTE_WORK_SECONDS,
        ),
        work_tool(
            name="read_notes",
            description="Read back the notes, newest first.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_read_notes_handler,
            work_seconds=NOTE_READ_WORK_SECONDS,
        ),
        work_tool(
            name="delete_last_note",
            description="Delete the most recent note.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_delete_last_note_handler,
            work_seconds=NOTE_READ_WRITE_WORK_SECONDS,
        ),
        work_tool(
            name="open_notes",
            description="Open the Voxa Notes text file in the Documents folder.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_open_notes_handler,
            work_seconds=NOTE_READ_WRITE_WORK_SECONDS,
        ),
    ]
