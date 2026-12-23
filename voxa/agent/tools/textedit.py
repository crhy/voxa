from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Callable

from voxa import simulation
from voxa.agent.cleanup import CLEANUP_PROMPT, clean_in_pieces
from voxa.agent.host import host_command
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

log = logging.getLogger(__name__)

ask_model: Callable | None = None
read_clipboard: Callable[[], str] | None = None
write_clipboard: Callable[[str], None] | None = None


def _run(command: list[str], stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return subprocess.run(
        host_command(command),
        input=stdin,
        capture_output=True,
        text=True,
        timeout=5,
        check=check,
    )


COPY_WAIT_SECONDS = 1.5
CLEANUP_TIMEOUT = 180.0
NOTHING_SELECTED = "I found no selected text. Select it first, or say: clean up the whole document."


def _copy_selection() -> str:
    """What is selected in the focused window, or "". The user's clipboard is put back afterwards."""
    saved = read_clipboard()
    try:
        write_clipboard("")
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+c"])
        deadline = time.monotonic() + COPY_WAIT_SECONDS
        while True:
            time.sleep(0.05)
            copied = read_clipboard()
            if copied or time.monotonic() >= deadline:
                return copied
    finally:
        write_clipboard(saved)


def _selected_text() -> str:
    return _copy_selection().strip()


def _focused_window() -> str:
    return _run(["xdotool", "getactivewindow"], check=False).stdout.strip()


def _paste_over_selection(edited: str) -> None:
    saved = read_clipboard()  # read now: it may be newer than what was there when the edit began
    try:
        write_clipboard(edited)
        time.sleep(0.1)
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+v"])
        time.sleep(0.4)
    finally:
        if read_clipboard() == edited:  # anything else was copied by the user meanwhile
            write_clipboard(saved)


def cleanup_text(args: dict[str, str]) -> ToolResult:
    if read_clipboard is None or write_clipboard is None or ask_model is None:
        return ToolResult.failure("I cannot reach the clipboard here.")
    whole = args.get("scope", "").lower() == "document"
    started = time.monotonic()
    window = _focused_window()
    if whole:
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+a"])

    def left_alone(result: ToolResult) -> ToolResult:
        if whole and window and _focused_window() == window:
            _run(["xdotool", "key", "Right"])  # drop the Select All
        return result

    copied = _copy_selection()
    if not copied.strip():
        return left_alone(
            ToolResult.failure("I could not read any text in that window." if whole else NOTHING_SELECTED)
        )
    if len(copied) > 20000:
        return left_alone(ToolResult.failure("That is too much text for me to clean up in one go."))
    before = read_clipboard()
    edited, done, total = clean_in_pieces(
        copied,
        lambda piece: ask_model(
            [
                {"role": "system", "content": CLEANUP_PROMPT},
                {"role": "user", "content": piece},
            ]
        ),
    )
    if not done or edited == copied:
        return left_alone(ToolResult.success("I was not sure about my edit, so I left your text as it was."))
    if time.monotonic() - started > CLEANUP_TIMEOUT - 5:
        return ToolResult.failure("That took too long, so I left your text as it was.")
    # The edit took a while. It may only replace the very text it was made from (#189).
    if not window or _focused_window() != window or _copy_selection() != copied:
        if read_clipboard() != before:
            return ToolResult.failure("The window or the text changed while I worked, so I did not paste my edit.")
        write_clipboard(edited)
        return ToolResult.failure(
            "The window or the text changed while I worked, so I did not paste. My edit is on the clipboard."
        )
    _paste_over_selection(edited)
    speech = "Text edited for clarity." if whole else "Selection edited for clarity."
    if done < total:
        speech += f" I left {total - done} of {total} parts as they were."
    return ToolResult.success(speech)


SUMMARY_PROMPT = "Summarise the user's text in at most three short spoken sentences. Plain words, no lists, no preamble."


def speakable(text: str, limit: int = 900) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    window = collapsed[:limit]
    cut = -1
    for marker in (". ", "! ", "? "):
        pos = window.rfind(marker)
        if pos != -1 and pos + 1 > cut:
            cut = pos + 1
    if cut == -1:
        space = window.rfind(" ")
        cut = space if space != -1 else limit
    return collapsed[:cut].rstrip() + " … That is the first part."


def read_selection(args: dict[str, str]) -> ToolResult:
    if read_clipboard is None or write_clipboard is None:
        return ToolResult.failure("I cannot reach the clipboard here.")
    text = _selected_text()
    if not text:
        return ToolResult.failure("Select some text first, then ask me to read it.")
    return ToolResult.success(speakable(text))


def read_clipboard_aloud(args: dict[str, str]) -> ToolResult:
    if read_clipboard is None:
        return ToolResult.failure("I cannot reach the clipboard here.")
    text = read_clipboard().strip()
    if not text:
        return ToolResult.failure("The clipboard is empty.")
    return ToolResult.success("The clipboard says: " + speakable(text, 600))


def summarize_selection(args: dict[str, str]) -> ToolResult:
    if read_clipboard is None or write_clipboard is None:
        return ToolResult.failure("I cannot reach the clipboard here.")
    text = _selected_text()
    if not text:
        return ToolResult.failure("Select some text first, then ask me to read it.")
    if len(text) > 20000:
        return ToolResult.failure("That is too much text for me to summarise in one go.")
    if ask_model is None:
        return ToolResult.failure("I cannot reach the clipboard here.")
    summary = ask_model(
        [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": text},
        ]
    )
    if not summary.strip():
        return ToolResult.failure("I could not summarise that.")
    return ToolResult.success(speakable(summary.strip(), 600))


def textedit_tools() -> list[Tool]:
    return [
        Tool(
            name="cleanup_text",
            description="Clean up the selected text, or the whole document, for clarity, spelling and grammar.",
            parameters={"scope": "\"document\" for the whole document; leave out for the selected text"},
            risk=RiskLevel.REVERSIBLE,
            handler=cleanup_text,
            required=(),
            timeout_seconds=CLEANUP_TIMEOUT,
        ),
        Tool(
            name="read_selection",
            description="Read the selected text in the focused window aloud.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=read_selection,
            required=(),
        ),
        Tool(
            name="read_clipboard_aloud",
            description="Read what is on the clipboard aloud.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=read_clipboard_aloud,
            required=(),
        ),
        Tool(
            name="summarize_selection",
            description="Summarise the selected text in the focused window in three short sentences.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=summarize_selection,
            required=(),
        ),
    ]
