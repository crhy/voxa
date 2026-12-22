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
from voxa.agent.tools.windows import _active_window_id

log = logging.getLogger(__name__)

ask_model: Callable | None = None
read_clipboard: Callable[[], str] | None = None
write_clipboard: Callable[[str], None] | None = None
#: Shows an edit that was not applied, with Copy and Discard; set by the window.
show_review: Callable[[str], None] | None = None

#: How long a program may take to answer Ctrl+C: 1.5 s in all.
COPY_WAIT_STEPS = 30
COPY_WAIT_SECONDS = 0.05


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


def _copy() -> str:
    """The selected text of the focused window; empty when nothing arrives in time.

    The clipboard holds what it held before again when this returns. A slow program gets
    COPY_WAIT_STEPS to answer: silence is never taken to mean that nothing is selected and
    something larger is wanted (issue #189).
    """
    saved = read_clipboard()
    write_clipboard("")
    try:
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+c"])
        for _ in range(COPY_WAIT_STEPS):
            time.sleep(COPY_WAIT_SECONDS)
            copied = read_clipboard()
            if copied:
                return copied
        return ""
    finally:
        write_clipboard(saved)


def _paste(text: str) -> None:
    """Paste ``text`` once and give the clipboard back, unless something newer is on it."""
    saved = read_clipboard()
    write_clipboard(text)
    try:
        time.sleep(0.1)
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+v"])
        time.sleep(0.4)
    finally:
        if read_clipboard() == text:
            write_clipboard(saved)


def _keep_for_review(text: str, why: str) -> ToolResult:
    """The edit is not applied; the user decides what to do with it."""
    if show_review is None:
        return ToolResult.failure(f"{why} I did not change anything.")
    show_review(text)
    return ToolResult.success(f"{why} I did not change anything. My version is waiting in my window.")


def cleanup_text(args: dict[str, str]) -> ToolResult:
    whole = args.get("scope", "") == "document"
    window = _active_window_id()
    result, pasted = _cleanup(whole, window)
    if whole and window and not pasted and _active_window_id() == window:
        # Everything is still selected there: the next key would replace the whole document.
        _run(["xdotool", "key", "Right"], check=False)
    return result


def _cleanup(whole: bool, window: str) -> tuple[ToolResult, bool]:
    """The result, and whether the edit is in the text now.

    Edits the selection, or the whole document only when that was asked for (issue #189).

    The model can take a while, and the user goes on working meanwhile. The edit replaces the
    text only while the same window still has the same text selected; otherwise it is offered
    for review and nothing is pasted.
    """
    if read_clipboard is None or write_clipboard is None or ask_model is None:
        return ToolResult.failure("I cannot reach the clipboard here."), False
    if whole:
        _run(["xdotool", "key", "--clearmodifiers", "ctrl+a"])
    copied = _copy()
    if not copied.strip():
        if whole:
            return ToolResult.failure("I could not read any text in that window."), False
        return ToolResult.failure(
            "I could not read a selection. Select the text first, or ask me to clean up the whole document."
        ), False
    if len(copied) > 20000:
        return ToolResult.failure("That is too much text for me to clean up in one go."), False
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
        return ToolResult.success("I was not sure about my edit, so I left your text as it was."), False
    if not window:
        return _keep_for_review(edited, "I cannot tell which window your text is in."), False
    if _active_window_id() != window:
        return _keep_for_review(edited, "You are in another window now."), False
    # The copy also shows whether the cursor, the tab or the text changed in the same window.
    if _copy() != copied or _active_window_id() != window:
        return _keep_for_review(edited, "The text or the selection has changed."), False
    try:
        _paste(edited)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("the edited text could not be pasted: %s", type(exc).__name__)
        return _keep_for_review(edited, "I could not paste my edit."), False
    speech = "Text edited for clarity." if whole else "Selection edited for clarity."
    if done < total:
        speech += f" I left {total - done} of {total} parts as they were."
    return ToolResult.success(speech), True


SUMMARY_PROMPT = "Summarise the user's text in at most three short spoken sentences. Plain words, no lists, no preamble."


def _selected_text() -> str:
    return _copy().strip()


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
            description="Clean up the selected text in the focused window for clarity, spelling and grammar.",
            parameters={"scope": "'document' only when the user asks for the whole document; otherwise empty"},
            risk=RiskLevel.REVERSIBLE,
            handler=cleanup_text,
            required=(),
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
