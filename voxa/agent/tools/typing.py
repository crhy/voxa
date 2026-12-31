from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Callable

import voxa.simulation
from voxa.agent.host import IN_FLATPAK
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.spoken_text import format_dictation

log = logging.getLogger("voxa.agent.tools.typing")

LAST_REPLY: str = ""
# The last dictation session's text, kept by the window next to its own _last_dictated
# (task vdict10, crhy/voxa#188): "read that back" speaks this, never the model.
LAST_DICTATED: str = ""

_KEY_COMBO = re.compile(r"^[A-Za-z0-9_+]+$")

# The longest a step may take (crhy/voxa#161): one key press is one host command with
# this deadline, and typing scales with the length of the text.
TYPE_KEY_TIMEOUT = 30.0
TYPED_CHARACTERS_BUDGET = 1000
TYPE_TEXT_WORK_SECONDS = 30.0 + 0.05 * TYPED_CHARACTERS_BUDGET

KEYS: dict[str, str] = {
    "enter": "Return",
    "tab": "Tab",
    "escape": "Escape",
    "backspace": "BackSpace",
    "select all": "ctrl+a",
    "copy": "ctrl+c",
    "paste": "ctrl+v",
    "undo": "ctrl+z",
    "save": "ctrl+s",
    "new tab": "ctrl+t",
    "close tab": "ctrl+w",
    "play pause": "XF86AudioPlay",
    "next track": "XF86AudioNext",
    "previous track": "XF86AudioPrev",
    "volume up": "XF86AudioRaiseVolume",
    "volume down": "XF86AudioLowerVolume",
    "mute": "XF86AudioMute",
    "full screen": "f",
    "space": "space",
    "page down": "Next",
    "page up": "Prior",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "refresh": "F5",
    "back": "alt+Left",
    "forward": "alt+Right",
    "find": "ctrl+f",
    "redo": "ctrl+shift+z",
    "cut": "ctrl+x",
    "zoom in": "ctrl+plus",
    "zoom out": "ctrl+minus",
}

_ALIASES: dict[str, str] = {
    "f": "full screen",
    "fullscreen": "full screen",
    "full-screen": "full screen",
    "return": "enter",
    "esc": "escape",
    "play": "play pause",
    "pause": "play pause",
    "play/pause": "play pause",
    "playpause": "play pause",
    "next": "next track",
    "previous": "previous track",
    "prev": "previous track",
    "vol up": "volume up",
    "volume up": "volume up",
    "vol down": "volume down",
    "volume down": "volume down",
}


def xdotool_available() -> bool:
    """True when the host can type with xdotool (it is always there for Flatpak)."""
    if IN_FLATPAK:
        return True
    return shutil.which("xdotool") is not None


def _type_timeout(length: int) -> float:
    """The xdotool deadline for a run of ``length`` characters, scaled with the text.

    xdotool types with --delay 12 (12 ms between keystrokes) plus its own
    per-keystroke work, so a fixed 30 s cut long dictation off mid-word and
    left the chunk half on screen (issue #174). The floor keeps the old
    deadline for short runs, so a stuck X server still fails promptly.
    """
    return TYPE_KEY_TIMEOUT + 0.05 * length


def type_text(text: str) -> None:
    """Type text into the window that currently has focus, waiting for it to land."""
    if voxa.simulation.actions_simulated():
        log.info("simulated action: would type %r", text)
        return
    run_on_host(["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", text], timeout=_type_timeout(len(text)), check=True)


def erase(count: int) -> None:
    """Delete ``count`` characters with BackSpace in the focused window."""
    if count <= 0:
        return
    if voxa.simulation.actions_simulated():
        log.info("simulated action: would erase %d characters", count)
        return
    run_on_host(["xdotool", "key", "--clearmodifiers", "--delay", "4", "--repeat", str(count), "BackSpace"], timeout=TYPE_KEY_TIMEOUT, check=True)


class PasteError(RuntimeError):
    """A completed dictation could not be delivered automatically."""


def paste_dictation(
    text: str,
    *,
    write: Callable[[str], None],
    read: Callable[[], str],
    active: Callable[[], str],
    ready: Callable[[], bool],
) -> None:
    """Deliver one final transcription. Never retry an ambiguous paste."""
    if not text or voxa.simulation.actions_simulated():
        return
    try:
        destination = active()
    except Exception:
        destination = ""
    write(text)
    if read() != text:
        raise PasteError("Could not verify the clipboard. Copy the text from Voxa.")
    try:
        if not destination or not ready() or active() != destination:
            raise PasteError("Focus changed. Your dictation is on the clipboard.")
        press_keys("ctrl+v")
    except PasteError:
        raise
    except Exception as exc:
        raise PasteError("Check the destination before pasting. Your dictation is on the clipboard.") from exc


def press_keys(combo: str) -> None:
    """Press a key combo such as ``ctrl+Return`` in the focused window."""
    if voxa.simulation.actions_simulated():
        log.info("simulated action: would press keys %s", combo)
        return
    if not _KEY_COMBO.fullmatch(combo):
        raise ValueError(f"invalid key combo: {combo}")
    run_on_host(["xdotool", "key", "--clearmodifiers", combo], timeout=TYPE_KEY_TIMEOUT, check=True)


def _type_text_handler(args: dict[str, str]) -> ToolResult:
    if not xdotool_available():
        return ToolResult.failure("I can't type here.")
    try:
        type_text(format_dictation(args["text"]))
    except Exception as exc:
        return ToolResult.failure("I can't type here.", detail=str(exc))
    return ToolResult.success("", detail=args["text"])


def _say_text_handler(args: dict[str, str]) -> ToolResult:
    return ToolResult.success(args["text"])


def _repeat_last_handler(args: dict[str, str]) -> ToolResult:
    if not LAST_REPLY:
        return ToolResult.success("I have not said anything yet.")
    return ToolResult.success(LAST_REPLY)


def _read_back_last_handler(args: dict[str, str]) -> ToolResult:
    # Task vdict10 (crhy/voxa#188): the dictated text has a deterministic answer,
    # so reading it back never goes near the model.
    if not LAST_DICTATED:
        return ToolResult.success("I have not heard you dictate anything yet.")
    return ToolResult.success(LAST_DICTATED)


def _key_combo(key: str) -> str | None:
    """Resolve a spoken key name to an xdotool combo, accepting common aliases."""
    name = re.sub(r"\s+", " ", key.strip().casefold().replace("_", " "))
    return KEYS.get(_ALIASES.get(name, name))


def _press_key_handler(args: dict[str, str]) -> ToolResult:
    combo = _key_combo(args["key"])
    if combo is None:
        return ToolResult.failure("I don't know that key.")
    if not xdotool_available():
        return ToolResult.failure("I can't type here.")
    try:
        press_keys(combo)
    except Exception as exc:
        return ToolResult.failure("I can't type here.", detail=str(exc))
    return ToolResult.success("", detail=combo)


def _send_gmail_handler(args: dict[str, str]) -> ToolResult:
    if not xdotool_available():
        return ToolResult.failure("I can't type here.")
    try:
        press_keys("ctrl+Return")
    except Exception as exc:
        return ToolResult.failure("I can't type here.", detail=str(exc))
    return ToolResult.success("Sent.")


def typing_tools() -> list[Tool]:
    return [
        work_tool(
            name="type_text",
            description="Type dictated text into the window that has focus.",
            parameters={"text": "the utterance to type"},
            risk=RiskLevel.REVERSIBLE,
            handler=_type_text_handler,
            required=("text",),
            work_seconds=TYPE_TEXT_WORK_SECONDS,
        ),
        work_tool(
            name="say_text",
            description="Speak the given text aloud without typing anything.",
            parameters={"text": "the text to speak"},
            risk=RiskLevel.READ_ONLY,
            handler=_say_text_handler,
            required=("text",),
            work_seconds=0,
        ),
        work_tool(
            name="repeat_last",
            description="Repeat the last thing Voxa said aloud.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_repeat_last_handler,
            work_seconds=0,
        ),
        work_tool(
            name="read_back_last",
            description="Read back aloud the last thing the user dictated.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_read_back_last_handler,
            work_seconds=0,
        ),
        work_tool(
            name="press_key",
            description="Press a key in the focused window.",
            parameters={"key": "key name such as enter, copy, or volume up"},
            risk=RiskLevel.REVERSIBLE,
            handler=_press_key_handler,
            required=("key",),
            work_seconds=TYPE_KEY_TIMEOUT,
        ),
        work_tool(
            name="send_gmail",
            description="Send the drafted Gmail message with ctrl+Return.",
            parameters={},
            risk=RiskLevel.EXTERNAL_WRITE,
            handler=_send_gmail_handler,
            work_seconds=TYPE_KEY_TIMEOUT,
        ),
    ]
