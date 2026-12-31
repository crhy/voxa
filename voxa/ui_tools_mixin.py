"""Voice tools that act on the window itself, kept out of window.py's line budget.

The character tools change what the window shows and the problem report opens a
window, so they cannot run in the tool registry; everything else goes to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .agent.result import ToolResult
from .ui.avatars import describe_characters, find_character, is_default_voice_name
from .ui.glib_idle import idle

if TYPE_CHECKING:  # annotation only: importing voxa.intents here at load time is circular
    from . import intents


class UiToolsMixin:
    """Mixed into MainWindow: resolves the tool calls that touch the UI."""

    def _tool_result(self, call: intents.ToolCall) -> ToolResult:
        """Resolve a tool call, special-casing the character tools that touch the UI."""
        if call.tool == "change_character":
            character_id = find_character(call.args.get("name", ""))
            if character_id is None:
                return ToolResult.failure("I don't know that character.")
            self._on_shell_character_selected(character_id)
            if is_default_voice_name(call.args.get("name", "")):
                return ToolResult.success("Back to my usual voice.")
            return ToolResult.success(f"{character_id.title()} here!")
        if call.tool == "list_characters":
            lines = describe_characters()
            return ToolResult.success(" ".join(lines) if lines else "No characters to choose from.")
        if call.tool == "report_problem":
            idle(self.show_report)
            return ToolResult.success("I've opened the problem report - fill it in and press Send when you are ready. Nothing has been sent yet.")
        if call.tool == "mic_level":
            # crhy/voxa#192: the measurement lives in the Preferences dialog - the
            # voice path opens it and starts the five-second sample there.
            if call.args.get("action") == "undo":
                self._voice_undo_mic_level()
                return ToolResult.success("Microphone volume back to what it was.")
            idle(self._voice_start_mic_level)
            return ToolResult.success("Measuring your microphone - talk normally for 5 seconds.")
        return self.tools.call(call.tool, call.args)
