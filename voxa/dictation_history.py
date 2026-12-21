"""Issue #197 finding 3: repeated Undo must never make the read-back disagree with the
document (crhy/voxa#188).

The undo's erase length used to come from the newest segment's bookkeeping alone, and
the session list lost a segment even when its deletion had failed. Here the erase
length comes from a stack of confirmed segments, and a segment leaves the stack only
after its deletion succeeded: the read-back speaks the join of what is confirmed, and
Undo takes the last confirmed segment back out of both.

Pure logic: ``erase`` is injected, so tests need neither X nor a window.
"""

from __future__ import annotations

from collections.abc import Callable


class DictationHistory:
    """The dictation session's confirmed segments: the read-back, and Undo's source."""

    def __init__(self, erase: Callable[[int], None]) -> None:
        self._erase = erase
        self._segments: list[str] = []

    def record(self, segment: str) -> None:
        """Confirm one segment: the read-back speaks it from now on, Undo can take it back."""
        if segment:
            self._segments.append(segment)

    def clear(self) -> None:
        """A new dictation session starts with an empty history."""
        self._segments.clear()

    def read_back(self) -> str:
        """What "read that back" speaks: every confirmed segment joined, in order."""
        return "".join(self._segments)

    def undo(self) -> bool:
        """Take the last confirmed segment back out of the document.

        False when nothing is confirmed or the deletion failed - the segment stays on
        the stack unless its erase worked, so the read-back never disagrees with what
        the document holds.
        """
        if not self._segments:
            return False
        segment = self._segments[-1]
        try:
            self._erase(len(segment))
        except Exception:  # noqa: BLE001 - the window refused the backspace; the segment stays
            return False
        self._segments.pop()
        return True