from __future__ import annotations

from collections.abc import Callable

from gi.repository import GLib

__all__ = ["idle"]


def idle(callback: Callable, *args) -> None:
    # Default priority, not idle priority: an animating widget can keep the frame clock busy enough that
    # idle-priority callbacks never run, which left the model list and pull progress stuck.
    # Always one-shot, whatever the callback returns: a repeating default-priority source would starve drawing.
    def run_once() -> bool:
        callback(*args)
        return False

    GLib.idle_add(run_once, priority=GLib.PRIORITY_DEFAULT)
