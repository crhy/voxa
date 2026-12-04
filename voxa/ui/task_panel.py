"""Compact floating task rail: ACTIVE TASKS and TO DO sections."""

from __future__ import annotations

from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Pango", "1.0")
from gi.repository import GLib, Gtk, Pango  # noqa: E402

from voxa.errors import friendly_error  # noqa: E402

from .state import TaskState, VoxaTask  # noqa: E402

MAX_CONTENT_HEIGHT = 360
#: Never squash the list below this; the assistant shell caps it to the room
#: that is left above the bottom-left controls.
MIN_CONTENT_HEIGHT = 120
#: GTK CSS cannot cap a widget's width, so labels wrap at this many characters
#: to keep the panel within the 250-285 px the design calls for.
LABEL_WIDTH_CHARS = 26
PANEL_MIN_WIDTH = 250
#: A failed or cancelled task stays visible this long, then drops from the list.
ENDED_HIDE_MS = 12000
#: A detail label wraps and is capped at this many lines, with an ellipsis.
DETAIL_MAX_LINES = 3


def _detail_for(task: VoxaTask) -> str:
    if task.detail:
        return task.detail
    if task.state is TaskState.FAILED:
        return friendly_error(task.error or "Failed")
    if task.state is TaskState.WAITING:
        return "Waiting for approval"
    if task.progress is not None:
        return f"{int(task.progress * 100)}%"
    return ""


class TaskPanel(Gtk.Box):
    """Task list rendered from the assistant model; hidden when empty."""

    def __init__(self, on_cancel: Callable[[str], None] | None = None) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.add_css_class("voxa-task-panel")
        self.on_cancel = on_cancel
        self.set_size_request(PANEL_MIN_WIDTH, -1)

        # The rail clips its own children so a row can never be drawn outside
        # it (crhy/voxa#139): the list scrolls inside the ScrolledWindow below.
        self.set_overflow(Gtk.Overflow.HIDDEN)

        self._content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        scroller = Gtk.ScrolledWindow()
        scroller.set_propagate_natural_height(True)
        scroller.set_min_content_height(MIN_CONTENT_HEIGHT)
        # Vertical scrolling only; the horizontal scrollbar is never wanted.
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_max_content_height(MAX_CONTENT_HEIGHT)
        self._scroller = scroller
        self.append(scroller)
        self.set_visible(False)
        self._last_tasks: list[VoxaTask] = []
        self._hide_source = 0

    def set_max_height(self, available_height: int) -> None:
        """Cap the scrolled list to the free space left in the left column.

        The assistant shell hands in the room between the tips text and the
        FACIAL QUALITY / Local AI controls; a list longer than that scrolls
        inside the rail, and its rows already wrap and ellipsize.
        """
        self._max_height = max(MIN_CONTENT_HEIGHT, available_height)
        self._scroller.set_max_content_height(self._max_height)

    def set_tasks(self, tasks: list[VoxaTask]) -> None:
        """Rebuild the panel from a task snapshot and (re)arm the hide timer."""
        self._last_tasks = tasks
        if self._hide_source:
            GLib.source_remove(self._hide_source)
            self._hide_source = 0
        self._rebuild(tasks, hide_ended=False)
        if any(t.state in (TaskState.FAILED, TaskState.CANCELLED) for t in tasks):
            self._hide_source = GLib.timeout_add(ENDED_HIDE_MS, self._expire_ended)

    def _expire_ended(self) -> bool:
        """Drop failed/cancelled tasks once their hide timer fires."""
        self._hide_source = 0
        self._rebuild(self._last_tasks, hide_ended=True)
        return False

    def _rebuild(self, tasks: list[VoxaTask], *, hide_ended: bool) -> None:
        ended = (TaskState.FAILED, TaskState.CANCELLED)
        active = [
            t
            for t in tasks
            if t.state in (TaskState.RUNNING, TaskState.WAITING, TaskState.FAILED)
            and not (hide_ended and t.state in ended)
        ]
        todo = [t for t in tasks if t.state is TaskState.QUEUED]

        child = self._content.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self._content.remove(child)
            child = nxt

        if not active and not todo:
            self.set_visible(False)
            return

        self.set_visible(True)
        if active:
            heading = "ACTIVE TASKS" if any(t.state is TaskState.RUNNING for t in active) else "TASKS"
            self._content.append(self._section_heading(heading))
            for task in active:
                self._content.append(self._task_row(task, cancellable=task.state is not TaskState.FAILED))
        if todo:
            self._content.append(self._section_heading("TO DO"))
            for task in todo:
                self._content.append(self._task_row(task, cancellable=False))

    def _section_heading(self, text: str) -> Gtk.Label:
        label = Gtk.Label(label=text)
        label.set_xalign(0)
        label.add_css_class("voxa-section")
        return label

    def _task_row(self, task: VoxaTask, *, cancellable: bool) -> Gtk.Box:
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)

        bullet = Gtk.Label(label="●" if task.state is not TaskState.QUEUED else "□")
        bullet.add_css_class("voxa-task-bullet")

        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        text.set_hexpand(True)
        title = Gtk.Label(label=task.title)
        title.set_xalign(0)
        title.set_wrap(True)
        title.set_max_width_chars(LABEL_WIDTH_CHARS)
        title.add_css_class("voxa-task-title")
        detail = Gtk.Label(label=_detail_for(task))
        detail.set_xalign(0)
        detail.set_wrap(True)
        detail.set_max_width_chars(LABEL_WIDTH_CHARS)
        detail.set_lines(DETAIL_MAX_LINES)
        detail.set_ellipsize(Pango.EllipsizeMode.END)
        detail.add_css_class("voxa-task-detail")
        if task.state is TaskState.FAILED:
            detail.add_css_class("error")
        text.append(title)
        text.append(detail)

        row.append(bullet)
        row.append(text)

        if cancellable and self.on_cancel is not None:
            cancel = Gtk.Button(icon_name="window-close-symbolic")
            cancel.add_css_class("flat")
            cancel.add_css_class("voxa-cancel")
            cancel.update_property([Gtk.AccessibleProperty.LABEL], ["Cancel task"])
            cancel.connect("clicked", lambda *_: self.on_cancel(task.id))
            row.append(cancel)

        return row
