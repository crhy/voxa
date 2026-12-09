"""crhy/voxa#139: the notification pop-up never covers the left-column menu.

rhY: "The notification pop up on the left is too low and occludes part of the
menu."  The pop-up (NoticeBar) used to float over the window as its own
overlay and, at the app's default width, sat on top of the left column.  It is
part of the left column now - right above the FACIAL QUALITY / Local AI
controls - so GTK lays it out clear of the menu at every window size.
tools/notification_bounds.py measures the same bounds; these tests pin the
zero-overlap result at the sizes the task names plus the app's own default.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.ui.shell import AssistantShell  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

#: The same typical notification tools/notification_bounds.py triggers.
NOTICE_TEXT = "Reminder: your five-minute screen break is up - stretch your legs and rest your eyes"

#: The two sizes the task names, plus the app's own default (850x600), where the
#: old top-centre pop-up really did cover the top of the left column.
SIZES = ((850, 600), (1280, 800), (1920, 1080))


def _pump(seconds: float = 1.5) -> None:
    """Spin the main context until GTK has laid the notification out."""
    deadline = time.monotonic() + seconds
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        time.sleep(0.02)


def _rect(widget: Gtk.Widget, relative_to: Gtk.Widget) -> tuple[int, int, int, int]:
    ok, rect = widget.compute_bounds(relative_to)
    assert ok, "widget has no bounds against the window"
    return (
        round(rect.get_x()),
        round(rect.get_y()),
        round(rect.get_width()),
        round(rect.get_height()),
    )


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Overlap area in px^2 of two (x, y, w, h) rectangles - same as the tool."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    return width * height if width > 0 and height > 0 else 0


@pytest.fixture(scope="module")
def application():
    """One registered Adw.Application for the module (an application id can register once per process)."""
    app = Adw.Application(application_id="io.github.crhy.voxa.vx27placement")
    app.register(None)
    return app


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    return MainWindow(application)


def _menu_widgets(shell: AssistantShell) -> list[tuple[str, Gtk.Widget]]:
    widgets = [(f"menu button {label}", button) for label, button in sorted(shell.face_quality._buttons.items())]
    widgets.append(("menu button Local AI (model selector)", shell.model_selector))
    widgets.append(("menu button attach", shell.attachment_button))
    widgets.append(("tips panel", shell.tips_panel))
    widgets.append(("choice card", shell.choice_overlay))
    widgets.append(("task rail", shell.task_panel))
    return widgets


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_notification_never_overlaps_the_left_column_menu(window, width: int, height: int) -> None:
    win = window
    win.set_default_size(width, height)
    win.present()
    _pump()
    win._toast(NOTICE_TEXT)
    _pump()

    shell = win.shell
    assert shell.notice_bar.get_reveal_child(), "the notification must be visible for the test"
    popup = _rect(shell.notice_bar, win)

    for label, widget in _menu_widgets(shell):
        assert _overlap(popup, _rect(widget, win)) == 0, f"the pop-up covers the {label}"

    # And the pop-up is fully on screen, at every size the test runs.
    x, y, w, h = popup
    assert 0 <= x and x + w <= win.get_width()
    assert 0 <= y and y + h <= win.get_height()

    win._closing = True
    win.destroy()
    _pump(0.2)


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_notification_is_part_of_the_left_column(window, width: int, height: int) -> None:
    """The structural guarantee: it lives in the column's flow, so GTK keeps it apart."""
    win = window
    win.set_default_size(width, height)
    win.present()
    _pump()

    shell = win.shell
    assert shell.notice_bar.is_ancestor(shell._left_column)
    assert shell.notice_bar.get_parent() is shell._left_column

    win._closing = True
    win.destroy()
    _pump(0.2)