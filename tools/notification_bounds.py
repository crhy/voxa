#!/usr/bin/env python3
"""vx27 (crhy/voxa#139): where the notification pop-up lands next to the left column.

Builds the real MainWindow under Xvfb (audio and brains stubbed like the window
tests), triggers a typical notification, then prints the pop-up's allocation and
every left-column menu button's allocation - Gtk compute_bounds against the
window - plus the pixel overlap between the pop-up and each of them.  With
``--screenshot PATH`` the window is also rendered to a PNG (Gtk.WidgetPaintable).
The sizes include the app's own default (850x600), where the pop-up really did
cover the top of the left column, plus the two sizes the task names.

    dbus-run-session -- xvfb-run -a -s "-screen 0 1920x1080x24" \\
        /usr/bin/python3 tools/notification_bounds.py --screenshot /tmp/vx27.png
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: A typical notification: a reminder phrase long enough to wrap to two lines.
NOTICE_TEXT = "Reminder: your five-minute screen break is up - stretch your legs and rest your eyes"

SIZES = ((850, 600), (1280, 800), (1920, 1080))


def _pump(seconds: float) -> None:
    """Spin the main context until GTK has laid the notification out."""
    deadline = time.monotonic() + seconds
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        time.sleep(0.02)


def _rect(widget, relative_to) -> tuple[int, int, int, int] | None:
    ok, rect = widget.compute_bounds(relative_to)
    if not ok:
        return None
    return (
        round(rect.get_x()),
        round(rect.get_y()),
        round(rect.get_width()),
        round(rect.get_height()),
    )


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Overlap area in px^2 of two (x, y, w, h) rectangles."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    return width * height if width > 0 and height > 0 else 0


def _measure(win, width: int, height: int) -> None:
    shell = win.shell
    popup = _rect(shell.notice_bar, win)
    print(f"\n== window {width}x{height} ==")
    print(f"window size: {win.get_width()}x{win.get_height()}")
    print(f"notification pop-up: {popup}")

    menu_buttons: list[tuple[str, object]] = []
    for label, button in sorted(shell.face_quality._buttons.items()):
        menu_buttons.append((f"menu button {label}", button))
    menu_buttons.append(("menu button Local AI (model selector)", shell.model_selector))
    menu_buttons.append(("menu button attach", shell.attachment_button))

    total = 0
    for label, widget in menu_buttons:
        rect = _rect(widget, win)
        hit = _overlap(popup, rect) if popup and rect else 0
        total += hit
        print(f"  {label}: {rect} overlap={hit}")
    print(f"  TOTAL overlap with the notification pop-up: {total} px^2")

    # Diagnostics: every other floating overlay, so a pop-up that is not the
    # notice bar can be spotted too.
    for label, widget in (
        ("tips panel", shell.tips_panel),
        ("choice card", shell.choice_overlay),
        ("task rail", shell.task_panel),
        ("left column", shell._left_column),
        ("exchange panel", shell.exchange_panel),
        ("focus pop-up", shell.focus_popup),
        ("status controls", shell.status_controls),
    ):
        print(f"  [diag] {label}: {_rect(widget, win)}")


def _screenshot(win, path: str) -> None:
    width, height = win.get_width(), win.get_height()
    paintable = Gtk.WidgetPaintable.new(win)
    snapshot = Gtk.Snapshot()
    paintable.snapshot(snapshot, width, height)
    node = snapshot.to_node()
    renderer = win.get_native().get_renderer()
    texture = renderer.render_texture(node, None)
    if not texture.save_to_png(path):
        raise SystemExit(f"could not write {path}")
    print(f"screenshot: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="vx27 notification pop-up bounds")
    parser.add_argument("--screenshot", metavar="PATH", help="render the window to this PNG")
    args = parser.parse_args()

    # A throwaway home/config so the tool never touches rhY's real data.
    home = tempfile.mkdtemp(prefix="voxa-vx27-")
    os.environ["HOME"] = home
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        os.environ[var] = str(Path(home) / sub)

    global GLib, Gtk  # noqa: PLW0603 - gi imports must happen after the env is set

    import gi

    gi.require_version("Adw", "1")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Adw, GLib, Gtk  # noqa: PLC0415

    from voxa.window import MainWindow  # noqa: PLC0415

    if not Gtk.init_check():
        print("no GTK display available")
        return 1
    Adw.init()

    # Stub the slow or networked start-up work, exactly like the window tests.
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
        setattr(MainWindow, name, lambda *args, **kwargs: None)

    for index, (width, height) in enumerate(SIZES):
        # Every segment of a GApplication id must start with a letter: a numeric
        # segment falls back to the anonymous path and the second registration
        # then collides with the first one.
        app = Adw.Application(application_id=f"io.github.crhy.voxa.vx27bounds-{chr(ord('a') + index)}")
        app.register(None)
        win = MainWindow(app)
        win.set_default_size(width, height)
        win.present()
        _pump(1.5)
        win._toast(NOTICE_TEXT)
        _pump(1.5)
        _measure(win, width, height)
        if args.screenshot and index == 0:
            _screenshot(win, args.screenshot)
        win._closing = True
        win.destroy()
        _pump(0.2)

    shutil.rmtree(home, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())