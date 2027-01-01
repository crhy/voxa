"""#134: the grey lockup. Two calls blocked the GTK main thread, and barge.log names both.

The watchdog's caught stacks (docs/voxatest/live-rc7-20261212/barge-1212-1213.log,
docs/voxatest/session-20261213-1737/barge-rhy-session.log) hold 26 stalls. 22 of them are one
path: the 500 ms focus timer (idle_mixin._sync_window_focus -> shell.set_window_focus ->
focus_window.keep_on_top -> x11hints.raise_at) opened a whole X connection and XSync-ed it on
the GTK main thread, 0.21-0.27 s every tick while the floating head is up. One more is
audio.start_device_watch -> watcher.poll_once -> pactl, the first read of the output device.
The other two (planner's inter-step sleep, hearing.stop's join) already run beside the window.
"""

from __future__ import annotations

import time
import types

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

Adw.init()

from gi.repository import GLib  # noqa: E402

from voxa.audio import AudioCapture  # noqa: E402
from voxa.ui import x11hints  # noqa: E402
from voxa.ui.shell import AssistantShell  # noqa: E402
from voxa.ui.state import AssistantModel  # noqa: E402

# What the desktop greys on, and what one focus tick cost in barge.log.
MAIN_THREAD_BUDGET = 0.05
LOADED_X_SYNC_SECONDS = 0.2


def _pump(iterations: int = 200) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class _LoadedX:
    """A standing X server that answers as slowly as the reporter's did: what barge.log measured."""

    def __init__(self) -> None:
        self.opens = 0
        self.syncs = 0

    def XOpenDisplay(self, _name):
        self.opens += 1
        return 1

    def XSetErrorHandler(self, _handler):
        return None

    def XSync(self, _display, _flush):
        self.syncs += 1
        time.sleep(LOADED_X_SYNC_SECONDS)

    def XCloseDisplay(self, _display):
        pass

    def XMoveWindow(self, _display, _window, _x, _y):
        pass

    def XRaiseWindow(self, _display, _window):
        pass

    def XChangeWindowAttributes(self, _display, _window, _mask, _attributes):
        pass


def _drain_raises(timeout: float = 5.0) -> None:
    """Wait for the raise worker to take what was queued, so a test sees the real work.

    Before the fix the raise ran on the caller's thread, so there is nothing to drain.
    """
    pending = getattr(x11hints, "_raise_pending", lambda: 0)
    deadline = time.monotonic() + timeout
    while pending() and time.monotonic() < deadline:
        time.sleep(0.01)


def _installed_shell() -> AssistantShell:
    shell = AssistantShell(AssistantModel())
    shell.enable_focus_window()
    return shell


def test_the_focus_tick_never_blocks_the_main_thread(monkeypatch) -> None:
    loaded = _LoadedX()
    monkeypatch.setattr(x11hints, "_load", lambda: loaded)
    monkeypatch.setattr(x11hints, "_DISPLAY", None)
    shell = _installed_shell()
    shell.set_window_focus(False)  # the first show: detach_from_window_manager, once
    _pump()
    assert shell.focus_window is not None and shell.focus_window._xid, "the pop-up has no X window id"
    started = time.perf_counter()
    shell.set_window_focus(False)  # the recurring keep_on_top tick the watchdog caught
    elapsed = time.perf_counter() - started
    _drain_raises()
    shell.close_focus_window()
    assert elapsed < MAIN_THREAD_BUDGET, (
        f"the 500 ms focus tick blocked the GTK main thread for {elapsed:.3f}s (#134)"
    )
    assert loaded.syncs >= 2, "the raise never reached X, so nothing was measured"


def test_one_x_connection_for_the_whole_process(monkeypatch) -> None:
    loaded = _LoadedX()
    monkeypatch.setattr(x11hints, "_load", lambda: loaded)
    monkeypatch.setattr(x11hints, "_DISPLAY", None)
    shell = _installed_shell()
    shell.set_window_focus(False)
    _pump()
    for _ in range(4):  # four more ticks, as the 500 ms timer does while the head is up
        shell.set_window_focus(False)
    _drain_raises()
    shell.close_focus_window()
    assert loaded.opens == 1, f"every tick opened a new X connection (#134): {loaded.opens} opens"


def test_the_first_device_read_never_blocks_the_main_thread() -> None:
    def runner(_argv, **_kwargs):
        time.sleep(LOADED_X_SYNC_SECONDS)  # a loaded PulseAudio, as barge.log caught it
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    capture = AudioCapture()
    started = time.perf_counter()
    capture.start_device_watch(runner=runner)
    elapsed = time.perf_counter() - started
    capture.stop_device_watch()
    assert elapsed < MAIN_THREAD_BUDGET, (
        f"the first pactl read blocked the GTK main thread for {elapsed:.3f}s (#134)"
    )

def test_an_x_error_reaches_the_handler_that_owns_the_display() -> None:
    """Xlib keeps only the address of the handler. It was a local function object: Python freed it,
    so the first X error called freed memory. It also silenced every other connection, GDK's too."""
    import ctypes
    import gc

    seen: list[int] = []
    gdk = x11hints._ERROR_HANDLER(lambda display, _event: seen.append(display) or 7)
    installed: list[int] = []

    class Lib:
        def XSetErrorHandler(self, handler):
            installed.append(handler.value)
            return ctypes.cast(gdk, ctypes.c_void_p).value

    x11hints._install_error_handler(Lib(), 1)
    gc.collect()
    assert ctypes.cast(x11hints._QUIET_HANDLER, ctypes.c_void_p).value == installed[0]
    called = x11hints._ERROR_HANDLER(installed[0])
    assert called(1, None) == 0 and seen == []  # Voxa's own connection: swallowed
    assert called(2, None) == 7 and seen == [2]  # anybody else's: their handler decides
