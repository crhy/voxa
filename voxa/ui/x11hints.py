"""Xlib calls GTK 4 no longer offers: a small window that floats above the others at a screen position and never takes the keyboard focus."""

from __future__ import annotations

import ctypes
import ctypes.util
import queue
import threading

_ERROR_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)


class _Attributes(ctypes.Structure):
    _fields_ = [
        ("background_pixmap", ctypes.c_ulong),
        ("background_pixel", ctypes.c_ulong),
        ("border_pixmap", ctypes.c_ulong),
        ("border_pixel", ctypes.c_ulong),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("cursor", ctypes.c_ulong),
    ]


def corner_position(monitor: tuple[int, int, int, int], size: tuple[int, int], margin: int = 24) -> tuple[int, int]:
    """Top-left pixel that puts a window of *size* in the top-right corner of *monitor* (x, y, width, height)."""
    x, y, width, _height = monitor
    return (max(x, x + width - size[0] - margin), y + margin)


def _load():
    # find_library needs ldconfig or a compiler, which a Flatpak runtime may not have: fall back to the soname.
    name = ctypes.util.find_library("X11") or "libX11.so.6"
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return None
    lib.XOpenDisplay.restype = ctypes.c_void_p
    lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
    lib.XChangeWindowAttributes.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    lib.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    lib.XMoveWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int]
    lib.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
    lib.XSetErrorHandler.restype = ctypes.c_void_p
    lib.XSetErrorHandler.argtypes = [ctypes.c_void_p]
    return lib


# Issue #134: one X connection for the whole process, and one worker that does the raising.
# The 500 ms focus timer (idle_mixin._sync_window_focus) asks for a raise every tick while the
# floating head is up, and on the reporter's loaded X server XOpenDisplay + XSync +
# XCloseDisplay cost 0.21-0.27 s each (barge.log's watchdog stacks): 22 of the 26 caught
# stalls are that one call, which is the grey lockup. The connection is now opened once and
# the raise happens on its own thread, so the GTK main loop never waits for X.
_DISPLAY_LOCK = threading.Lock()
_DISPLAY: tuple[object, object] | None = None
# Xlib keeps only the address of the handler: without this reference Python frees it, and the
# first X error calls freed memory and takes Voxa down.
_QUIET_HANDLER = None
_WORKER_LOCK = threading.Lock()
_RAISE_QUEUE: queue.Queue = queue.Queue()
_RAISE_WORKER: threading.Thread | None = None


def _install_error_handler(lib, display) -> None:
    """Swallow X errors on Voxa's own connection only; every other display keeps GDK's handler."""
    global _QUIET_HANDLER
    previous: list = [None]

    def on_error(failed, event):
        if failed == display or not previous[0]:
            return 0
        return previous[0](failed, event)

    _QUIET_HANDLER = _ERROR_HANDLER(on_error)
    address = lib.XSetErrorHandler(ctypes.cast(_QUIET_HANDLER, ctypes.c_void_p))
    previous[0] = _ERROR_HANDLER(address) if address else None


def _connection() -> tuple[object, object] | None:
    """The process's one X connection, opened on first use; None when there is no X11."""
    global _DISPLAY
    with _DISPLAY_LOCK:
        if _DISPLAY is None:
            lib = _load()
            if lib is None:
                return None
            display = lib.XOpenDisplay(None)
            if not display:
                return None
            _install_error_handler(lib, display)
            _DISPLAY = (lib, display)
        return _DISPLAY


def _with_display(action) -> bool:
    """Run action(lib, display) on the shared connection; X errors are swallowed, never fatal."""
    conn = _connection()
    if conn is None:
        return False
    lib, display = conn
    try:
        with _DISPLAY_LOCK:  # one Display, two threads: Xlib is not thread-safe per connection
            action(lib, display)
            lib.XSync(display, 0)
    except Exception:
        return False
    return True


def _raise_worker() -> None:
    while True:
        xid, x, y = _RAISE_QUEUE.get()

        def action(lib, display, xid=xid, x=x, y=y):
            lib.XMoveWindow(display, xid, int(x), int(y))
            lib.XRaiseWindow(display, xid)

        _with_display(action)


def _raise_worker_started() -> None:
    global _RAISE_WORKER
    with _WORKER_LOCK:
        if _RAISE_WORKER is None:
            _RAISE_WORKER = threading.Thread(target=_raise_worker, name="voxa-x11-raise", daemon=True)
            _RAISE_WORKER.start()


def _raise_pending() -> int:
    """How many raises the worker has not taken yet (a test hook, and the backlog's size)."""
    return _RAISE_QUEUE.qsize()


def detach_from_window_manager(xid: int, x: int, y: int) -> bool:
    """Call after realize, BEFORE the window is shown.

    Marks the window override-redirect (as menus and tooltips are): the window manager gives it no frame, no
    taskbar entry and, above all, never the keyboard focus. Also puts it at (x, y).
    """

    def action(lib, display):
        attributes = _Attributes()
        attributes.override_redirect = 1
        lib.XChangeWindowAttributes(display, xid, 1 << 9, ctypes.byref(attributes))  # CWOverrideRedirect
        lib.XMoveWindow(display, xid, int(x), int(y))

    return _with_display(action)


def raise_at(xid: int, x: int, y: int) -> bool:
    """Call while the window is shown: back on top of every window and back at (x, y).

    Queued to the raise worker (#134): the focus timer asks every 500 ms and the X round trip
    must not run on the GTK main thread.
    """
    _raise_worker_started()
    _RAISE_QUEUE.put((xid, int(x), int(y)))
    return True
