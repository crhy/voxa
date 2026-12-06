"""Task vd03d: building the window must never touch rhY's real ~/factbase.

vd03b's run wrote .voxa-facts-done-ingested next to the real ~/factbase/facts.db: the window's
startup thread (voxa/window.py -> factsdb.start_factbase) reaches the developer's home whenever
FACTBASE_DIR is unset, and it outlives the HOME redirect the window tests install (it runs on
after the test's monkeypatch has unwound and HOME is real again). The session fixture in
tests/conftest.py holds FACTBASE_DIR over that window, pointing at a throwaway dir for the whole
run; this test builds the window the way the window tests do and proves the real fact base
comes out untouched.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

gi = pytest.importorskip("gi")

from conftest import make_test_application  # noqa: E402
from gi.repository import Gdk, GLib, Gtk  # noqa: E402

from voxa.ui import styles as ui_styles  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

WATCHED = (".voxa-facts-done-ingested", "facts.db")


def _snapshot() -> dict[str, tuple[bool, float | None]]:
    state = {}
    for name in WATCHED:
        path = Path.home() / "factbase" / name
        exists = path.is_file()
        state[name] = (exists, path.stat().st_mtime_ns if exists else None)
    return state


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


@pytest.fixture()
def window(tmp_path, monkeypatch):
    """The window the window tests build (test_window_shell.py), stubs and all."""
    app = make_test_application("io.github.crhy.voxa.norealhometest")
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
    css_before = ui_styles._provider
    win = MainWindow(app)
    win.present()
    _pump()
    yield win
    win._closing = True
    win.destroy()
    _pump(20)
    # The build installed the app stylesheet on the display once per process (voxa/ui/styles.py,
    # window.py:645); this file runs before the UI tests in the suite, and VOXA_CSS lifts the
    # assistant's artwork budget past the 400 px test_artwork measures (measured 368 -> 409).
    # Undo exactly what this build changed, leaving the styles a pre-existing window build installed.
    if css_before is None and ui_styles._provider is not None:
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.remove_provider_for_display(display, ui_styles._provider)
        ui_styles._provider = None


def test_building_the_window_leaves_the_real_factbase_untouched(window) -> None:
    assert os.environ.get("FACTBASE_DIR"), "the conftest fixture must point FACTBASE_DIR at a throwaway dir"
    before = _snapshot()
    # the start-up thread may still be running when the window test's HOME redirect unwinds;
    # let it reach the (real) home before asserting the real fact base is untouched.
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        _pump(20)
        time.sleep(0.2)
        if not any(t.name == "factbase-startup" for t in threading.enumerate()):
            break
    _pump(20)
    assert _snapshot() == before
