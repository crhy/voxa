"""vd03c: the suite must never write rhY's real ~/factbase.

Building a MainWindow starts the factbase-startup daemon thread (voxa/window.py calls
factsdb.start_factbase()); that thread reads os.environ after the window tests' HOME/XDG
monkeypatch has been undone, and during vd03b's run it wrote ~/factbase/.voxa-facts-done-ingested
and opened facts.db under the real HOME. conftest pins FACTBASE_DIR and the XDG dirs for the
whole session; this test builds a window the way the window tests do, gives the thread a real
chance to read the restored HOME, and asserts the two real factbase files are untouched.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.window import MainWindow  # noqa: E402

# The task's own words: these two real files must not move, whatever a window build does.
REAL_FACTBASE = Path("/home/rhy/factbase")
WATCHED = (
    REAL_FACTBASE / ".voxa-facts-done-ingested",
    REAL_FACTBASE / "facts.db",
)


def _pump(iterations: int = 150) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


def _snapshot(path: Path) -> tuple:
    """Existence plus mtime and size: any write, rewrite or removal shows here."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (False, None, None)
    return (True, stat.st_mtime_ns, stat.st_size)


@pytest.fixture(scope="module")
def application():
    app = Adw.Application(application_id="io.github.crhy.voxa.norealhomewrites")
    app.register(None)
    return app


def test_building_a_window_never_writes_the_real_factbase(application, tmp_path, monkeypatch) -> None:
    before = {path: _snapshot(path) for path in WATCHED}

    # Build the window exactly the way the window tests do (tests/test_window_shell.py).
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
    ):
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
    win = MainWindow(application)
    win.present()
    _pump()

    # The window fixture ends by undoing HOME and XDG while its daemon threads are still
    # alive, so the factbase thread may read this run's HOME next. Give it that chance:
    # undo the patch and wait longer than the thread's start-up pass needs.
    monkeypatch.undo()
    _pump(50)
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        _pump(25)
        time.sleep(0.25)

    win._closing = True
    win.destroy()
    _pump(20)

    for path, was in before.items():
        assert _snapshot(path) == was, f"{path} changed while a window was built"
