"""Tests must never reach the real sound server.

A test run that started the real window once loaded an echo-cancel device into the developer's PulseAudio and
switched the default audio output. Pointing PULSE_SERVER at nothing makes every pactl/parec call fail harmlessly.
"""

import atexit
import os
import shutil
import tempfile

import pytest

os.environ["PULSE_SERVER"] = "unix:/nonexistent-voxa-tests"
os.environ["VOXA_NO_WELCOME"] = "1"
# GTK's software renderer: under xvfb the GPU renderer took several GB outside the test process and grew through
# the suite (on top of a local AI server's locked memory this locked up the PC on 2026-10-23), then crashed in
# window creation after a reboot. With cairo the whole suite uses about 1 GB and runs in 75 s instead of 2-4 min.
os.environ["GSK_RENDERER"] = "cairo"

# vrel20 (crhy/voxa#182): a session-wide hermetic home. HOME and the XDG base directories are
# redirected to a throwaway dir so that no test - and no thread a window build starts - can read
# or write the developer's real ~/.config, ~/.local/share or ~/factbase (the vd03b/vd03c incidents).
# This is set at import time, before pytest imports the test modules, on purpose: a module that
# captures a path at import time (voxa.ui.avatars.AVATAR_DIRECTORY) then sees the redirected dir and
# stays consistent with the same resolver at call time - the divergence that broke vd03c. Tests that
# must resolve the developer's real paths ask for the ``real_home_dirs`` opt-out fixture below.
_REAL_HOME = os.environ.get("HOME")
_REAL_XDG_BASE_DIRS = tuple(
    (name, os.environ.get(name))
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")
)
_TEST_HOME = tempfile.mkdtemp(prefix="voxa-tests-home-")
atexit.register(shutil.rmtree, _TEST_HOME, ignore_errors=True)
os.environ["HOME"] = _TEST_HOME
os.environ["XDG_DATA_HOME"] = os.path.join(_TEST_HOME, "data")
os.environ["XDG_CONFIG_HOME"] = os.path.join(_TEST_HOME, "config")
os.environ["XDG_CACHE_HOME"] = os.path.join(_TEST_HOME, "cache")
os.environ["XDG_STATE_HOME"] = os.path.join(_TEST_HOME, "state")


@pytest.fixture
def real_home_dirs(monkeypatch):
    """Opt out of the session-wide hermetic home for one test (crhy/voxa#182).

    Restores the HOME and XDG base directories that were in place before the conftest redirected
    them, so a test that must resolve the developer's real paths (the vd03c incident showed how a
    global redirect surprises a test that resolves XDG paths itself) gets the real ones back. The
    redirect returns afterwards: monkeypatch unwinds at the end of the test.
    """
    if _REAL_HOME is not None:
        monkeypatch.setenv("HOME", _REAL_HOME)
    for name, value in _REAL_XDG_BASE_DIRS:
        if value is not None:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture(autouse=True, scope="session")
def _factbase_is_never_the_real_one(tmp_path_factory):
    """No test may read or write the developer's own ~/factbase (task vd03d).

    factsdb.default_dirs() falls back to ~/factbase unless FACTBASE_DIR is set, and a built window's
    start-up thread (voxa/window.py calls factsdb.start_factbase) still runs after the window test's
    own HOME redirect unwinds: the vd03b run wrote .voxa-facts-done-ingested next to the real
    ~/factbase/facts.db at 15:13. A session-wide FACTBASE_DIR holds the start-up thread even when a
    test's HOME redirect is already undone. The XDG base dirs are redirected too, but at conftest
    import time (vrel20), before pytest imports the test modules: vd03c set them from a session
    fixture, which runs after collection, so a module that captured a path at import time
    (voxa.ui.avatars.AVATAR_DIRECTORY) diverged from the same resolver at call time and broke two
    tests (test_ui_assistant_view artwork, test_ui_avatars registry paths). Import-time redirection
    keeps the two consistent.
    """
    factbase = tmp_path_factory.mktemp("factbase")
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("FACTBASE_DIR", str(factbase))
        yield


@pytest.fixture(autouse=True)
def _host_environment(monkeypatch):
    """Keep command assertions independent of whether pytest itself runs in Flatpak."""
    import voxa.agent.host as host
    import voxa.agent.jsruntime as jsruntime
    import voxa.agent.tools.typing as typing
    import voxa.apps as apps
    import voxa.documents as documents
    import voxa.mail as mail

    monkeypatch.delenv("FLATPAK_ID", raising=False)
    for module in (host, jsruntime, typing, apps, documents, mail):
        monkeypatch.setattr(module, "IN_FLATPAK", False)


@pytest.fixture(autouse=True)
def _no_real_nvidia_driver(monkeypatch):
    """The developer's own card never answers for a test's fake one."""
    from voxa import nvml

    def no_driver():
        raise OSError("no NVIDIA driver in tests")

    monkeypatch.setattr(nvml, "_load", no_driver)


@pytest.fixture(autouse=True)
def _no_playback_delay(monkeypatch):
    """Stations and channels start at once in tests instead of after her spoken confirmation."""
    import voxa.agent.player as player

    monkeypatch.setattr(player, "START_DELAY_SECONDS", 0.0)


@pytest.fixture(autouse=True)
def _no_real_desktop_control(monkeypatch):
    """No test may touch the desktop's accessibility or send real input to the screen.

    A test that reached the real a11y bus would switch the developer's desktop accessibility on and could leave it
    there; a real screenshot or click would drive the desktop behind rhY's back. Both layers take their D-Bus client,
    screenshot, OCR, window lookup and input sink from module attributes, so every test gets harmless ones.
    """
    import subprocess

    from voxa.agent import a11y_scope, ui, visual_control

    class DeadBus:
        def is_enabled(self):
            return False

        def set_enabled(self, value):
            return False

    class RefusedSink:
        def click(self, x, y):
            return False

        def type_text(self, text):
            return False

    monkeypatch.setattr(a11y_scope, "GdbusBus", DeadBus)
    monkeypatch.setattr(ui, "a11y_bus", DeadBus())
    monkeypatch.setattr(visual_control, "capture_screen", lambda: "")
    monkeypatch.setattr(visual_control, "ocr_words", lambda path: [])
    monkeypatch.setattr(visual_control, "window_region", lambda app, runner=subprocess.run: None)
    monkeypatch.setattr(visual_control, "XTestSink", lambda: RefusedSink())


@pytest.fixture(autouse=True)
def _no_real_media_player(monkeypatch):
    """A player that happens to be running on the developer's desktop must not steer a test."""
    import sys

    window = sys.modules.get("voxa.window")
    if window is not None and hasattr(window, "active_player"):
        monkeypatch.setattr(window, "active_player", lambda: None)


@pytest.fixture(autouse=True)
def _hermetic_state_dir(monkeypatch, tmp_path):
    """Never read or write the developer's own state dir.

    The window's coaching state (suggestions.json) and the default action log live
    under XDG_STATE_HOME, which this shell may point somewhere real: a run that
    offered a coaching suggestion used to leave the next run convinced it had
    already been offered twice.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def _echo_path_is_free_between_tests():
    """Every test leaves the echo-path claim to the next one (issue #157, vrel4b).

    The DTLN stage is built on a ``voxa-dtln-build`` thread and claims the single echo
    path in ``voxa.anc`` when it publishes. A test that leaves a live owner behind makes
    every later claim raise "already owns the echo path" - that is how the whole window
    suite turned red after vrel4. Wait for any builder thread still in flight, then hold
    every test to a free path; release whatever is left so one leak does not cascade.
    """
    import threading
    import time

    from voxa import anc

    yield
    deadline = time.monotonic() + 10.0
    for thread in threading.enumerate():
        if thread.name.startswith("voxa-dtln-build") and thread is not threading.current_thread():
            thread.join(max(0.0, deadline - time.monotonic()))
    owner = anc.aec_owner()
    try:
        assert owner is None, f"the test left an echo-path owner behind: {owner!r}"
    finally:
        if owner is not None:
            anc.release_aec_owner(owner)


# Every attribute MainWindow wires on a tool module when it is built, and those that tests assign to directly.
_WINDOW_HOOKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("voxa.agent.tools.windows", ("ON_LOCK", "QUIT", "ON_CHARACTER", "_run")),
    ("voxa.agent.tools.appstore", ("ui", "spawn", "search", "_run", "_sleep", "_clock")),
    ("voxa.agent.tools.textedit", ("ask_model", "read_clipboard", "write_clipboard")),
    ("voxa.agent.tools.browser", ("ask_model",)),
    ("voxa.agent.tools.media", ("get_my_channel", "set_my_channel")),
    ("voxa.agent.tools.github", ("set_owner",)),
    ("voxa.agent.ui", ("say",)),
    ("voxa.agent.tools.contacts", ("get_contacts", "save_contacts")),
    ("voxa.agent.tools.translate", ("ask_model", "speak_in")),
    ("voxa.agent.tools.events", ("ask_model",)),
    ("voxa.agent.tools.convosummary", ("ask_model", "get_history")),
    ("voxa.agent.tools.meeting_notes", ("ask_model",)),
    ("voxa.agent.tools.projectsteps", ("ask_model",)),
    ("voxa.agent.tools.interpreter", ("ask_model", "speak_in")),
    ("voxa.agent.tools.profile", ("get_profile", "save_profile")),
    ("voxa.agent.tools.trips", ("ask_model",)),
    ("voxa.agent.tools.extract", ("ask_model",)),
    ("voxa.agent.tools.rebook", ("ask_model",)),
    ("voxa.agent.tools.slides", ("ask_model",)),
    ("voxa.agent.tools.briefing", ("get_location",)),
    ("voxa.agent.tools.anc", ("get_echo_mode", "set_echo_mode")),
    ("voxa.agent.tools.transcribe_file", ("transcriber", "on_progress")),
    ("voxa.agent.tools.typing", ("LAST_REPLY", "LAST_DICTATED")),
    ("voxa.agent.tools.talking", ("get_rate", "set_rate", "before")),
)


@pytest.fixture(autouse=True)
def _window_hooks_are_restored():
    """A test that builds a MainWindow hands its own lambdas to the tool modules.

    Those are module globals, so they outlived the test: a later test that asked
    whether the clipboard hook is installed found the dead window's lambda and
    answered about a window that no longer existed.  Put the old values back.
    """
    import sys

    saved = []
    for name, attrs in _WINDOW_HOOKS:
        module = sys.modules.get(name)
        if module is None:
            continue
        for attr in attrs:
            saved.append((module, attr, getattr(module, attr, None)))
    yield
    for module, attr, value in reversed(saved):
        setattr(module, attr, value)


@pytest.fixture(autouse=True)
def _hearing_threads_end():
    """A test window is destroyed without the normal closing, so its hearing thread would run until the last test."""
    import threading

    yield
    for thread in threading.enumerate():
        if thread.name == "voxa-hearing" and (drain := getattr(thread, "_target", None)) is not None:
            drain.__self__.stop(join=False)


def make_test_application(application_id: str):
    """A registered Adw.Application for a test window, owning no bus name (vx26).

    The window tests build a real MainWindow, which needs a registered Adw.Application.
    With the default flags register() claims the application id as a well-known name on
    the session bus: when two pytest runs overlapped (a task's own run plus the fleet
    gate) the second register() blocked for 25 s on the name the first run owned
    ("Timeout was reached (24)"), the app stayed unregistered and every window built on
    it segfaulted in Gtk.__init__. NON_UNIQUE keeps register() local - no bus name is
    claimed and no activation is attempted - so overlapping runs never wait on each
    other. The product's own application (voxa/application.py) keeps its real id and
    flags; only the tests build theirs through this helper.
    """
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gio

    app = Adw.Application(application_id=application_id, flags=Gio.ApplicationFlags.NON_UNIQUE)
    app.register(None)
    return app
