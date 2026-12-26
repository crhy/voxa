"""Task vdict11 (#185, #188): the gate's faked tests.

The field failure was an update that installed 0.40.24 while the host's
0.24.0 kept serving, so nothing here may touch the network, a shell or GTK:
the served version comes from a probe fake, the installers and the restart
are recording callables, and the verdict is always the version the server
in use answers with — never an exit code.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from voxa import installer, ollama_update
from voxa.config import Settings


def _no_sleep(_seconds: float) -> None:
    pass


def _never_install(**_kwargs) -> int:
    raise AssertionError("the private binary is there; nothing may be installed")


def test_the_field_failure_is_the_choose_state_not_a_success() -> None:
    """Gate 1: host ollama on PATH + server reporting 0.24 + private 0.40
    installed gives the "too old, choose" state — the state, never success."""
    state = ollama_update.update_state("0.24.0", host_on_path=True, pinned_binary=False)
    assert state == ollama_update.STATE_CHOOSE
    # The same facts with a new-enough server, a private pin, or no host
    # program to shadow, are the other states — never the choose state.
    assert (
        ollama_update.update_state("0.40.24", host_on_path=True, pinned_binary=False)
        == ollama_update.STATE_UP_TO_DATE
    )
    assert ollama_update.update_state("0.24.0", host_on_path=True, pinned_binary=True) == ollama_update.STATE_UPDATE_OWN
    assert ollama_update.update_state("0.24.0", host_on_path=False, pinned_binary=False) == ollama_update.STATE_UPDATE_OWN
    assert ollama_update.update_state("", host_on_path=True, pinned_binary=False) == ollama_update.STATE_NO_SERVER


def test_choice_b_moves_voxa_to_her_own_ollama_on_its_own_port(tmp_path: Path) -> None:
    """Gate 2: choice (b) gives ollama_url on the managed port with the
    server started from the private binary — the pin is written before the
    restart, so the server that comes up is the one the update installed."""
    private = tmp_path / "ollama" / "bin" / "ollama"
    private.parent.mkdir(parents=True)
    private.write_bytes(b"#!/bin/sh\n")
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434")
    started: list[str] = []

    def restart() -> None:
        # The manager resolves the program through the pin at start time;
        # recording it here proves the switch landed before the restart.
        started.append(settings.managed_ollama_binary)

    ok, served = ollama_update.run_choice_b(
        settings=settings,
        private_binary=private,
        install_release=_never_install,
        save_settings=lambda: None,
        restart_server=restart,
        probe=lambda: "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True and served == "0.40.24"
    assert settings.ollama_url == ollama_update.MANAGED_OLLAMA_URL
    assert settings.ollama_url != "http://127.0.0.1:11434"
    assert settings.managed_ollama_binary == str(private)
    assert started == [str(private)]


def test_choice_b_installs_the_private_copy_only_when_it_is_missing(tmp_path: Path) -> None:
    """Never silently install a copy that will not be used — and never
    reinstall one that is already there."""
    private = tmp_path / "ollama" / "bin" / "ollama"  # deliberately not created
    installs: list[str] = []

    def fake_release(*, on_output: object, cancel_event: object, **_kwargs) -> int:
        installs.append("release")
        private.parent.mkdir(parents=True, exist_ok=True)
        private.write_bytes(b"#!/bin/sh\n")
        return 0

    settings = Settings(ai_backend="ollama")
    ok, _served = ollama_update.run_choice_b(
        settings=settings,
        private_binary=private,
        install_release=fake_release,
        save_settings=lambda: None,
        restart_server=lambda: None,
        probe=lambda: "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True
    assert installs == ["release"]
    assert settings.managed_ollama_binary == str(private)


def test_a_cancelled_update_never_reports_success() -> None:
    cancel_event = threading.Event()
    cancel_event.set()
    ok, served = ollama_update.verify_update(
        lambda: "0.40.24",  # even a new server does not make a cancelled run a success
        cancel_event=cancel_event,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is False and served == ""


def test_the_release_path_restarts_before_it_checks_and_checks_before_it_shares() -> None:
    """The install button's own path under the new contract: the restart is
    announced, then the re-check decides — an exit code alone is never it."""
    events: list[str] = []
    ok, served = ollama_update.run_release_update(
        install_release=lambda **_kwargs: (events.append("install"), 0)[1],
        restart_server=lambda: events.append("restart"),
        probe=lambda: events.append("probe") or "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda line: events.append(line),
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True and served == "0.40.24"
    assert events[0] == "install"
    assert "Restarting Ollama…" in events
    assert events.index("restart") < events.index("probe")


def _children(widget) -> list:
    found = []
    if hasattr(widget, "get_content"):
        try:
            content = widget.get_content()
        except (TypeError, AttributeError):
            content = None
        if content is not None:
            found.append(content)
    elif hasattr(widget, "get_child"):
        try:
            child = widget.get_child()
        except (TypeError, AttributeError):
            child = None
        if child is not None:
            found.append(child)
    if hasattr(widget, "get_first_child"):
        child = widget.get_first_child()
        while child is not None:
            found.append(child)
            child = child.get_next_sibling()
    return found


def _walk(widget) -> list:
    widgets = []
    stack = [widget]
    while stack:
        current = stack.pop()
        widgets.append(current)
        stack.extend(_children(current))
    return widgets


def test_choose_dialog_offers_only_voxa_own_ollama_and_a_copyable_manual_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")
    Adw.init()

    from voxa import preferences_mixin

    copied: list[str] = []
    monkeypatch.setattr(preferences_mixin.clipboard, "write_text", lambda text: copied.append(text))

    class Generation:
        def is_current(self, generation: int) -> bool:
            return True

    class FakePrefs(preferences_mixin.PreferencesMixin):
        def __init__(self) -> None:
            self._installing = False
            self._install_generation = Generation()
            self.picked: list[str] = []

        def _start_ollama_update_flow(self, choice: str, generation: int) -> None:
            self.picked.append(choice)

    captured: list[Adw.Dialog] = []
    monkeypatch.setattr(
        Adw.Dialog, "present", lambda dialog, parent=None: captured.append(dialog)
    )
    monkeypatch.setattr(Adw.Dialog, "close", lambda dialog: None)

    prefs = FakePrefs()
    prefs._on_choose_ollama_update(type("OldDialog", (), {"close": lambda self: None})(), "0.24.0", 1)
    assert captured, "the too-old dialog did not open"
    dialog = captured[0]
    widgets = _walk(dialog)

    buttons = [
        widget
        for widget in widgets
        if isinstance(widget, Gtk.Button) and widget.get_label()
    ]
    button_labels = sorted({button.get_label() for button in buttons})
    assert button_labels == ["Cancel", "Copy", "Use Voxa's own Ollama"]
    assert not any("Update the system Ollama" in label for label in button_labels)

    labels = [widget.get_label() for widget in widgets if isinstance(widget, Gtk.Label)]
    assert any("0.24.0" in label and "too old" in label and "Nothing in the system Ollama changes" in label for label in labels)
    assert any("ollama.com/download" in label and "terminal" in label and "copy this line" in label for label in labels)

    text_views = [widget for widget in widgets if isinstance(widget, Gtk.TextView)]
    assert text_views
    for line_view in text_views:
        assert line_view.get_editable() is False
        buffer = line_view.get_buffer()
        line = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()
        assert "curl" in line and "ollama.com/download" in line and "sudo tar" in line
        assert "--zstd" in line
        assert f"ollama-linux-{installer.host_arch()}.tar.zst" in line
        assert "| sh" not in line

    copy_button = next(button for button in buttons if button.get_label() == "Copy")
    copy_button.emit("clicked")
    assert copied == [line]

    own_button = next(button for button in buttons if button.get_label() == "Use Voxa's own Ollama")
    own_button.emit("clicked")
    assert prefs.picked == ["b"]


def test_choose_dialog_manual_line_is_mapped_one_line_high_and_uses_arm64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, GLib, Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")
    Adw.init()

    from voxa import preferences_mixin
    monkeypatch.setattr(preferences_mixin, "host_arch", lambda: "arm64")

    class Generation:
        def is_current(self, generation: int) -> bool:
            return True

    class FakePrefs(preferences_mixin.PreferencesMixin):
        def __init__(self) -> None:
            self._installing = False
            self._install_generation = Generation()

        def _start_ollama_update_flow(self, choice: str, generation: int) -> None:
            raise AssertionError("no update flow should start here")

    captured: list[Adw.Dialog] = []
    original_present = Adw.Dialog.present

    def capture_and_present(dialog, parent=None) -> None:
        captured.append(dialog)
        original_present(dialog, None)

    monkeypatch.setattr(Adw.Dialog, "present", capture_and_present)

    prefs = FakePrefs()
    prefs._on_choose_ollama_update(
        type("OldDialog", (), {"close": lambda self: None})(), "0.24.0", 1
    )
    assert captured, "the too-old dialog did not open"
    dialog = captured[0]

    context = GLib.MainContext.default()
    for _ in range(12):
        while context.pending():
            context.dispatch()
        time.sleep(0.02)

    widgets = list({id(widget): widget for widget in _walk(dialog)}.values())
    line_views = [widget for widget in widgets if isinstance(widget, Gtk.TextView)]
    assert len(line_views) == 1
    line_view = line_views[0]
    buffer = line_view.get_buffer()
    line = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()
    assert "--zstd" in line
    assert "ollama-linux-arm64.tar.zst" in line
    assert "sudo tar --zstd -x -f - -C /usr" in line

    assert line_view.get_mapped()
    assert line_view.get_width() > 0
    assert line_view.get_height() >= 20

    copy_buttons = [
        widget
        for widget in widgets
        if isinstance(widget, Gtk.Button) and widget.get_label() == "Copy"
    ]
    assert len(copy_buttons) == 1
    copy_button = copy_buttons[0]
    assert copy_button.get_mapped()
    assert copy_button.get_width() > 0 and copy_button.get_height() > 0

    dialog.close()


def test_download_progress_words_show_megabytes_and_keep_the_percent() -> None:
    from voxa import preferences_mixin

    text, fraction = preferences_mixin._download_progress_words(420_000_000, 1_757_000_000)
    assert text == "Downloading, 420 of 1757 MB (23%)"
    assert fraction == 420_000_000 / 1_757_000_000

    text, fraction = preferences_mixin._download_progress_words(420_000_000, None)
    assert text == "Downloading, 420 MB"
    assert fraction is None


def test_progress_timer_pulses_while_waiting_and_is_removed_with_the_dialog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, GLib, Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")
    Adw.init()

    from voxa import preferences_mixin

    class FakePrefs(preferences_mixin.PreferencesMixin):
        def __init__(self) -> None:
            self._install_cancel = None

    scheduled: list[tuple[int, object]] = []
    removed: list[int] = []

    def fake_timeout_add(milliseconds: int, callback) -> int:
        scheduled.append((milliseconds, callback))
        return 77

    monkeypatch.setattr(GLib, "timeout_add", fake_timeout_add)
    monkeypatch.setattr(GLib, "source_remove", lambda source_id: removed.append(source_id))

    captured: list[Adw.Dialog] = []
    original_present = Adw.Dialog.present

    def capture_and_present(dialog, parent=None) -> None:
        captured.append(dialog)
        original_present(dialog, None)

    monkeypatch.setattr(Adw.Dialog, "present", capture_and_present)

    prefs = FakePrefs()
    dialog, _append_log, cancel_event, show_progress = prefs._ollama_progress_dialog("Working")

    assert len(scheduled) == 1
    milliseconds, tick = scheduled[0]
    assert milliseconds == 150
    assert tick() is True

    show_progress("Unpacking")
    dialog.close()
    assert captured
    assert cancel_event.is_set()
    assert removed == [77]