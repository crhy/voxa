from __future__ import annotations

from .theme import release_forced_theme

release_forced_theme()  # a forced GTK_THEME strips libadwaita's stylesheet; see voxa/theme.py

import gi  # noqa: E402

gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gio, GLib, Gtk  # noqa: E402

from . import APP_ID, APP_NAME, APP_VERSION, LICENSE_SUMMARY, p2p  # noqa: E402
from .watchdog import start_watchdog  # noqa: E402


class VoxaApplication(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        # Issue #146 (task vfix11br): GTK4 keys X11 WM_CLASS from the program
        # name, and the Flatpak launches through voxa.py, so the running window
        # carried WM_CLASS "voxa.py" while the .desktop groups by StartupWMClass
        # = the app id - the brisk menu never showed Voxa's icon for the live
        # window. Measured 2026-12-19: set_prgname(app id) is what the window's
        # WM_CLASS takes, so the launcher and the window finally match.
        GLib.set_prgname(APP_ID)
        self.window = None
        self._watchdog = None
        quit_action = Gio.SimpleAction.new("quit", None)
        quit_action.connect("activate", lambda *_: self.quit())
        self.add_action(quit_action)
        self.set_accels_for_action("app.quit", ["<Control>q"])
        # Scripted lines, for example the Spaced Welcome recordings:
        #   gapplication action io.github.crhy.voxa read-file "'/home/me/intro.txt'"
        read_file_action = Gio.SimpleAction.new("read-file", GLib.VariantType.new("s"))
        read_file_action.connect("activate", lambda _action, value: self._read_file(value.get_string()))
        self.add_action(read_file_action)

        # Scripted listening for live tests (issue #130) - exactly what pressing Active and
        # turning it off do, checks included, and listening.json records what really happened:
        #   gapplication action io.github.crhy.voxa start-listening
        #   gapplication action io.github.crhy.voxa stop-listening
        start_listening_action = Gio.SimpleAction.new("start-listening", None)
        start_listening_action.connect("activate", lambda *_: self._scripted_listening(True))
        self.add_action(start_listening_action)
        stop_listening_action = Gio.SimpleAction.new("stop-listening", None)
        stop_listening_action.connect("activate", lambda *_: self._scripted_listening(False))
        self.add_action(stop_listening_action)

        about_action = Gio.SimpleAction.new("about", None)
        about_action.connect("activate", self._show_about)
        self.add_action(about_action)

    def _read_file(self, path: str) -> None:
        if self.window is None:
            self.activate()
        window = self.window
        if window is not None:
            window.read_text_file_aloud(path)

    def _scripted_listening(self, start: bool) -> None:
        if self.window is None:
            self.activate()
        window = self.window
        if window is None:
            return
        if start:
            window.scripted_start_listening()
        else:
            window.scripted_stop_listening()

    def do_activate(self) -> None:
        if self.window is None:
            # Late: the window drags in the whole GTK stack; the app's actions work without it,
            # and a scripted `start-listening` activates the app (this builds the window) first.
            from .window import MainWindow

            self.window = MainWindow(self)
        self.window.present()
        if self._watchdog is None:
            # Watch for the main thread blocking long enough to grey the window out
            # (issue #134), but not during the one-time construction above: wait
            # until the loop is idle. start_watchdog() is a no-op off a desktop.
            GLib.timeout_add_seconds(2, self._arm_watchdog)

    def _arm_watchdog(self) -> bool:
        self._watchdog = start_watchdog()
        return False

    def do_shutdown(self) -> None:
        # However Voxa ends, a face server it started must not be left holding the graphics card.
        if self._watchdog is not None:
            try:
                self._watchdog.stop()
            except Exception:  # noqa: BLE001 - never block quitting
                pass
        window = self.window
        if window is not None:
            try:
                client = getattr(window, "_live_client", None)
                if client is not None and getattr(window, "_face_server_started", False):
                    window._face_server_started = False
                    client.shutdown_server()  # in this thread: the process is about to exit
            except Exception:  # noqa: BLE001 - never block quitting
                pass
            try:
                echo = getattr(window, "_echo", None)
                if echo is not None:
                    echo.disable()
            except Exception:  # noqa: BLE001 - never block quitting
                pass
            try:
                # Quitting while listening must not leave the state file saying "active" (#130).
                window._write_listening_state(False, "Voxa closed")
            except Exception:  # noqa: BLE001 - never block quitting
                pass
        try:
            # Task vd02b: the model this machine fetched stays seeded only while
            # Voxa runs; quitting must not leave an orphan aria2c behind.
            p2p.stop_seeding()
        except Exception:  # noqa: BLE001 - never block quitting
            pass
        Adw.Application.do_shutdown(self)

    def _show_about(self, *_args) -> None:
        about = Adw.AboutDialog(
            application_name=APP_NAME,
            application_icon=APP_ID,
            developer_name="crhy",
            version=APP_VERSION,
            website="https://voxaai.me",
            issue_url="https://github.com/crhy/voxa/issues",
            license_type=Gtk.License.CUSTOM,
            license=LICENSE_SUMMARY,
            comments="Your personal voice assistant: hands-free dictation, local AI answers, and natural speech.",
        )
        about.add_credit_section("Built with", ["GTK 4", "libadwaita", "Faster Whisper", "GStreamer", "Ollama", "Edge TTS", "eSpeak NG"])
        about.present(self.window)
