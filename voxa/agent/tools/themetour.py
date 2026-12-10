"""A paced tour of every installed Spaced Linux theme (vdemo02, audit A08).

The tour discovers the catalog at runtime from ``/usr/share/spaced-themes/themes.json``, walks it
by stable theme id, and applies each theme through the same parts ``change_theme`` uses plus the
real Spaced switcher (``/usr/local/bin/spaced-switch-theme``). Every switch is serialized and
observed: the tour only says a theme was switched to once the switcher has exited cleanly and the
GTK theme key confirms it. A launch failure, a missing catalog, a switch that does not settle in
time, or a partial failure is reported as a failure, never as success.

Controls: ``list``, ``current``, ``start``, ``next``, ``previous``, ``pause``, ``resume``,
``stop`` and ``restore``. ``start`` records a snapshot of the starting theme and its layout
settings; ``stop`` and ``restore`` put that snapshot back.

Conflict policy (documented, deliberate): the tour never overwrites a theme the user changed
themselves after the snapshot. When the desktop theme no longer matches what the tour last
applied, the tour stops itself and says so instead of switching, and ``restore`` leaves the
user's own choice alone.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from collections.abc import Callable

from voxa import simulation
from voxa.agent.host import host_command
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.tools.desktoptheme import (
    _SPACED_ONLY,
    load_catalog,
    metatheme_commands,
    theme_metatheme,
)

log = logging.getLogger("voxa.agent.tools.themetour")

SWITCHER = "/usr/local/bin/spaced-switch-theme"
# How long one switch may take before the tour stops claiming it finished (the switcher does
# panel, dock and Flatpak export work that can outlast a quick command).
SETTLE_SECONDS = 30.0
# 0 = the user paces the tour with next/previous; a positive dwell advances it by itself.
DEFAULT_DWELL = 0.0

# Set by the window so the timed tour's narration is actually heard (dispatched to the GTK
# main loop there). None in tests and headless runs: narration is then only logged.
SPEAK: Callable[[str], None] | None = None

# Short per-theme lines, sourced from the Spaced docs (docs/MATE-theming.md, docs/matepanel.md),
# the switcher's own comments and the filming script's captions. Descriptive only: which themes
# the tour visits, and in what order, always comes from the runtime catalog - never from this map.
_NARRATION = {
    "linux-dark": "Spaced Linux Dark — the default look of the desktop.",
    "linux-light": "Spaced Linux Light — the bright counterpart.",
    "macos": "Mac OS X — the panel moves to the top and Cairo Dock takes the bottom.",
    "win311": "Windows 3.11 — the earliest look in the catalog.",
    "winxp": "Windows XP — nostalgic, still fast.",
    "win7": "Windows 7 Light — the Aero glass look.",
    "win7-aero-dark": "Windows 7 Dark — Aero glass, dark.",
    "ubuntu": "Ubuntu — the panel runs down the left side.",
    "mint": "Linux Mint — the Mint look on MATE.",
    "win11-light": "Windows 11 Light — the modern look.",
    "win11-dark": "Windows 11 Dark — the modern look, dark.",
    "geoworks": "GeoWorks — a retro graphical environment.",
    "android": "Android — the panel moves to the top and Cairo Dock takes the bottom.",
    "hyprland": "Hyprland — a theme preset, not a Wayland session.",
}

_PANEL_BOTTOM = "org.mate.panel.toplevel:/org/mate/panel/toplevels/bottom/"
_PANEL_TOP = "org.mate.panel.toplevel:/org/mate/panel/toplevels/top/"

# What a snapshot records: the starting theme plus the layout settings the switcher touches, so
# an explicit restore can put the desktop back even when the starting theme is not in the catalog.
_SNAPSHOT_KEYS = (
    ("gtk-theme", "org.mate.interface", "gtk-theme"),
    ("icon-theme", "org.mate.interface", "icon-theme"),
    ("marco-theme", "org.mate.Marco.general", "theme"),
    ("cursor-theme", "org.mate.peripherals-mouse", "cursor-theme"),
    ("panel-layout", "org.mate.panel", "default-layout"),
    ("wallpaper", "org.mate.background", "picture-filename"),
    ("wallpaper-options", "org.mate.background", "picture-options"),
    ("bottom-orientation", _PANEL_BOTTOM, "orientation"),
    ("bottom-size", _PANEL_BOTTOM, "size"),
    ("top-orientation", _PANEL_TOP, "orientation"),
    ("top-size", _PANEL_TOP, "size"),
)


def _run(command: list[str]) -> subprocess.CompletedProcess | None:
    """One host command through the shared _run, or None when it could not run at all."""
    from voxa.agent.tools.windows import _run as host_run

    try:
        return host_run(command, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def _popen(command: list[str]) -> subprocess.Popen:
    """Start a host command and keep its handle so it can be watched. A test seam."""
    return subprocess.Popen(
        host_command(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _gsettings_value(text: str) -> str:
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value


def _gsettings_get(schema: str, key: str) -> str | None:
    proc = _run(["gsettings", "get", schema, key])
    if proc is None or proc.returncode != 0:
        return None
    return _gsettings_value(proc.stdout)


def narration_for(theme: dict) -> str:
    line = _NARRATION.get(theme.get("id", ""))
    return line or f"Now showing {theme['name']}."


def _switch(theme: dict) -> tuple[str, str, str]:
    """Apply one catalog theme and observe the result.

    Returns ``(status, speech, gtk_theme)`` where status is ``ok``, ``gsettings_failed``,
    ``spawn_failed``, ``failed`` or ``timed_out``. ``gtk_theme`` is returned even when the
    switcher did not confirm, because the GTK key was already set by the time the switcher ran.
    """
    gtk, keys = theme_metatheme(theme)
    for command in metatheme_commands(gtk, keys):
        proc = _run(command)
        if proc is None or proc.returncode != 0:
            return "gsettings_failed", f"I couldn't switch to {theme['name']}.", gtk

    if simulation.actions_simulated():
        log.info("simulated action: would run %s %s", SWITCHER, theme["id"])
        return "ok", narration_for(theme), gtk

    try:
        process = _popen([SWITCHER, theme["id"]])
    except OSError:
        log.warning("the theme switcher could not be started: %s", SWITCHER)
        return "spawn_failed", f"I couldn't start the switch to {theme['name']}.", gtk

    try:
        returncode = process.wait(timeout=SETTLE_SECONDS)
    except subprocess.TimeoutExpired:
        return "timed_out", f"The switch to {theme['name']} is still finishing; I can't confirm it.", gtk
    except OSError:
        return "failed", f"The switch to {theme['name']} failed.", gtk

    if returncode != 0:
        return "failed", f"The switch to {theme['name']} failed.", gtk

    # Observed completion: the switcher exited cleanly and the GTK theme key confirms it.
    current = _gsettings_get("org.mate.interface", "gtk-theme")
    if current and current != gtk:
        return "failed", f"The switch to {theme['name']} did not stick.", gtk
    return "ok", narration_for(theme), gtk


class ThemeTour:
    """The tour state. One module-level instance; tests reset or replace it."""

    def __init__(self) -> None:
        self._switch_lock = threading.Lock()
        self._cancel = threading.Event()
        self._resume = threading.Event()
        self._thread: threading.Thread | None = None
        self.active = False
        self.timed = False
        self.paused = False
        self.finished = False
        self.position = -1
        self.dwell = DEFAULT_DWELL
        self.snapshot: dict[str, str] | None = None
        self.applied: dict | None = None
        self.applied_gtk = ""

    def halt(self) -> None:
        """Cancel any pending advance and wind the timed thread down. The in-flight switcher
        itself is never killed mid-run: stopping it halfway can leave the desktop half-themed,
        so it is allowed to settle and its late result is simply not narrated."""
        self._cancel.set()
        self._resume.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(1.0)
        self._thread = None
        self.active = False
        self.timed = False

    def reset(self) -> None:
        self.halt()
        self.paused = False
        self.finished = False
        self.position = -1
        self.dwell = DEFAULT_DWELL
        self.snapshot = None
        self.applied = None
        self.applied_gtk = ""
        self._cancel.clear()
        self._resume.clear()

    def _user_changed_theme(self) -> bool:
        """True when the desktop theme is no longer the one the tour last applied."""
        if self.applied is None or not self.applied_gtk:
            return False
        current = _gsettings_get("org.mate.interface", "gtk-theme")
        if not current:
            return False
        return current != self.applied_gtk


tour = ThemeTour()


def _read_snapshot() -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for name, schema, key in _SNAPSHOT_KEYS:
        value = _gsettings_get(schema, key)
        if value:
            snapshot[name] = value
    return snapshot


def _write_snapshot(snapshot: dict[str, str]) -> bool:
    ok = True
    for name, schema, key in _SNAPSHOT_KEYS:
        value = snapshot.get(name)
        if not value:
            continue
        proc = _run(["gsettings", "set", schema, key, value])
        if proc is None or proc.returncode != 0:
            ok = False
    return ok


def _apply_index(index: int) -> tuple[bool, str]:
    """Apply catalog[index] under the switch lock. Serialized, observed, cancellable."""
    catalog = load_catalog()
    if catalog is None:
        return False, _SPACED_ONLY
    with tour._switch_lock:
        if tour._cancel.is_set():
            return False, ""
        if index >= len(catalog):
            return False, ""
        tour.position = index
        status, speech, gtk = _switch(catalog[index])
        if status != "gsettings_failed":
            # The GTK key now says this theme even when the switcher did not confirm it; record
            # it so the conflict policy does not mistake our own switch for a user change.
            tour.applied = catalog[index]
            tour.applied_gtk = gtk
        if tour._cancel.is_set():
            # Stop arrived while this switch was in flight. The switcher was never killed
            # mid-run, so the desktop is themed, but the late result is not narrated and
            # nothing is reported as done.
            return False, ""
        return status == "ok", speech


def _step(delta: int) -> ToolResult:
    if not tour.active:
        return ToolResult.failure("The theme tour isn't running. Say start the theme tour.")
    if tour.paused:
        return ToolResult.success("The tour is paused. Say resume the theme tour.")
    if tour.finished:
        return ToolResult.success("The tour already covered every theme. Say start the theme tour to run it again.")
    catalog = load_catalog()
    if catalog is None:
        return ToolResult.failure(_SPACED_ONLY)
    if tour._user_changed_theme():
        # Conflict policy: a theme the user picked themselves is never overwritten by the tour.
        tour.halt()
        tour.finished = True
        return ToolResult.success("You changed the theme yourself, so I stopped the tour.")
    index = tour.position + delta
    if delta > 0 and index >= len(catalog):
        tour.halt()
        tour.finished = True
        return ToolResult.success(f"That's every theme — {len(catalog)} of them.")
    if index < 0:
        return ToolResult.success("That's the first theme.")
    ok, speech = _apply_index(index)
    if not speech:
        # Cancelled between the command and the switch: stay silent, report nothing as done.
        return ToolResult.success("")
    if not ok:
        # An honest failure ends the tour: never advance past a switch that did not settle.
        tour.halt()
        return ToolResult.failure(speech)
    return ToolResult.success(speech)


def _tour_loop(dwell: float) -> None:
    while not tour._cancel.is_set():
        if not tour.active or tour.finished:
            break
        if tour.paused:
            if tour._resume.wait(0.25):
                tour._resume.clear()
            continue
        if tour._cancel.wait(dwell):
            break
        result = _step(1)
        if result.speech and SPEAK is not None:
            SPEAK(result.speech)
        if not result.ok:
            # An honest failure ends the tour: never advance past a switch that did not settle.
            tour.halt()
            break


def _start(dwell: float) -> ToolResult:
    catalog = load_catalog()
    if catalog is None:
        return ToolResult.failure(_SPACED_ONLY)
    if not catalog:
        return ToolResult.failure("The theme catalog is empty.")
    with tour._switch_lock:
        tour.snapshot = _read_snapshot()
        tour.position = -1
        tour.applied = None
        tour.applied_gtk = ""
        tour.active = True
        tour.timed = dwell > 0
        tour.paused = False
        tour.finished = False
        tour.dwell = dwell
        tour._cancel.clear()
        tour._resume.clear()
        if tour._thread is not None and not tour._thread.is_alive():
            tour._thread = None
    ok, speech = _apply_index(0)
    if not ok and not speech:
        # Stop arrived while the first theme was still applying: stay silent; the stop's own
        # narration covers it.
        return ToolResult.success("")
    if not ok:
        # A failed first theme must not leave the tour "active": a later next would skip it.
        tour.halt()
        return ToolResult.failure(speech or "The theme tour could not start.")
    if dwell > 0:
        tour._thread = threading.Thread(target=_tour_loop, args=(dwell,), name="theme-tour", daemon=True)
        tour._thread.start()
    return ToolResult.success(f"The theme tour: {len(catalog)} themes. {speech}")


def _restore() -> ToolResult:
    if tour.snapshot is None:
        return ToolResult.failure("I didn't record a starting theme to go back to.")
    if tour.applied is not None and tour._user_changed_theme():
        return ToolResult.success("You changed the theme yourself, so I left it alone.")
    with tour._switch_lock:
        written = _write_snapshot(tour.snapshot)
        start_gtk = tour.snapshot.get("gtk-theme", "")
        catalog = load_catalog() or []
        start_theme = next((t for t in catalog if t.get("gtk_theme") == start_gtk), None)
        if start_theme is not None:
            status, speech, _gtk = _switch(start_theme)
            if status == "gsettings_failed":
                return ToolResult.failure("I couldn't put the starting theme back.")
            if status != "ok":
                return ToolResult.failure(
                    f"The switch back to {start_theme['name']} didn't finish.", detail=status
                )
        tour.applied = None
        tour.applied_gtk = ""
        tour.position = -1
        tour.active = False
        tour.finished = True
    if not written:
        return ToolResult.failure("I couldn't put all the starting settings back.")
    return ToolResult.success("Back to the theme you started with.")


def _list() -> ToolResult:
    catalog = load_catalog()
    if catalog is None:
        return ToolResult.failure(_SPACED_ONLY)
    if not catalog:
        return ToolResult.failure("The theme catalog is empty.")
    names = ", ".join(t["name"] for t in catalog)
    return ToolResult.success(f"There are {len(catalog)} themes: {names}.")


def _current() -> ToolResult:
    catalog = load_catalog()
    if catalog is None:
        return ToolResult.failure(_SPACED_ONLY)
    value = _gsettings_get("org.mate.interface", "gtk-theme")
    if not value:
        return ToolResult.failure("I can't read the desktop theme right now.")
    theme = next((t for t in catalog if t.get("gtk_theme") == value), None)
    if theme is None:
        return ToolResult.success(f"The desktop is using {value}, which isn't in the theme catalog.")
    return ToolResult.success(f"The desktop theme is {theme['name']}.")


def _dwell(args: dict[str, str]) -> float:
    raw = (args.get("dwell") or "").strip()
    if not raw:
        return DEFAULT_DWELL
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_DWELL


def theme_tour(args: dict[str, str]) -> ToolResult:
    action = args.get("action", "").strip().lower()
    if action == "list":
        return _list()
    if action == "current":
        return _current()
    if action == "start":
        return _start(_dwell(args))
    if action == "next":
        return _step(1)
    if action == "previous":
        return _step(-1)
    if action == "pause":
        if not tour.active:
            return ToolResult.failure("The theme tour isn't running.")
        if tour.paused:
            return ToolResult.success("The tour is already paused.")
        tour.paused = True
        return ToolResult.success("Tour paused.")
    if action == "resume":
        if not tour.active:
            return ToolResult.failure("The theme tour isn't running.")
        if not tour.paused:
            return ToolResult.success("The tour is already running.")
        tour.paused = False
        tour._resume.set()
        return ToolResult.success("Tour resumed.")
    if action == "stop":
        was_active = tour.active
        tour.halt()
        if not was_active:
            return ToolResult.success("The theme tour isn't running.")
        return _restore()
    if action == "restore":
        tour.halt()
        return _restore()
    return ToolResult.failure("I don't know that theme tour control.")


def themetour_tools() -> list[Tool]:
    return [
        Tool(
            name="theme_tour",
            description=(
                "Walk through every installed Spaced Linux theme: start a tour (paced by you, or "
                "on a timer), step to the next or previous theme, pause, resume, stop, put the "
                "starting theme back, or list and name the themes."
            ),
            parameters={
                "action": "one of list, current, start, next, previous, pause, resume, stop, restore",
                "dwell": "for start: seconds between themes; 0 means you pace the tour yourself",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=theme_tour,
            required=("action",),
        ),
    ]