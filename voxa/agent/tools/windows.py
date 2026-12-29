from __future__ import annotations

import logging
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

from voxa import apps, simulation
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools.applications import open_app
from voxa.ui.avatars import describe_characters, find_character, is_default_voice_name

log = logging.getLogger("voxa.agent.tools.windows")

# The longest a step may take (crhy/voxa#161): one xdotool, wmctrl or pgrep command on the
# host, and reading the application menu.
WINDOW_COMMAND_TIMEOUT = 5.0
MENU_TIMEOUT = 15.0
LIST_WINDOWS_WORK = WINDOW_COMMAND_TIMEOUT
CLOSE_APP_WORK = MENU_TIMEOUT + 8 * WINDOW_COMMAND_TIMEOUT
MINIMIZE_APP_WORK = 2 * WINDOW_COMMAND_TIMEOUT
MAXIMIZE_APP_WORK = 3 * WINDOW_COMMAND_TIMEOUT
RESTORE_APP_WORK = 3 * WINDOW_COMMAND_TIMEOUT
MINIMIZE_ALL_WORK = 2 * WINDOW_COMMAND_TIMEOUT
RESTORE_ALL_WORK = WINDOW_COMMAND_TIMEOUT
MINIMIZE_SELF_WORK = 2 * WINDOW_COMMAND_TIMEOUT
MAXIMIZE_SELF_WORK = 3 * WINDOW_COMMAND_TIMEOUT
LIST_OPEN_WINDOWS_WORK = MENU_TIMEOUT + WINDOW_COMMAND_TIMEOUT
SCROLL_WORK = 5 * WINDOW_COMMAND_TIMEOUT

_THE_PREFIX = re.compile(r"^the\s+", re.IGNORECASE)
_WINDOW_SUFFIX = re.compile(r"\s+window$", re.IGNORECASE)

ON_LOCK: Callable | None = None
QUIT: Callable | None = None
# vfix6: the UI switch for a chosen character; planned steps go through this
# hook, so a plan can switch voices too, not only a routed command.
ON_CHARACTER: Callable[[str], None] | None = None

_LOCKERS = (
    ("mate-screensaver-command", "--lock"),
    ("xdg-screensaver", "lock"),
    ("dm-tool", "lock"),
    ("xscreensaver-command", "-lock"),
    ("gnome-screensaver-command", "--lock"),
)

# Every locker is probed, then the one that is there is checked and locked.
LOCK_SCREEN_WORK = (len(_LOCKERS) + 3) * WINDOW_COMMAND_TIMEOUT


@dataclass(frozen=True, slots=True)
class Window:
    id: str
    wm_class: str
    title: str


def parse_wmctrl(listing: str) -> list[Window]:
    """Turn `wmctrl -lx` output into Window records.

    Each line is "<id> <desktop> <class> <host> <title...>"; the title may be
    missing entirely or contain spaces.
    """
    windows: list[Window] = []
    for line in listing.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        windows.append(Window(parts[0], parts[2], parts[4] if len(parts) > 4 else ""))
    return windows


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def list_windows() -> list[Window]:
    result = _run(["wmctrl", "-lx"])
    return parse_wmctrl(result.stdout)


def match_windows(name: str, windows: list[Window]) -> list[Window]:
    """Windows whose title or wm_class contains the spoken name."""
    needle = _normalize(name)
    if not needle:
        return []
    matches: list[Window] = []
    for window in windows:
        if "voxa" in window.wm_class.casefold() and "voxa" not in needle:
            continue
        if needle in _normalize(window.title) or needle in _normalize(window.wm_class):
            matches.append(window)
    return matches


_DESKTOP_MARKERS = ("desktop_window", "mate-panel", "desktop", "panel")


def window_label(title: str, wm_class: str) -> str:
    """A short name to SAY for a window, from its title or wm_class."""
    parts = re.split(r"\s[-—]\s", title)
    if len(parts) >= 2 and parts[-1].strip():
        label = parts[-1].strip()
    else:
        label = wm_class.rsplit(".", 1)[-1]
        if label:
            label = label[0].upper() + label[1:]
    label = re.sub(r"\s+(?:Web Browser|File Manager)$", "", label, flags=re.IGNORECASE).strip()
    return label[:30]


def app_name_index(apps_list: list) -> dict[str, str]:
    """Map lower-cased app keys to the menu name a person would say."""
    index: dict[str, str] = {}
    for app in apps_list:
        menu = app.name.strip()
        trimmed = re.sub(r"\s+(?:Web Browser|File Manager|Text Editor)$", "", menu, flags=re.IGNORECASE).strip()
        if len(trimmed) >= 3:
            menu = trimmed
        menu = re.sub(r"^(?:MATE|GNOME)\s+", "", menu, flags=re.IGNORECASE).strip() or menu
        stem = app.path.rsplit("/", 1)[-1]
        if stem.endswith(".desktop"):
            stem = stem[: -len(".desktop")]
        parts = [p for p in stem.split(".") if p]
        exec_base = parts[-1] if parts else stem
        keys = {app.name.lower(), stem, exec_base}
        for key in list(keys):
            keys.add(key.replace("-", "").replace("_", ""))
        for key in keys:
            if key:
                index.setdefault(key, menu)
    return index


def friendly_label(title: str, wm_class: str, app_names: dict[str, str]) -> str:
    """The name a person would use for a window, preferring the app menu name."""
    parts = wm_class.rsplit(".", 1)
    for part in parts:
        key = part.casefold()
        if key in app_names:
            return app_names[key]
    for part in parts:
        key = part.casefold().replace("-", "").replace("_", "")
        if key in app_names:
            return app_names[key]
    base = window_label(title, wm_class)
    title_parts = re.split(r"\s[-—]\s", title)
    from_title = len(title_parts) >= 2 and bool(title_parts[-1].strip())
    if from_title and len(base) <= 4 and base.isalnum():
        cls = wm_class.rsplit(".", 1)[-1]
        base = cls[0].upper() + cls[1:] if cls else base
    if ("-" in base or "_" in base) and " " not in base:
        base = base.replace("-", " ").replace("_", " ")
        base = re.sub(r"^(?:mate|gnome|xfce4|org gnome) ", "", base, flags=re.IGNORECASE)
        base = base.title()
    return base


_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def describe_windows(labels: list[str]) -> str:
    """Spoken summary of the open windows, grouping duplicates."""
    if not labels:
        return "Nothing is open."
    counts: dict[str, int] = {}
    order: list[str] = []
    for label in labels:
        if label not in counts:
            counts[label] = 0
            order.append(label)
        counts[label] += 1
    parts: list[str] = []
    for label in order:
        count = counts[label]
        if count == 1:
            parts.append(label)
        else:
            word = _NUMBER_WORDS.get(count, str(count))
            parts.append(f"{word} {label} windows")
    if len(parts) > 6:
        shown = parts[:6]
        more = len(parts) - 6
        shown.append(f"{more} more")
    else:
        shown = parts
    if len(shown) == 1:
        joined = shown[0]
    else:
        joined = ", ".join(shown[:-1]) + " and " + shown[-1]
    total = len(labels)
    if total == 1:
        head = "You have one window open: "
    else:
        head = f"You have {total} windows open: "
    return head + joined + "."


def flatpak_app_id(desktop_path: str) -> str | None:
    """The Flatpak app id behind a .desktop file, or None for a non-Flatpak app."""
    if "flatpak/exports/" not in desktop_path:
        return None
    return desktop_path.rsplit("/", 1)[-1].removesuffix(".desktop")


def _run(command: list[str], check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, timeout=WINDOW_COMMAND_TIMEOUT, check=check)


_GENERIC_BROWSER = {"browser", "web browser", "internet browser", "your browser", "voxa's browser", "voxa browser"}


def _close_own_browser(name: str) -> ToolResult | None:
    """"Close the browser" means the browser Voxa opened, never the user's own with all their tabs.

    Returns None when the request is not about a generic "browser" (e.g. "close Brave": the user's choice).
    """
    if name.lower() not in _GENERIC_BROWSER:
        return None
    try:
        from ..browser_session import browser_socket
        from .web import get_session

        session = get_session()
        if browser_socket(session._port) is not None:
            session.close_browser()
            return ToolResult.success("Closing my browser.")
    except Exception as exc:  # noqa: BLE001 - fall through to the honest answer below
        log.debug("could not close the controlled browser: %s", exc)
    return ToolResult.failure("My browser isn't open. Say the browser's name, like “close Brave”, to close yours.")


_BROWSER_NAMES = frozenset({
    "brave", "brave browser", "firefox", "chrome", "google chrome", "chromium", "edge", "vivaldi", "opera", "librewolf",
})

# Desktop components such as docks do not necessarily publish an ordinary
# application window, so wmctrl cannot find them.  Keep this list deliberately
# narrow: stopping a process is only safe when the spoken name maps to one exact,
# well-known executable.
_WINDOWLESS_APPS = {
    "cairodock": ("Cairo Dock", "cairo-dock"),
}


def _close_named_browser(name: str) -> ToolResult | None:
    """"Close Brave" closes the browser window Voxa opened and never the user's own windows.

    Voxa's controlled browser is the same program as the user's, so closing every matching window
    (or killing the app) took the user's windows and tabs with it. Returns None for other programs.
    """
    if name.lower() not in _BROWSER_NAMES:
        return None
    try:
        from ..browser_session import browser_socket
        from .web import get_session

        session = get_session()
        if browser_socket(session._port) is not None:
            session.close_browser()
            return ToolResult.success("Closing my browser window. Yours are untouched.")
    except Exception as exc:  # noqa: BLE001 - fall through to the honest answer below
        log.debug("could not close the controlled browser: %s", exc)
    count = len(match_windows(name, list_windows()))
    if count:
        plural = "window" if count == 1 else "windows"
        return ToolResult.failure(
            f"I only close the browser I opened. {name.capitalize()} has {count} {plural} of yours open; "
            "say “close this window” to close the one in front."
        )
    return ToolResult.failure(f"{name} doesn't seem to be open.")


def _close_windowless_app(name: str) -> ToolResult | None:
    """Close a known desktop component which is absent from wmctrl's window list."""
    app = _WINDOWLESS_APPS.get(_normalize(name))
    if app is None:
        return None
    label, process_name = app
    running = _run(["pgrep", "-x", process_name], check=False)
    if running.returncode != 0:
        return ToolResult.failure(f"{label} doesn't seem to be open.")
    # SIGTERM lets Cairo Dock save its state and shut its plug-ins down cleanly.
    stopped = _run(["pkill", "-TERM", "-x", process_name], check=False)
    if stopped.returncode == 0:
        return ToolResult.success(f"Closing {label}.")
    return ToolResult.failure(f"I couldn't close {label}.")


def close_app(args: dict[str, str]) -> ToolResult:
    name = _WINDOW_SUFFIX.sub("", _THE_PREFIX.sub("", args["name"].strip()))
    own = _close_own_browser(name)
    if own is not None:
        return own
    browser = _close_named_browser(name)
    if browser is not None:
        return browser
    windows = match_windows(name, list_windows())

    if windows:
        # Ask each window to close and stop there: the program may need to ask about unsaved work,
        # and killing it afterwards threw that work away.
        for window in windows:
            _run(["wmctrl", "-i", "-c", window.id])
        return ToolResult.success(f"Closing {name}.")

    windowless = _close_windowless_app(name)
    if windowless is not None:
        return windowless

    app = apps.match_app(name, apps.list_apps())
    if app is None:
        # No window and no app in the menu: say so plainly, without guessing or
        # implying the app exists but is merely closed.
        return ToolResult.failure(f"I couldn't find an app called {name}.")
    app_id = flatpak_app_id(app.path)
    if app_id is not None:
        # No window at all: a background program, which only a kill can stop.
        result = _run(["flatpak", "kill", app_id], check=False)
        if result.returncode == 0:
            return ToolResult.success(f"Closing {app.name}.")

    return ToolResult.failure(f"{app.name} doesn't seem to be open.")


def close_window(args: dict[str, str]) -> ToolResult:
    _run(["wmctrl", "-c", ":ACTIVE:"])
    return ToolResult.success("Closed.")


def switch_to(args: dict[str, str]) -> ToolResult:
    name = _WINDOW_SUFFIX.sub("", _THE_PREFIX.sub("", args["name"].strip()))
    windows = match_windows(name, list_windows())
    if not windows:
        # "bring up the calculator" should open it when it is not already running.
        return open_app({"name": name})
    _run(["wmctrl", "-i", "-a", windows[0].id])
    return ToolResult.success(f"Switching to {name}.")


def _active_window_id() -> str:
    result = _run(["xdotool", "getactivewindow"], check=False)
    return result.stdout.strip()


def minimize_app(args: dict[str, str]) -> ToolResult:
    name = _WINDOW_SUFFIX.sub("", _THE_PREFIX.sub("", args["name"].strip()))
    if not name:
        window_id = _active_window_id()
        if not window_id:
            return ToolResult.failure("Nothing seems to be open.")
        _run(["xdotool", "windowminimize", window_id], check=False)
        return ToolResult.success("Minimized.")
    windows = match_windows(name, list_windows())
    if not windows:
        return ToolResult.failure(f"{name} does not seem to be open.")
    for window in windows:
        _run(["xdotool", "windowminimize", window.id], check=False)
    return ToolResult.success(f"Minimized {name}.")


def maximize_app(args: dict[str, str]) -> ToolResult:
    name = _WINDOW_SUFFIX.sub("", _THE_PREFIX.sub("", args["name"].strip()))
    if not name:
        window_id = _active_window_id()
        if not window_id:
            return ToolResult.failure("Nothing seems to be open.")
        title = _run(["xdotool", "getactivewindow", "getwindowname"], check=False).stdout.strip().lower()
        if "vlc" in title:
            _run(["xdotool", "getactivewindow", "key", "f"], check=False)
            return ToolResult.success("Maximized.")
        _run(["wmctrl", "-i", "-r", window_id, "-b", "add,maximized_vert,maximized_horz"], check=False)
        return ToolResult.success("Maximized.")
    windows = match_windows(name, list_windows())
    if not windows:
        return ToolResult.failure(f"{name} does not seem to be open.")
    for window in windows:
        _run(["wmctrl", "-i", "-r", window.id, "-b", "add,maximized_vert,maximized_horz"], check=False)
    return ToolResult.success(f"Maximized {name}.")


def restore_app(args: dict[str, str]) -> ToolResult:
    name = _WINDOW_SUFFIX.sub("", _THE_PREFIX.sub("", args["name"].strip()))
    if not name:
        window_id = _active_window_id()
        if not window_id:
            return ToolResult.failure("Nothing seems to be open.")
        _run(["wmctrl", "-i", "-r", window_id, "-b", "remove,maximized_vert,maximized_horz"], check=False)
        _run(["wmctrl", "-i", "-a", window_id], check=False)
        return ToolResult.success("Restored.")
    windows = match_windows(name, list_windows())
    if not windows:
        return ToolResult.failure(f"{name} does not seem to be open.")
    for window in windows:
        _run(["wmctrl", "-i", "-r", window.id, "-b", "remove,maximized_vert,maximized_horz"], check=False)
        _run(["wmctrl", "-i", "-a", window.id], check=False)
    return ToolResult.success(f"Restored {name}.")


_MINIMIZED_IDS: list[str] = []


def minimize_all(args: dict[str, str]) -> ToolResult:
    windows = list_windows()
    ordinary = [w for w in windows if not any(marker in w.wm_class.casefold() for marker in _DESKTOP_MARKERS)]
    own = [w for w in ordinary if w.title.strip() == "Voxa"]
    ordered = [w for w in ordinary if w.title.strip() != "Voxa"] + own
    _MINIMIZED_IDS.clear()
    failed: list[str] = []
    for window in ordered:
        result = _run(["xdotool", "windowminimize", window.id], check=False)
        if result.returncode == 0:
            _MINIMIZED_IDS.append(window.id)
        else:
            failed.append(window.title or window.id)
    if failed:
        return ToolResult.failure(
            "I couldn't minimize every window.", detail=", ".join(failed)
        )
    return ToolResult.success("Minimized everything.")


def restore_all(args: dict[str, str]) -> ToolResult:
    for window_id in reversed(_MINIMIZED_IDS):
        _run(["wmctrl", "-i", "-a", window_id], check=False)
    _MINIMIZED_IDS.clear()
    return ToolResult.success("Restored everything.")


def vlc_geometry(monitor: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Centre a compact 16:9 VLC window within one monitor.

    ``monitor`` is (x, y, width, height), including a monitor's offset in a
    multi-monitor desktop. The normal 640x360 video size matches Voxa's compact
    media-player size. Small monitors retain a 20 px margin and the aspect ratio.
    """
    mx, my, sw, sh = monitor
    w = min(640, max(1, sw - 40)) if sw > 0 else 640
    h = round(w * 9 / 16)
    if sh > 0 and h > sh - 40:
        h = max(1, sh - 40)
        w = round(h * 16 / 9)
    if sw > 0 and w > sw - 40:
        w = max(1, sw - 40)
        h = round(w * 9 / 16)
    x = mx + max(0, (sw - w) // 2) if sw > 0 else mx
    y = my + max(0, (sh - h) // 2) if sh > 0 else my
    return (x, y, w, h)


def _voxa_geometry() -> tuple[int, int, int, int] | None:
    """Voxa's window geometry (x, y, w, h) from xdotool, or None when it cannot be read."""
    windows = match_windows("voxa", list_windows())
    if not windows:
        return None
    result = _run(["xdotool", "getwindowgeometry", "--shell", windows[0].id], check=False)
    values: dict[str, int] = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and value.strip().lstrip("-").isdigit():
            values[key.strip()] = int(value)
    try:
        return (values["X"], values["Y"], values["WIDTH"], values["HEIGHT"])
    except KeyError:
        return None


def parse_monitors(listing: str) -> list[tuple[int, int, int, int]]:
    """Return (x, y, width, height) records from ``xrandr --query`` output."""
    monitors: list[tuple[int, int, int, int]] = []
    for line in listing.splitlines():
        if " connected" not in line:
            continue
        match = re.search(r"\b(\d+)x(\d+)([+-]\d+)([+-]\d+)\b", line)
        if match:
            width, height, x, y = (int(value) for value in match.groups())
            monitors.append((x, y, width, height))
    return monitors


def monitor_at(
    point: tuple[int, int], monitors: list[tuple[int, int, int, int]]
) -> tuple[int, int, int, int] | None:
    """The monitor containing a desktop point, if there is one."""
    px, py = point
    return next(
        (monitor for monitor in monitors
         if monitor[0] <= px < monitor[0] + monitor[2] and monitor[1] <= py < monitor[1] + monitor[3]),
        None,
    )


def _pointer_position() -> tuple[int, int] | None:
    result = _run(["xdotool", "getmouselocation", "--shell"], check=False)
    values: dict[str, int] = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and value.strip().lstrip("-").isdigit():
            values[key.strip()] = int(value)
    return (values["X"], values["Y"]) if "X" in values and "Y" in values else None


def _current_monitor_geometry() -> tuple[int, int, int, int]:
    monitors = parse_monitors(_run(["xrandr", "--query"], check=False).stdout)
    pointer = _pointer_position()
    if pointer is not None:
        pointed = monitor_at(pointer, monitors)
        if pointed is not None:
            return pointed
    voxa = _voxa_geometry()
    if voxa is not None:
        centred = monitor_at((voxa[0] + voxa[2] // 2, voxa[1] + voxa[3] // 2), monitors)
        if centred is not None:
            return centred
    if monitors:
        return monitors[0]
    result = _run(["xdotool", "getdisplaygeometry"], check=False)
    parts = result.stdout.split()
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (0, 0, int(parts[0]), int(parts[1]))
    return (0, 0, 0, 0)


def frame_vlc_window() -> None:
    """Restore VLC and centre its compact video window on the current monitor."""
    if simulation.actions_simulated():
        log.info("simulated action: would frame the VLC window")
        return
    window = None
    deadline = time.monotonic() + 5.0
    while window is None:
        matches = match_windows("vlc", list_windows())
        if matches:
            window = matches[0]
            break
        if time.monotonic() >= deadline:
            return
        time.sleep(0.25)
    x, y, w, h = vlc_geometry(_current_monitor_geometry())
    # The window is placed again once the stream has started: VLC and the window manager both
    # move it when the first picture arrives.
    for wait in (0.0, 1.5, 3.0):
        time.sleep(wait)
        _run(["xdotool", "windowmap", window.id], check=False)
        _run(["wmctrl", "-i", "-r", window.id, "-b", "remove,hidden,maximized_vert,maximized_horz,fullscreen"], check=False)
        _run(["wmctrl", "-i", "-r", window.id, "-e", f"0,{x},{y},{w},{h}"], check=False)
    _run(["xdotool", "windowraise", window.id], check=False)
    _run(["wmctrl", "-i", "-a", window.id], check=False)


def minimize_self(args: dict[str, str]) -> ToolResult:
    windows = match_windows("voxa", list_windows())
    if not windows:
        return ToolResult.failure("I can't find my own window to minimize.")
    for window in windows:
        _run(["xdotool", "windowminimize", window.id], check=False)
    return ToolResult.success("Minimized myself.")


def maximize_self(args: dict[str, str]) -> ToolResult:
    windows = match_windows("voxa", list_windows())
    if not windows:
        return ToolResult.failure("I can't find my own window to maximize.")
    for window in windows:
        _run(["wmctrl", "-i", "-r", window.id, "-b", "add,maximized_vert,maximized_horz"], check=False)
        _run(["wmctrl", "-i", "-a", window.id], check=False)
    return ToolResult.success("Maximized.")


def close_yourself(args: dict[str, str]) -> ToolResult:
    if QUIT is not None:
        QUIT()
    return ToolResult.success("Goodbye.")


def list_characters(args: dict[str, str]) -> ToolResult:
    lines = describe_characters()
    return ToolResult.success(" ".join(lines) if lines else "No characters to choose from.")


def change_character(args: dict[str, str]) -> ToolResult:
    name = (args.get("name") or "").strip()
    character = find_character(name)
    if character is None:
        return ToolResult.failure("I don't know that character.")
    if ON_CHARACTER is not None:
        ON_CHARACTER(character)
    if is_default_voice_name(name):
        return ToolResult.success("Back to my usual voice.")
    return ToolResult.success(f"{character.title()} here!")


def lock_screen(args: dict[str, str]) -> ToolResult:
    if ON_LOCK is not None:
        ON_LOCK()
    for name, flag in _LOCKERS:
        probe = _run(["sh", "-c", f"command -v {name}"], check=False)
        if probe.returncode != 0:
            continue
        if name == "mate-screensaver-command":
            daemon = _run(["sh", "-c", "pgrep -x mate-screensaver"], check=False)
            if daemon.returncode != 0:
                _run(["sh", "-c", "mate-screensaver >/dev/null 2>&1 &"], check=False)
        result = _run([name, flag], check=False)
        if result.returncode == 0:
            return ToolResult.success("Locking the screen.")
    return ToolResult.failure("I could not find a screen locker on this computer.")


def _is_desktop(window: Window) -> bool:
    """True for the desktop's own windows and Voxa's own windows."""
    wm = window.wm_class.casefold()
    if any(marker in wm for marker in _DESKTOP_MARKERS):
        return True
    return window.title.strip() == "Voxa"


def list_open_windows(args: dict[str, str]) -> ToolResult:
    try:
        index = app_name_index(apps.list_apps())
    except Exception:
        index = {}
    labels = [
        friendly_label(w.title, w.wm_class, index)
        for w in list_windows()
        if not _is_desktop(w)
    ]
    return ToolResult.success(describe_windows(labels))


def active_window_name(args: dict[str, str]) -> ToolResult:
    result = _run(["xdotool", "getactivewindow", "getwindowname"], check=False)
    title = result.stdout.strip()
    if not title:
        return ToolResult.failure("I cannot tell which window is in front.")
    return ToolResult.success(f"This is {title[:80]}.")


def scroll_keys(direction: str, amount: str) -> list[str]:
    """The xdotool key names for a scroll, as a pure function of direction and amount."""
    if amount == "page":
        return ["Page_Up"] if direction == "up" else ["Page_Down"]
    if amount == "little":
        return ["Up"] * 3 if direction == "up" else ["Down"] * 3
    if amount == "top":
        return ["ctrl+Home"]
    if amount == "bottom":
        return ["ctrl+End"]
    return []


def scroll(args: dict[str, str]) -> ToolResult:
    """Send scroll keys to the most recently active window that is not Voxa."""
    direction = args["direction"]
    amount = args.get("amount") or "page"
    keys = scroll_keys(direction, amount)
    if not keys:
        return ToolResult.failure(f"I don't know how to scroll {direction} {amount}.")
    window_id = _active_window_id()
    if not window_id:
        return ToolResult.failure("Nothing seems to be open.")
    title = _run(["xdotool", "getactivewindow", "getwindowname"], check=False).stdout.strip()
    if title == "Voxa":
        others = [w for w in list_windows() if not _is_desktop(w)]
        if not others:
            return ToolResult.failure("Nothing seems to be open.")
        window_id = others[0].id
    _run(["wmctrl", "-i", "-a", window_id], check=False)
    _run(["xdotool", "key", "--window", window_id, *keys], check=False)
    return ToolResult.success(f"Scrolled {direction}.")


def window_tools() -> list[Tool]:
    return [
        work_tool(
            name="close_app",
            description="Close an open application by name.",
            parameters={"name": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=close_app,
            required=("name",),
            work_seconds=CLOSE_APP_WORK,
        ),
        work_tool(
            name="close_window",
            description="Close the window that currently has focus.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=close_window,
            required=(),
            work_seconds=WINDOW_COMMAND_TIMEOUT,
        ),
        work_tool(
            name="switch_to",
            description="Focus an already open application by name.",
            parameters={"name": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=switch_to,
            required=("name",),
            work_seconds=2 * WINDOW_COMMAND_TIMEOUT,
        ),
        work_tool(
            name="minimize_app",
            description="Minimize an open application by name, or the focused window when no name is given.",
            parameters={"name": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=minimize_app,
            required=(),
            work_seconds=MINIMIZE_APP_WORK,
        ),
        work_tool(
            name="maximize_app",
            description="Maximize an open application by name, or the focused window when no name is given.",
            parameters={"name": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=maximize_app,
            required=(),
            work_seconds=MAXIMIZE_APP_WORK,
        ),
        work_tool(
            name="restore_app",
            description="Restore an application to its normal size by name, or the focused window when no name is given.",
            parameters={"name": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=restore_app,
            required=(),
            work_seconds=RESTORE_APP_WORK,
        ),
        work_tool(
            name="minimize_all",
            description="Minimize every open window to show the desktop.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=minimize_all,
            required=(),
            work_seconds=MINIMIZE_ALL_WORK,
        ),
        work_tool(
            name="restore_all",
            description="Restore every window minimized by minimize_all.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=restore_all,
            required=(),
            work_seconds=RESTORE_ALL_WORK,
        ),
        work_tool(
            name="minimize_self",
            description="Minimize Voxa's own window.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=minimize_self,
            required=(),
            work_seconds=MINIMIZE_SELF_WORK,
        ),
        work_tool(
            name="maximize_self",
            description="Maximize Voxa's own window.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=maximize_self,
            required=(),
            work_seconds=MAXIMIZE_SELF_WORK,
        ),
        Tool(
            name="close_yourself",
            description="Close Voxa itself: shut the assistant's own window down cleanly.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=close_yourself,
            required=(),
        ),
        Tool(
            name="change_character",
            description="Change the assistant's character to a named avatar.",
            parameters={"name": "the character name"},
            risk=RiskLevel.REVERSIBLE,
            handler=change_character,
            required=("name",),
        ),
        Tool(
            name="list_characters",
            description="Say which characters can be chosen.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=list_characters,
            required=(),
        ),
        work_tool(
            name="list_open_windows",
            description="Say which windows are open.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=list_open_windows,
            required=(),
            work_seconds=LIST_OPEN_WINDOWS_WORK,
        ),
        work_tool(
            name="active_window_name",
            description="Say which window is in front.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=active_window_name,
            required=(),
            work_seconds=WINDOW_COMMAND_TIMEOUT,
        ),
        work_tool(
            name="lock_screen",
            description="Lock the screen so it turns off or blanks.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=lock_screen,
            required=(),
            work_seconds=LOCK_SCREEN_WORK,
        ),
        work_tool(
            name="scroll",
            description="Scroll the window in front up or down, by a page, a little, to the top, or to the bottom.",
            parameters={"direction": "up or down", "amount": "page, little, top, or bottom"},
            risk=RiskLevel.REVERSIBLE,
            handler=scroll,
            required=("direction",),
            work_seconds=SCROLL_WORK,
        ),
    ]
