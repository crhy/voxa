from __future__ import annotations

import json
import logging

from voxa.agent.desktoptheme import find_theme, metatheme_keys
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

log = logging.getLogger("voxa.agent.tools.desktoptheme")

_THEMES_PATH = "/usr/share/spaced-themes/themes.json"
_SPACED_ONLY = "Changing the desktop theme only works on Spaced Linux."


def load_catalog() -> list[dict] | None:
    """The installed Spaced theme catalog, or None when there is none (not Spaced Linux, or unreadable)."""
    from voxa.agent.tools.windows import _run

    proc = _run(["cat", _THEMES_PATH], check=False)
    if proc.returncode != 0:
        return None
    try:
        themes = json.loads(proc.stdout).get("themes") or []
    except (ValueError, TypeError, AttributeError):
        return None
    return [t for t in themes if isinstance(t, dict) and t.get("id") and t.get("name")]


def theme_metatheme(theme: dict) -> tuple[str, dict[str, str]]:
    """The GTK theme name and the metatheme keys for one catalog theme."""
    from voxa.agent.tools.windows import _run

    idx = _run(["cat", f"/usr/share/themes/{theme['gtk_theme']}/index.theme"], check=False)
    keys = metatheme_keys(idx.stdout) if idx.returncode == 0 else {}
    return keys.get("GtkTheme") or theme["gtk_theme"], keys


def metatheme_commands(gtk: str, keys: dict[str, str]) -> list[list[str]]:
    """The gsettings commands that apply a theme's metatheme parts, GTK theme last."""
    commands: list[list[str]] = []
    if keys.get("IconTheme"):
        commands.append(["gsettings", "set", "org.mate.interface", "icon-theme", keys["IconTheme"]])
    if keys.get("MetacityTheme"):
        commands.append(["gsettings", "set", "org.mate.Marco.general", "theme", keys["MetacityTheme"]])
    if keys.get("CursorTheme"):
        commands.append(
            ["gsettings", "set", "org.mate.peripherals-mouse", "cursor-theme", keys["CursorTheme"]]
        )
    commands.append(["gsettings", "set", "org.mate.interface", "gtk-theme", gtk])
    return commands


def change_theme(args: dict[str, str]) -> ToolResult:
    from voxa.agent.tools.windows import _run

    name = args["name"]
    themes = load_catalog()
    if themes is None:
        return ToolResult.failure(_SPACED_ONLY)

    theme = find_theme(name, themes)
    if theme is None:
        known = ", ".join(t["name"] for t in themes)
        return ToolResult.failure(f"I don't know a theme called {name}. I know: {known}")

    gtk, keys = theme_metatheme(theme)
    for command in metatheme_commands(gtk, keys):
        if _run(command, check=False).returncode != 0:
            return ToolResult.failure(f"I couldn't switch to {theme['name']}.")

    # Panels, wallpaper and dock can take longer than _run's 5 s limit (Spaced #181), so this is
    # started without waiting for it.
    from voxa.agent import host

    host.spawn(["/usr/local/bin/spaced-switch-theme", theme["id"]])
    return ToolResult.success(f"Switching to {theme['name']}.")


def desktoptheme_tools() -> list[Tool]:
    return [
        Tool(
            name="change_theme",
            description="Switch the Spaced Linux desktop theme.",
            parameters={"name": "the theme name"},
            risk=RiskLevel.REVERSIBLE,
            handler=change_theme,
            required=("name",),
        )
    ]
