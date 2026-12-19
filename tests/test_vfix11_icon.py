"""Issue #146: the window asks for the installed icon, and every size ships in high contrast."""

from __future__ import annotations

from pathlib import Path

import pytest

from voxa import APP_ID

REPO = Path(__file__).resolve().parent.parent
DESKTOP = REPO / "io.github.crhy.voxa.desktop"
FLATPAK = REPO / "io.github.crhy.voxa.yml"
SYMBOLIC = REPO / "icons" / "io.github.crhy.voxa-symbolic.svg"

#: The hicolor sizes the Flatpak manifest must export (issue #146).
COLOR_SIZES = ("16x16", "24x24", "32x32", "48x48", "64x64", "128x128", "256x256", "512x512")


def test_desktop_entry_keeps_the_grid_icon_and_groups_by_the_app_id() -> None:
    """Issue #23 keeps the colour medallion for the grid under its short name.

    Issue #146 groups the taskbar entry by the app id the window really carries, so
    the running window lands on its own launcher icon instead of a generic one.
    """
    text = DESKTOP.read_text(encoding="utf-8")
    # Flatpak exports only icons named after the app id: Icon=voxa found nothing
    # on the host and menus showed a blank launcher.
    assert f"Icon={APP_ID}" in text.splitlines()
    assert f"StartupWMClass={APP_ID}" in text


def test_window_requests_the_icon_by_app_id() -> None:
    source = (REPO / "voxa" / "window.py").read_text(encoding="utf-8")
    assert "self.set_icon_name(APP_ID)" in source
    assert "APP_ID" in source


def test_the_application_program_name_is_the_app_id() -> None:
    """Issue #146 (task vfix11br): GTK4 keys X11 WM_CLASS from the program name.

    The Flatpak launches through voxa.py, so without this the running window
    carried WM_CLASS "voxa.py" while the .desktop groups by the app id - the
    brisk menu showed no Voxa icon for the live window. Measured 2026-12-19:
    the application setting the program name to the app id is what makes the
    window's WM_CLASS match StartupWMClass.
    """
    pytest.importorskip("gi")
    from gi.repository import GLib

    from voxa.application import VoxaApplication

    VoxaApplication()
    assert GLib.get_prgname() == APP_ID


def test_flatpak_exports_every_hicolor_size_and_the_symbolic_icon() -> None:
    """Every size ships under the app id - the only name Flatpak exports."""
    text = FLATPAK.read_text(encoding="utf-8")
    for size in COLOR_SIZES:
        assert f"/app/share/icons/hicolor/{size}/apps/{APP_ID}.png" in text
    assert "/apps/voxa.png" not in text, "a voxa.png is never exported by Flatpak"
    assert f"icons/{APP_ID}-symbolic.svg" in text
    assert "hicolor/scalable/symbolic/apps" in text


def test_every_exported_hicolor_png_actually_ships() -> None:
    for size in COLOR_SIZES:
        path = REPO / "icons" / "hicolor" / size / "apps" / f"{APP_ID}.png"
        assert path.is_file(), f"missing {path}"


def test_symbolic_icon_is_drawn_for_contrast() -> None:
    text = SYMBOLIC.read_text(encoding="utf-8")
    # The ring is thicker and more opaque than the first draft so it reads on a
    # dark panel instead of dissolving into it.
    assert 'stroke-width="1.8"' in text
    assert 'opacity="0.9"' in text
    assert 'stroke="currentColor"' in text

def test_every_desktop_icon_name_is_one_flatpak_exports() -> None:
    """Flatpak exports an icon only when its name starts with the app id, so a
    desktop file whose Icon= does not is blank in every menu (rhY 2026-12-19)."""
    import re

    for desktop in sorted(REPO.glob("io.github.crhy.*.desktop")):
        app_id = desktop.name[: -len(".desktop")]
        icon = re.search(r"^Icon=(.+)$", desktop.read_text(encoding="utf-8"), re.MULTILINE)
        assert icon, f"{desktop.name} has no Icon="
        assert icon.group(1).startswith(app_id), f"{desktop.name}: Icon={icon.group(1)} is never exported"
