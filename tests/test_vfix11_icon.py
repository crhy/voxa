"""Issue #146: the window asks for the installed icon, and every size ships in high contrast."""

from __future__ import annotations

from pathlib import Path

from voxa import APP_ID

REPO = Path(__file__).resolve().parent.parent
DESKTOP = REPO / "io.github.crhy.voxa.desktop"
FLATPAK = REPO / "io.github.crhy.voxa.yml"
SYMBOLIC = REPO / "icons" / "io.github.crhy.voxa-symbolic.svg"

#: The hicolor sizes the Flatpak manifest must export (issue #146).
COLOR_SIZES = ("16x16", "24x24", "32x32", "48x48", "64x64", "128x128", "256x256", "512x512")


def test_desktop_entry_uses_the_app_id() -> None:
    text = DESKTOP.read_text(encoding="utf-8")
    assert f"Icon={APP_ID}" in text
    assert f"StartupWMClass={APP_ID}" in text


def test_window_requests_the_icon_by_app_id() -> None:
    source = (REPO / "voxa" / "window.py").read_text(encoding="utf-8")
    assert "self.set_icon_name(APP_ID)" in source
    assert "APP_ID" in source


def test_flatpak_exports_every_hicolor_size_and_the_symbolic_icon() -> None:
    text = FLATPAK.read_text(encoding="utf-8")
    for size in COLOR_SIZES:
        assert f"icons/hicolor/{size}/apps/{APP_ID}.png" in text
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