"""Issue #23: the panel/menu icon is a two-tone symbolic SVG, the colour icon stays for the grid.

Same style of guard as tests/test_release_metadata.py: the files in the checkout are
checked against the contract the issue sets, so a later edit that hard-codes a colour
or drops the install line fails here instead of on someone's desktop.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "icons" / "io.github.crhy.voxa-symbolic.svg"
MANIFEST = ROOT / "io.github.crhy.voxa.yml"
DESKTOP = ROOT / "io.github.crhy.voxa.desktop"

PAINT_ATTRIBUTES = ("fill", "stroke", "stop-color", "flood-color", "lighting-color")
FORBIDDEN_TAGS = ("image", "filter", "linearGradient", "radialGradient", "pattern", "mesh", "raster")


def _elements() -> list[ET.Element]:
    return list(ET.parse(SVG).iter())


def test_symbolic_icon_exists_and_parses() -> None:
    assert SVG.is_file()
    root = ET.parse(SVG).getroot()
    assert root.tag.endswith("svg")


def test_symbolic_icon_uses_a_square_viewbox() -> None:
    view_box = ET.parse(SVG).getroot().get("viewBox")
    assert view_box is not None
    parts = [float(value) for value in view_box.replace(",", " ").split()]
    assert len(parts) == 4
    assert parts[2] == parts[3] > 0


def test_symbolic_icon_is_painted_only_with_currentcolor() -> None:
    """Spaced apps take colours from the desktop theme, so nothing may be hard-coded."""
    paints: set[str] = set()
    for element in _elements():
        for attribute in PAINT_ATTRIBUTES:
            value = element.get(attribute)
            if value is not None:
                paints.add(value.strip())

    assert "currentColor" in paints
    assert len(paints) <= 2
    assert paints <= {"currentColor", "none"}

    text = SVG.read_text(encoding="utf-8")
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", text)
    assert "rgb(" not in text


def test_symbolic_icon_carries_no_raster_or_effects() -> None:
    tags = {element.tag.split("}")[-1] for element in _elements()}
    assert tags.isdisjoint(FORBIDDEN_TAGS)

    text = SVG.read_text(encoding="utf-8")
    assert "base64" not in text
    assert "data:image" not in text
    assert "<filter" not in text and "url(#" not in text


def test_the_mark_stays_inside_the_icon_box() -> None:
    """The V and its ring must not be clipped: every coordinate sits in the viewBox."""
    root = ET.parse(SVG).getroot()
    size = float(root.get("viewBox").split()[2])

    numbers: list[float] = []
    for element in _elements():
        for attribute in ("cx", "cy", "r", "x", "y", "width", "height", "stroke-width"):
            value = element.get(attribute)
            if value is not None:
                numbers.append(float(value))
        path = element.get("d")
        if path is not None:
            numbers.extend(float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", path))

    assert numbers
    assert all(0.0 <= value <= size for value in numbers)


def test_flatpak_manifest_installs_the_symbolic_icon() -> None:
    manifest = MANIFEST.read_text(encoding="utf-8")

    assert "path: icons" in manifest and "dest: icons" in manifest
    assert (
        "install -Dm644 icons/io.github.crhy.voxa-symbolic.svg "
        "/app/share/icons/hicolor/scalable/symbolic/apps/io.github.crhy.voxa-symbolic.svg"
    ) in manifest


def test_flatpak_manifest_still_installs_the_colour_icon_unchanged() -> None:
    """The app grid keeps the full-colour medallion; only menus and panels change."""
    manifest = MANIFEST.read_text(encoding="utf-8")

    assert (
        "install -Dm644 icons/io.github.crhy.voxa.png "
        "/app/share/icons/hicolor/256x256/apps/io.github.crhy.voxa.png"
    ) in manifest
    # Flatpak never exports a voxa.png: the app id is the only name that reaches the host.
    assert "/apps/voxa.png" not in manifest


def test_desktop_entry_keeps_the_colour_icon_for_the_app_grid() -> None:
    desktop = DESKTOP.read_text(encoding="utf-8")

    assert re.search(r"^Icon=io\.github\.crhy\.voxa$", desktop, re.MULTILINE)
    assert "symbolic" not in desktop
    # The rename marker from voice2textai must survive (issue #7 section 22).
    assert "X-Flatpak-RenamedFrom=io.github.crhy.voice2textai.desktop;" in desktop


def test_desktop_entry_still_validates() -> None:
    validator = shutil.which("desktop-file-validate")
    if validator is None:
        return

    result = subprocess.run([validator, str(DESKTOP)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


# Issue #23 follow-up (task vc23): MATE's brisk menu asks hicolor for a 16-32 px
# icon and never looks in the symbolic folder, so the small hicolor PNGs themselves
# become the two-tone drawing. 48 and up stay the colour microphone.

MENU_SVG = ROOT / "icons" / "io.github.crhy.voxa-menu.svg"
MENU_SIZES = (16, 22, 24, 32)
LARGE_SIZES = (48, 64, 128, 256, 512)


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(value: int) -> float:
        c = value / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(value) for value in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    lighter, darker = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_menu_svg_is_two_tone_with_explicit_colours() -> None:
    """The menu drawing carries its own tones: a light mark on a dark disc."""
    assert MENU_SVG.is_file()
    text = MENU_SVG.read_text(encoding="utf-8")
    assert "currentColor" not in text
    assert len(set(re.findall(r"#[0-9a-fA-F]{6}\b", text))) == 2


def _opaque_pixels(size: int):
    import numpy as np
    from PIL import Image

    path = ROOT / "icons" / "hicolor" / f"{size}x{size}" / "apps" / "io.github.crhy.voxa.png"
    assert path.is_file(), f"missing {path}"
    image = Image.open(path).convert("RGBA")
    assert image.size == (size, size), f"{path} is {image.size}, not {size}x{size}"

    pixels = np.asarray(image)
    return pixels[pixels[:, :, 3] >= 128][:, :3].astype(int)


def test_small_menu_pngs_are_two_tone_and_contrasty() -> None:
    """At most two main tones besides smoothed edges; mark against disc at least 7:1."""
    import numpy as np

    for size in MENU_SIZES:
        opaque = _opaque_pixels(size)
        keys = opaque[:, 0] * 65536 + opaque[:, 1] * 256 + opaque[:, 2]
        values, counts = np.unique(keys, return_counts=True)
        top = np.argsort(counts)[::-1][:2]

        tones = []
        for index in top:
            value = int(values[index])
            tones.append((value // 65536, (value // 256) % 256, value % 256))
        dark, light = sorted(tones, key=_relative_luminance)

        assert _relative_luminance(dark) < 0.2, f"{size}px disc is not dark: {dark}"
        assert _relative_luminance(light) > 0.5, f"{size}px mark is not light: {light}"
        assert _contrast_ratio(dark, light) >= 7.0, f"{size}px contrast is too low"
        assert counts[top[0]] >= 4 and counts[top[1]] >= 4, f"{size}px tones are not main"

        # Every other opaque pixel is a smoothed edge: a blend between the two tones.
        assert opaque.min(axis=0).tolist() >= [channel - 4 for channel in dark]
        assert opaque.max(axis=0).tolist() <= [channel + 4 for channel in light]


def test_large_menu_pngs_stay_the_colour_microphone() -> None:
    """48 and up keep the shipped colour medallion, byte for byte."""
    for size in LARGE_SIZES:
        shipped = (ROOT / "icons" / "hicolor" / f"{size}x{size}" / "apps" / "io.github.crhy.voxa.png")
        master = ROOT / "icons" / f"io.github.crhy.voxa-{size}.png"
        assert shipped.read_bytes() == master.read_bytes(), f"{size}px changed"


def test_manifest_installs_every_menu_size_including_22() -> None:
    manifest = MANIFEST.read_text(encoding="utf-8")
    for size in MENU_SIZES + LARGE_SIZES:
        assert (
            f"/app/share/icons/hicolor/{size}x{size}/apps/io.github.crhy.voxa.png" in manifest
        ), f"manifest does not install {size}x{size}"
