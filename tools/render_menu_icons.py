#!/usr/bin/env python3
"""Render the two-tone menu icon (issue #23) into the small hicolor sizes.

MATE's brisk menu asks the icon theme for a 16-32 px icon and never looks in the
symbolic folder, so the small hicolor PNGs themselves carry the two-tone drawing:
a light mark on a dark filled disc with a thin light ring. Usage:

    render_menu_icons.py

Renders ``icons/io.github.crhy.voxa-menu.svg`` with rsvg-convert at 16, 22, 24 and
32 px - vector at each size, never a scaled-down master - and writes
``icons/hicolor/<size>x<size>/apps/io.github.crhy.voxa.png``. The 48 and larger
sizes keep the colour microphone and are not touched.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "icons" / "io.github.crhy.voxa-menu.svg"
SIZES = (16, 22, 24, 32)


def main() -> None:
    for size in SIZES:
        out = ROOT / "icons" / "hicolor" / f"{size}x{size}" / "apps" / "io.github.crhy.voxa.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "/usr/bin/rsvg-convert",
                "--width", str(size),
                "--height", str(size),
                str(SVG),
                "--output", str(out),
            ],
            check=True,
        )
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()