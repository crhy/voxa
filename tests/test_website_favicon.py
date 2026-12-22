"""The built website must contain every icon its page links to (#209)."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_build_ships_every_linked_icon(tmp_path):
    for name in ("website", "icons", "docs/screenshots"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("dist"))
    shutil.copy(ROOT / "logo.png", tmp_path)
    subprocess.run(["bash", str(tmp_path / "website/build.sh")], check=True, timeout=60)
    dist = tmp_path / "website/dist"
    icons = re.findall(r'<link rel="(?:icon|apple-touch-icon)" href="/([^"]+)"', (dist / "index.html").read_text())
    assert "favicon.ico" in icons  # browsers also ask for this path by themselves
    for icon in icons:
        assert (dist / icon).stat().st_size > 0
