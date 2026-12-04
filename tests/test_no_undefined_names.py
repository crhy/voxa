"""Every name Voxa uses must be defined: ruff F821 over the whole package.

A merge on 2026-12-02 dropped imports from preferences_mixin.py; the
hardware-detect thread then died with NameError at start-up, the model list
never filled in, and every Preferences save stopped half way (wakelabel).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ruff_main = pytest.importorskip("ruff.__main__")

ROOT = Path(__file__).resolve().parents[1]


def test_no_undefined_names() -> None:
    result = subprocess.run(
        [ruff_main.find_ruff_bin(), "check", "--select", "F821", "--output-format=concise", "voxa", "voxa.py"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
