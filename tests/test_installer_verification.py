"""#132: the old pinned-script-to-root-shell path is gone from the code.

The root-shell installer, its digest check, stdin feeder, and pin tool were
removed with choice (a); only checked names remain useful here. Everything
that tested the removed machinery went with it.
"""

from __future__ import annotations

from pathlib import Path

from voxa import installer, ollama_update

ROOT = Path(__file__).resolve().parents[1]


def test_root_shell_install_path_is_removed() -> None:
    for name in (
        "install_ollama",
        "_privileged_shell_command",
        "_feed_stdin",
        "_fetch_install_script",
        "verify_install_script",
        "PINNED_SCRIPT_DIGESTS",
        "INSTALL_SCRIPT_URL",
        "script_digest",
    ):
        assert not hasattr(installer, name), f"removed root-shell path still has {name}"
    assert not hasattr(ollama_update, "run_choice_a")
    assert not (ROOT / "tools" / "pin_ollama_installer.py").exists()
