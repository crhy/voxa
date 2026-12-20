"""Crash tracebacks land next to the listening state (issue #188, task vdict7).

The field SIGSEGVs of 2026-12-19 arrived without symbols: the Flatpak build has
no debug symbols and the crash died before anything could be read. faulthandler
turns every future crash into a Python traceback in crash.log, beside
listening.json, written while the interpreter is still intact - before it starts
tearing the native libraries down. Pure Python, no GTK: the startup path and the
tests both use it. Enabling is never allowed to break the start: when the state
directory is not writable the default stderr dump stays.
"""

from __future__ import annotations

import faulthandler
import os
from pathlib import Path

from . import listening

__all__ = ["crash_log_path", "enable_crash_log"]

# The open file must outlive the call: faulthandler writes to the handle for the
# rest of the process, and garbage collection would close it.
_handle = None


def crash_log_path(environ: dict[str, str] | None = None) -> Path:
    """Where the crash log lives: beside the listening state file."""
    env = os.environ if environ is None else environ
    return listening.default_path(env).parent / "crash.log"


def enable_crash_log(environ: dict[str, str] | None = None) -> Path | None:
    """Point faulthandler at crash.log and return its path, or None when the
    state directory is not writable (the default stderr dump then stays)."""
    global _handle
    path = crash_log_path(environ)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _handle = path.open("a", encoding="utf-8")
        faulthandler.enable(file=_handle, all_threads=True)
    except OSError:
        faulthandler.enable()
        return None
    return path