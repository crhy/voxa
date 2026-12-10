"""Scripted listening helpers (issue #130), kept out of window.py's line budget.

The scripted start/stop that live tests drive, and the listening.json state file
that records what the Active button really did. MainWindow inherits these; they
use only MainWindow state.
"""

from __future__ import annotations

import logging

from . import listening as listening_state

log = logging.getLogger(__name__)


class ScriptedListeningMixin:
    def _write_listening_state(self, active: bool, reason: str = "") -> None:
        """Record the real listening state for scripted live runs (issue #130).

        Written from the same code path the Active button uses, on every change, so
        `gapplication action io.github.crhy.voxa start-listening` and the VoxaTest
        preflight read the same truth the button leaves behind. Never breaks the button.
        """
        try:
            listening_state.write_state(listening_state.default_path(), active, reason)
        except OSError as exc:
            log.warning("could not write the listening state file: %s", exc)

    def scripted_start_listening(self) -> None:
        """The scripted twin of pressing Active (issue #130): the whole button path.

        Same checks: if the brain or the mic is not ready this does not fake listening -
        start_conversation_mode says why and the listening state file carries the reason.
        """
        self._on_shell_active()

    def scripted_stop_listening(self) -> None:
        """The scripted twin of turning listening off (issue #130): the same kill switch."""
        self.assistant.go_offline()