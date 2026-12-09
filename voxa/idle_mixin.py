"""Idle-motion lifecycle for the High face (vx29), kept out of window.py's line budget.

The 500 ms focus timer that shows the floating head also drives the idle clip: while the High
face is silent the server pre-renders one gentle head-sway-plus-blink clip and the renderer loops
it against its own wall clock, so an idle face keeps moving at no GPU cost.  MainWindow inherits
these; they use only MainWindow state.
"""

from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

# Consecutive silent 500 ms ticks (~2 s) before the idle clip is requested lazily, so the GPU is
# left to a reply that is already under way rather than spent on idle motion.
IDLE_SILENCE_TICKS = 4


class IdleMotionMixin:
    # Lifecycle state, declared here so the mixin needs no __init__ of its own; MainWindow's
    # first _idle_reconcile() turn shadows them with per-instance values.
    _idle_character: str | None = None
    _idle_silent_ticks = 0

    def _sync_window_focus(self) -> bool:
        """Show the focus pop-up whenever the window manager reports the window unfocused."""
        if self._closing:
            return False
        popup = self.shell.focus_window
        focused = any(w.is_active() for w in Gtk.Window.list_toplevels() if w is not popup)
        self.shell.set_window_focus(focused)
        self._idle_reconcile()
        return True

    def _idle_reconcile(self) -> None:
        """Keep a loopable idle clip ready for the silent High face, and drop it when it is not.

        Runs on the 500 ms focus timer.  It asks the face server for the clip once the silence has
        settled, hands the finished clip to the renderer as soon as it exists, and clears it the
        moment High is switched off, the character changes, the voice is out or the face server
        goes away.  ``available()`` is deliberately not called here: its reconnect path can block
        the GTK thread for the whole connect timeout, so the connection is checked with the
        non-blocking ``connected`` flag and a request simply fails fast while the server is down.
        """
        shell = getattr(self, "shell", None)
        if shell is None:
            return
        client = self._live_client
        character = (self.settings.character_id or "") if self.settings.face_mode == "live" else ""
        if character != self._idle_character:
            # High switched off or a different character selected: drop the clip and restart the
            # silence count for whoever is selected now.
            self._idle_character = character
            self._idle_silent_ticks = 0
            shell.show_idle_clip(None)
        if character == "" or client is None:
            return
        if not client.connected:
            # The face server is gone: the silent face falls back to the still portrait exactly
            # like the speaking one does, and a clip a server that is no longer there rendered
            # must not loop for ever.  The client keeps a completed clip for a reconnect.
            self._idle_silent_ticks = 0
            shell.show_idle_clip(None)
            return
        if self.speech.position() > 0.0:
            # The voice is out: leave the GPU to the reply and wait for a pause before moving.
            self._idle_silent_ticks = 0
            return
        self._idle_silent_ticks += 1
        clip = client.idle_clip()
        if clip is not None and clip.character == character:
            # show_idle_clip is a no-op once this exact clip is already on the face.
            shell.show_idle_clip(clip)
            return
        if self._idle_silent_ticks >= IDLE_SILENCE_TICKS and not client.idle_inflight():
            client.request_idle_clip(character)