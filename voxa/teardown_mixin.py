"""Teardown helpers for OFFLINE and stopping capture (vx13), kept out of window.py's line budget.

OFFLINE flips the interface at once; the slow stops (threads, servers, audio) run off the GTK
thread. MainWindow inherits these; they use only MainWindow state.
"""

from __future__ import annotations

import threading
import time

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib  # noqa: E402

from .agent.tools import compiz  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402

# Issue #188: the threads whose work runs in native libraries (CTranslate2,
# GStreamer, onnxruntime). The window close must have all of them finished
# before the interpreter starts finalizing, or the field SIGSEGV comes back -
# a crash with no symbols, in the middle of teardown.
NATIVE_WORKER_PREFIXES = (
    "conversation-worker",
    "dictation-partial",
    "pause-transcription",
    "early-check",
    "dictation-worker",
    "whisper-load",
    "whisper-benchmark",
)
# The shared bound on how long the close waits for the workers above: a stop
# path has already set their stop events, so this only waits for work in flight.
CLOSE_WORKER_JOIN_SECONDS = 5.0


class TeardownMixin:
    def _finish_offline_teardown(self) -> None:
        """The slow half of the OFFLINE button, off the GTK main thread. Nothing
        here touches a widget; the interface bits go back on idle at the end."""
        compiz.stop_spin()
        self.assistant.finish_offline()  # mic + wake monitor, speech, the running request
        if self.listening:
            self._stop_dictation_capture()
        if self.conversation_active or self.conversation is not None:
            self._stop_conversation_capture()
        self._stop_external_dictation()
        getattr(self, "_welcome_cancel", threading.Event()).set()
        self._issue_flow = None
        self._save_flow = None
        self._mail_flow = None
        self._stop_ai_server_async()
        if self._installing:
            self._install_cancel.set()
        self._query.stop_model_loading()
        self._live_reset_services()
        self._offline_teardown_running = False
        idle(self._offline_teardown_widgets)

    def _offline_teardown_widgets(self) -> bool:
        self._listening_stop_widgets()
        self._live_face_clear()
        self.ask_button.set_sensitive(True)
        self._set_status("Stopped.")
        return False

    def _listening_stop_widgets(self) -> bool:
        self._reset_dictation_controls()
        self._reset_conversation_controls()
        return False

    def _live_reset_services(self) -> None:
        """The socket half of ``_live_reset``: no widgets, safe off the GTK thread.
        An unresponsive face server must not hold the OFFLINE button."""
        self._live_playback_buffer = None
        if self._live_client is not None:
            self._live_client.cancel()

    def _live_face_clear(self) -> bool:
        shell = getattr(self, "shell", None)
        if shell is not None:
            shell.show_live_frames(None)
            shell.show_idle_clip(None)
        return False

    def _stop_dictation_capture(self) -> None:
        """What a Dictate session owns, with no widgets: safe to run off the GTK
        thread, which is where OFFLINE does its slow teardown (vx13)."""
        self.audio.stop()
        self._release_echo_owner()
        if self.dictation is not None:
            self.dictation.stop()
            self.dictation = None
        self.listening = False
        self._remove_level_source()

    def _reset_dictation_controls(self) -> None:
        self.record_button.set_label("Dictate")
        self.record_button.remove_css_class("destructive-action")
        if self.record_button.get_active():
            self.record_button.set_active(False)
        self.conversation_button.set_sensitive(True)
        self.level.set_value(0)
        self._set_status("Ready")

    def _stop_conversation_capture(self) -> None:
        """The conversation pipeline's services, with no widgets: safe to run off
        the GTK thread, which is where OFFLINE does its slow teardown (vx13)."""
        self.audio.stop()
        self._release_echo_owner()
        if self.conversation is not None:
            self.conversation.stop()
            self.conversation.unmute()
            self.conversation = None
        self.conversation_active = False
        # A reply may still be playing: speech.stop() fires no callbacks, so
        # the mute/barge-in state is reset explicitly here.
        self.speech.stop()
        self._live_reset_services()
        self._note_reply_end()
        if self._query.pending_user_generation is not None:
            self._conversation_history.drop_last()
        self._query.pending_user_generation = None
        self.query_cancel.set()
        self._query_generation += 1
        self._remove_level_source()

    def _reset_conversation_controls(self) -> None:
        self.conversation_button.set_label("Conversation")
        self.conversation_button.remove_css_class("destructive-action")
        if self.conversation_button.get_active():
            self.conversation_button.set_active(False)
        self.record_button.set_sensitive(True)
        self.level.set_value(0)
        self._live_face_clear()
        self._set_status("Ready")

    def _remove_level_source(self) -> None:
        """Stop the 50 ms level timer. GLib source removal is thread-safe; the
        widgets are left for the callers that may still be on the GTK thread."""
        if self._level_source:
            GLib.source_remove(self._level_source)
            self._level_source = 0
        self._latest_level = 0.0

    def _release_echo_owner(self) -> None:
        """Issue #157 (vrel4b): a stopped session gives up the echo path.

        ``AudioCapture.stop()`` releases the pipeline's claim, but the canceller the
        session built (``self.audio.canceller``) outlives every reference the window
        drops - GLib idles and threads keep it alive, and with it the weakref claim
        in ``anc``. Release it here so the next claim does not fail on an owner that
        belongs to a session that is already gone. Test windows install stub audio
        objects, which is why the release lives at window level too."""
        release = getattr(getattr(self.audio, "canceller", None), "close", None)
        if release is not None:
            release()

    def _join_native_workers(self) -> None:
        """Issue #188: the close must not race the native workers. The stop
        paths have already asked them to end (the stop events are set); this
        only waits for the ones still running native code, under one shared
        deadline so a stuck worker can never hold the window's close."""
        deadline = time.monotonic() + CLOSE_WORKER_JOIN_SECONDS
        current = threading.current_thread()
        for thread in threading.enumerate():
            if thread is current or not thread.name.startswith(NATIVE_WORKER_PREFIXES):
                continue
            thread.join(max(0.0, deadline - time.monotonic()))

    def _release_whisper_models(self) -> None:
        """Issue #188: give up the loaded CTranslate2 models - and with them
        the CUDA contexts - before the interpreter finalizes. Only after
        ``_join_native_workers``: no thread may still be reading the models."""
        for service in (getattr(self, "whisper", None), getattr(self, "wake_whisper", None)):
            release = getattr(service, "release", None)
            if release is not None:
                release()
