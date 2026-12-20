"""The assistant controller: ACTIVE and OFFLINE as a real, testable kill switch.

This module is GTK-free and starts nothing at import or construction. The window
wires it to the real services through ``ControllerPorts``; tests wire it to fakes.

Two ideas make OFFLINE trustworthy:

* **Generations.** Every activation and every ``go_offline`` bumps
  ``AssistantModel.generation``. Async work (a queued microphone callback, a
  transcription, a model reply, a speech-finished notification) captures
  ``controller.token()`` when it starts and reports back through the event
  methods below with that token. Once the generation moves on, a late callback is
  ignored, so it can never revive listening, restart work, or move the assistant
  out of OFFLINE.
* **Every stop is attempted.** ``go_offline`` calls each stop port inside its own
  try/except, so one failing service cannot leave the microphone or speech running,
  and it checks afterwards that the microphone really is inactive.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from .ui.state import AssistantModel, AssistantState, VoxaTask

log = logging.getLogger(__name__)

#: States in which a reply (or a request that will not produce one) can finish.
_REPLY_IN_PROGRESS = frozenset({AssistantState.THINKING, AssistantState.SPEAKING, AssistantState.WORKING})

OFFLINE_CONFIRMED = "Offline — microphone off"
OFFLINE_UNCONFIRMED = "Offline — microphone may still be active"
#: shown the moment OFFLINE is pressed, while the slow stops finish off the UI thread
OFFLINE_STOPPING = "Offline — stopping…"


@dataclass(slots=True)
class ControllerPorts:
    """The side effects the controller may perform, supplied by the window (or a test)."""

    #: Start microphone capture and wake-word monitoring; raise on failure (no microphone...).
    start_listening: Callable[[], None]
    #: Stop microphone capture, wake-word monitoring and any dictation.
    stop_listening: Callable[[], None]
    stop_speech: Callable[[], None]
    #: Abort the in-flight model request, where supported.
    cancel_inference: Callable[[], None]
    #: True while any microphone capture is still running.
    microphone_active: Callable[[], bool]


class AssistantController:
    def __init__(self, model: AssistantModel, ports: ControllerPorts) -> None:
        self.model = model
        self.ports = ports
        # Identifies the spoken reply in progress. Barge-in and abandoning a request
        # advance it, so the "speech finished" notification of an interrupted reply
        # can never be mistaken for the end of a newer one.
        self._reply_id = 0

    # ------------------------------------------------------------ session tokens

    def token(self) -> int:
        """Capture this when starting async work; hand it back with the result."""
        return self.model.generation

    def accepts(self, token: int) -> bool:
        """True only while ACTIVE and only for work started in the current generation."""
        return token == self.model.generation and self.model.state is not AssistantState.OFFLINE

    @property
    def is_active(self) -> bool:
        return self.model.state is not AssistantState.OFFLINE

    @property
    def is_paused(self) -> bool:
        return self.model.state is AssistantState.PAUSED

    @property
    def reply_in_progress(self) -> bool:
        """True while a reply - or a request that will produce one - is in flight.

        Issue #143 (task vrel23): the spoken cancel/stop and pause paths ask this
        before they signal INTERRUPTED - an interruption that cut off nothing says
        nothing.
        """
        return self.model.state in _REPLY_IN_PROGRESS

    # ------------------------------------------------------------- ACTIVE / OFFLINE

    def activate(self) -> bool:
        """ACTIVE: start listening. Returns False (and ends up OFFLINE) if that fails."""
        if self.is_active:
            return True
        generation = self.model.bump_generation()
        try:
            self.ports.start_listening()
        except Exception as exc:  # noqa: BLE001 - platform boundary (audio, whisper, ...)
            log.warning("could not start listening: %s", exc)
            self._stop_quietly(self.ports.stop_listening, "stop_listening")
            self.model.set_state(AssistantState.ERROR, str(exc) or "Could not start listening", generation=generation)
            self.model.set_state(AssistantState.OFFLINE, "Offline", generation=generation)
            return False
        return self.model.set_state(AssistantState.READY, "", generation=generation)

    def go_offline(self) -> bool:
        """OFFLINE: the kill switch. Safe in any state, any number of times.

        Returns True when the microphone is confirmed inactive afterwards.
        """
        self.go_offline_now()
        return self.finish_offline()

    def go_offline_now(self) -> None:
        """The instant half of OFFLINE: everything already in flight becomes
        stale and the model shows OFFLINE now. Fast enough to run on the UI
        thread when the button is pressed; :meth:`finish_offline` does the
        slow stops (thread joins, server stop, audio teardown) afterwards,
        off the UI thread.
        """
        self.model.bump_generation()
        self.model.set_state(AssistantState.OFFLINE, OFFLINE_STOPPING)

    def finish_offline(self) -> bool:
        """The slow half of OFFLINE: every stop is attempted, then the microphone
        is checked. Safe off the UI thread: :class:`AssistantModel` is thread-safe
        and the shell re-applies state changes on idle.
        """
        self._stop_quietly(self.ports.stop_listening, "stop_listening")
        self._stop_quietly(self.ports.stop_speech, "stop_speech")
        self._stop_quietly(self.ports.cancel_inference, "cancel_inference")
        self._cancel_tasks()

        confirmed = not self._microphone_active()
        if not confirmed:
            self._stop_quietly(self.ports.stop_listening, "stop_listening (retry)")
            confirmed = not self._microphone_active()
        if not confirmed:
            log.warning("OFFLINE: the microphone still reports as active")
        # The generation guard: if the user went ACTIVE again while these stops
        # ran, their confirmation must not overwrite the newer state.
        self.model.set_state(
            AssistantState.OFFLINE,
            OFFLINE_CONFIRMED if confirmed else OFFLINE_UNCONFIRMED,
            generation=self.model.generation,
        )
        return confirmed

    # ---------------------------------------------------------------- PAUSED

    def pause(self) -> bool:
        """PAUSED: switched on but ignoring everything except the wake word. Stops speech."""
        if self.is_paused:
            return True
        # The generation is NOT bumped: the listening session must stay valid, or the wake word that is
        # supposed to end the pause would be thrown away as a stale callback.
        self._stop_quietly(self.ports.stop_speech, "stop_speech")
        return self.model.set_state(AssistantState.PAUSED, "")

    def resume(self) -> bool:
        """PAUSED -> READY: continue. Returns False when not paused or the move is refused."""
        if not self.is_paused:
            return False
        return self.model.set_state(AssistantState.READY, "")

    # ---------------------------------------------------------------- pipeline events
    # Each takes the token captured when the work started and returns False when the
    # event was ignored (stale generation, OFFLINE, or a transition the policy forbids).

    def wake(self, token: int) -> bool:
        self._resume_if_error(token)
        return self._apply(token, AssistantState.LISTENING)

    def prompt_accepted(self, token: int, detail: str = "") -> bool:
        self._resume_if_error(token)
        return self._apply(token, AssistantState.THINKING, detail)

    def reply_started(self, token: int) -> bool:
        """Voxa starts speaking. Pass ``current_reply()`` back to ``reply_finished`` later."""
        applied = self._apply(token, AssistantState.SPEAKING)
        if applied:
            self._reply_id += 1
        return applied

    def current_reply(self) -> int:
        """The id of the reply in progress; capture it when speech starts."""
        return self._reply_id

    def reply_finished(self, token: int, waiting_for_prompt: bool = False, reply_id: int | None = None) -> bool:
        """The reply (or the request that produced no reply) is over.

        Ignored unless a reply is actually in progress (THINKING, SPEAKING or WORKING), and,
        when ``reply_id`` is given, unless it is still the current reply. A reply the user
        talked over ended at the barge-in, so its late completion notification must neither
        pull the assistant back to READY while it listens, nor cut short a newer request.
        """
        if reply_id is not None and reply_id != self._reply_id:
            return False
        if self.model.state not in _REPLY_IN_PROGRESS:
            return False
        return self._apply(token, AssistantState.LISTENING if waiting_for_prompt else AssistantState.READY)

    def barge_in(self, token: int) -> bool:
        """The user talked over Voxa: SPEAKING -> LISTENING, and the interrupted reply goes stale."""
        if self.model.state is not AssistantState.SPEAKING:
            return False
        applied = self._apply(token, AssistantState.LISTENING)
        if applied:
            self._reply_id += 1
        return applied

    def abandon(self, token: int) -> bool:
        """The request or reply was cancelled (a spoken "cancel"): back to READY, still ACTIVE."""
        if not self.accepts(token):
            return False
        self._reply_id += 1
        if self.model.state in (AssistantState.READY, AssistantState.ERROR):
            return self.model.state is AssistantState.READY or self.model.set_state(
                AssistantState.READY, generation=token
            )
        return self._apply(token, AssistantState.READY)

    def failed(self, token: int, detail: str) -> bool:
        return self._apply(token, AssistantState.ERROR, detail)

    def recover(self, token: int) -> bool:
        """ERROR -> READY. A no-op when the assistant is not in ERROR or has gone OFFLINE."""
        if self.model.state is not AssistantState.ERROR:
            return False
        return self._apply(token, AssistantState.READY)

    # ------------------------------------------------------------------------ tasks

    def begin_task(self, title: str, detail: str = "") -> VoxaTask | None:
        """Start visible work. Refused (None) while OFFLINE: no new work begins offline."""
        if not self.is_active:
            return None
        task = self.model.add_task(title, detail)
        return self.model.start_task(task.id)

    # ---------------------------------------------------------------------- internals

    def _resume_if_error(self, token: int) -> None:
        """The user acting again ends a brief ERROR: it must not swallow the next request."""
        if self.model.state is AssistantState.ERROR and self.accepts(token):
            self.model.set_state(AssistantState.READY, generation=token)

    def _apply(self, token: int, state: AssistantState, detail: str = "") -> bool:
        if not self.accepts(token):
            return False
        return self.model.set_state(state, detail, generation=token)

    def _cancel_tasks(self) -> None:
        for task in self.model.active_tasks() + self.model.todo_tasks():
            try:
                self.model.cancel_task(task.id)
            except (KeyError, ValueError):  # finished or removed in the meantime
                continue

    def _microphone_active(self) -> bool:
        try:
            return bool(self.ports.microphone_active())
        except Exception:  # noqa: BLE001 - an unreadable probe must not look like "confirmed off"
            log.exception("microphone_active probe failed")
            return True

    @staticmethod
    def _stop_quietly(action: Callable[[], None], name: str) -> None:
        try:
            action()
        except Exception:  # noqa: BLE001 - one failing service must not stop the others
            log.exception("OFFLINE: %s failed", name)
