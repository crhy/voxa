"""Issue #197 finding 2: dictation must never type in the wrong window.

The partial callback used to go live while the asynchronous destination switch was
still running, so the keystrokes landed in whichever window happened to have focus -
and a failed switch left dictation active over the wrong window. This guard holds
every edit until the requested window is confirmed, tracks that window's identity,
and pauses the run when focus moves away before an edit runs: an unrelated window
receives no keystrokes at all.

Pure logic: ``active_window_id`` and ``drain`` are injected, so tests need neither X
nor a window. ``drain`` replays what :meth:`take` returns - the window wires it to
the live dictation worker.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable

#: How often the watcher checks a paused run for focus coming back.
_POLL_SECONDS = 0.2


class DictationFocusGuard:
    """Holds a dictation run's edits until the destination window is confirmed.

    Lifecycle: :meth:`begin` marks the destination switch in flight, :meth:`confirm`
    records the confirmed window's identity and releases the held edits, :meth:`fail`
    retires the run for good, :meth:`close` ends it. While the run is held, every
    :meth:`hold` queues an edit; the watcher resumes a run paused by a focus change
    on its own, with no further call from the user.
    """

    def __init__(
        self,
        active_window_id: Callable[[], str],
        drain: Callable[[], None],
    ) -> None:
        self._active = active_window_id
        self._drain_cb = drain
        self._lock = threading.Lock()
        self._buffer: deque[tuple[str, tuple]] = deque()
        self._batch: deque[tuple[str, tuple]] = deque()
        self._confirmed: str | None = None
        self._pending = False  # the destination switch is in flight
        self._failed = False  # the switch failed: this run is retired
        self._closed = False
        self._draining = False
        self._stop = threading.Event()
        self._watcher = threading.Thread(
            target=self._watch, name="dictation-focus-guard", daemon=True
        )
        self._watcher.start()

    # -- run lifecycle ---------------------------------------------------------

    def begin(self) -> None:
        """The destination switch is in flight: hold everything until confirmed."""
        with self._lock:
            if self._closed:
                return
            self._pending = True

    def confirm(self) -> None:
        """The destination window has focus: record its identity and release the hold."""
        with self._lock:
            if self._closed or self._failed:
                return
            self._confirmed = self._active()
            self._pending = False
        self._maybe_drain()

    def fail(self) -> None:
        """The switch failed: drop the held edits and retire this run for good."""
        with self._lock:
            self._failed = True
            self._pending = False
            self._buffer.clear()
            self._batch.clear()

    def close(self) -> None:
        """End the run: the watcher stops and nothing is ever drained again."""
        with self._lock:
            self._closed = True
            self._buffer.clear()
            self._batch.clear()
        self._stop.set()

    # -- editing ---------------------------------------------------------------

    def ready(self) -> bool:
        """True when an edit may run: no switch in flight and focus is on the confirmed window."""
        with self._lock:
            return self._ready_locked()

    def _ready_locked(self) -> bool:
        if self._closed or self._failed or self._pending:
            return False
        return self._confirmed is None or self._active() == self._confirmed

    def hold(self, op: str, *args: object) -> None:
        """Queue one edit; it runs as soon as the run is ready, else the watcher holds it."""
        with self._lock:
            if self._closed or self._failed:
                return
            self._buffer.append((op, args))
        self._maybe_drain()

    def take(self) -> list[tuple[str, tuple]]:
        """The held edits: what the drain callback replays, or what is still queued."""
        with self._lock:
            return list(self._batch) if self._draining else list(self._buffer)

    # -- draining --------------------------------------------------------------

    def _maybe_drain(self) -> None:
        while True:
            with self._lock:
                if self._draining or not self._buffer or not self._ready_locked():
                    return
                self._batch, self._buffer = self._buffer, deque()
                self._draining = True
            try:
                self._drain_cb()
            finally:
                with self._lock:
                    self._batch = deque()
                    self._draining = False

    def _watch(self) -> None:
        """Resume a paused run by itself when focus returns - no further call needed."""
        while not self._stop.wait(_POLL_SECONDS):
            with self._lock:
                if self._closed or self._failed or not self._buffer:
                    continue
            self._maybe_drain()