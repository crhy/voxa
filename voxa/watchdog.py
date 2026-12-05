"""Why Voxa's window goes grey (crhy/voxa#134): the GTK main loop stopped running.

The "grayscale lockup" in the report is a window that has stopped responding: the
compositor greys it out because nothing on the GTK main thread answers input or
draws. The window greys out, but the code that blocked the thread is never named,
so the lockup cannot be reproduced from the outside.

This is the missing instrument. A daemon thread watches how late the main loop's
heartbeat runs; when it lags by more than a threshold (default 200 ms, the point
past which GTK stops answering input), it reads the main thread's Python stack and
writes it to barge.log, beside the barge-in trace. A stall leaves its own stack
behind, so the next greyed-out window says exactly what was running on the thread.

Pure Python by design: the detection in :class:`MainLoopWatchdog` imports no GTK and
is unit-tested on a thread that blocks. The GTK wiring lives in
:func:`start_watchdog`, which only touches gi when it is actually installed.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("voxa.watchdog")

__all__ = ["MainLoopWatchdog", "barge_log_path", "start_watchdog"]

# A main-loop tick that lands this late is a stall: GTK has stopped processing input
# and the window is on its way to greying out. Measured on a responsive Voxa, the
# heartbeat lands within a few ms of this; the 200 ms block is the desktop's own
# "not responding" threshold, so we log the same thing the window manager greys on.
STALL_SECONDS = 0.2
# How often the watchdog samples. Half the stall threshold: a 200 ms stall is seen
# after at most two samples, and the sampled stack is close enough to the stall.
SAMPLE_SECONDS = 0.1


def barge_log_path() -> Path:
    """The barge.log the watchdog and window's barge-in trace share."""
    from .agent.actionlog import default_path

    return default_path().with_name("barge.log")


def main_thread_stack(main_thread_id: int) -> str:
    """The main thread's Python stack right now, or "" when it is not running.

    A thread blocked in a C call (a subprocess, a lock, GTK rendering) still shows
    the Python frame that entered it, which names the offender well enough to fix it.
    """
    frame = sys._current_frames().get(main_thread_id)
    if frame is None:
        return ""
    return "".join(traceback.format_stack(frame)).rstrip()


class MainLoopWatchdog:
    """Logs a block of the GTK main thread longer than *stall* seconds, with its stack.

    The main loop must call :meth:`beat` on every pass (a GLib timeout does this in
    the app). The watchdog thread samples the main thread's stack every *sample*
    seconds; when the interval since the last beat reaches *stall* it has caught the
    loop mid-block, so it reports the stack it just sampled exactly once per stall.
    """

    def __init__(
        self,
        *,
        main_thread_id: int | None = None,
        stall: float = STALL_SECONDS,
        sample: float = SAMPLE_SECONDS,
        report: Callable[[str, float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        stack: Callable[[int], str] = main_thread_stack,
    ) -> None:
        self._main_thread_id = main_thread_id if main_thread_id is not None else threading.main_thread().ident
        self.stall = stall
        self.sample = sample
        self._clock = clock
        self._stack = stack
        self._report = report if report is not None else self._log_report
        self._beat = clock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stalls = 0

    # -- the heartbeat the main loop keeps up -----------------------------------

    def beat(self) -> bool:
        """Stamp the main loop as alive. Returns False so a GLib timeout never repeats itself."""
        self._beat = self._clock()
        return False

    def _lag(self, now: float) -> float:
        return now - self._beat

    def _log_report(self, stack: str, duration: float) -> None:
        """Append one stall line to barge.log; tracing must never break the loop it watches."""
        try:
            path = barge_log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 300_000:
                path.write_text("", encoding="utf-8")
            one_line = " | ".join(line.strip() for line in stack.splitlines()) or "<no python frame>"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"{time.strftime('%H:%M:%S')} mainloop_stall duration={duration:.3f}s stack={one_line}\n"
                )
        except Exception as exc:  # noqa: BLE001 - a logging failure must never stop the assistant
            log.warning("watchdog could not write barge.log: %s", exc)

    # -- the watchdog thread ----------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.beat()
        self._thread = threading.Thread(target=self._run, name="mainloop-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        # A stall is one episode: reported once when it first crosses the threshold,
        # not on every sample. The only thing that ends an episode is the main loop
        # actually beating (beat() moves self._beat); a stuck loop leaves it fixed,
        # so the same fixed beat value is never reported twice.
        reported_beat = None
        while not self._stop.is_set():
            if self._stop.wait(self.sample):
                break
            beat = self._beat
            duration = self._clock() - beat
            if duration >= self.stall and beat != reported_beat:
                reported_beat = beat
                self.stalls += 1
                try:
                    self._report(self._stack(self._main_thread_id), duration)
                except Exception as exc:  # noqa: BLE001 - the watchdog must survive its own faults
                    log.warning("watchdog report failed: %s", exc)


# -- the GTK wiring, only touched when GTK is present --------------------------


def start_watchdog(*, stall: float = STALL_SECONDS, sample: float = SAMPLE_SECONDS) -> MainLoopWatchdog | None:
    """Install a main-loop watchdog on the running GTK loop.

    A cheap GLib timeout on the main loop is the heartbeat; if the loop is blocked
    the timeout is late, and the watchdog thread (which runs independently) reads
    the stack the loop is stuck in. Returns None when disabled (VOXA_WATCHDOG=0) or
    when there is no GLib to drive it.
    """
    if os.environ.get("VOXA_WATCHDOG", "1").strip() == "0":
        return None
    try:
        from gi.repository import GLib
    except Exception:  # noqa: BLE001 - no gi (test boxes, headless tools): nothing to watch
        return None
    watchdog = MainLoopWatchdog(stall=stall, sample=sample)
    # A repeating heartbeat source on the main loop: if the loop runs, this lands on
    # time and the watchdog sees a fresh beat; if the loop is blocked the source is
    # late and the watchdog reads the stack the loop is stuck in. A 100 ms timeout is
    # not the frame clock, so it cannot starve drawing.
    def tick() -> bool:
        watchdog.beat()
        return True

    GLib.timeout_add(int(max(sample, 0.01) * 1000), tick)
    watchdog.start()
    return watchdog
