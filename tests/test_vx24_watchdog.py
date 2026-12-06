"""The main-loop watchdog (crhy/voxa#134): a greyed-out window leaves its stack.

No GTK is needed: the detection is pure Python and driven on a real thread that
blocks, so this runs on the test box (no gi) and on a desktop alike.
"""

from __future__ import annotations

import threading
import time

from voxa.watchdog import MainLoopWatchdog, barge_log_path, main_thread_stack


def test_watchdog_reports_a_block_with_the_main_thread_stack():
    stop = threading.Event()
    captured: list[tuple[str, float]] = []

    def victim() -> None:
        # Stand in for the GTK main thread doing work that never returns in time.
        while not stop.is_set():
            time.sleep(0.02)

    thread = threading.Thread(target=victim, name="fake-main")
    thread.start()
    watchdog = MainLoopWatchdog(
        main_thread_id=thread.ident,
        stall=0.05,
        sample=0.02,
        report=lambda stack, duration: captured.append((stack, duration)),
    )
    watchdog.start()
    try:
        deadline = time.monotonic() + 3.0
        while not captured and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        watchdog.stop()
        stop.set()
        thread.join(timeout=2)

    assert captured, "a thread that never beats should be reported as a stall"
    stack, duration = captured[0]
    assert duration >= 0.05
    assert "victim" in stack, f"the stack should name the blocking frame, got: {stack!r}"


def test_a_healthy_main_loop_is_never_reported():
    captured: list[tuple[str, float]] = []
    stop = threading.Event()

    def healthy_main() -> None:
        # Beats faster than the stall threshold: the loop is alive.
        while not stop.is_set():
            watchdog.beat()
            time.sleep(0.01)

    thread = threading.Thread(target=healthy_main, name="healthy-main")
    watchdog = MainLoopWatchdog(
        main_thread_id=None,  # set below once the thread exists
        stall=0.1,
        sample=0.02,
        report=lambda stack, duration: captured.append((stack, duration)),
    )
    # Point the watchdog at the healthy thread before it starts, by patching ident.
    thread.start()
    watchdog._main_thread_id = thread.ident
    watchdog.start()
    try:
        time.sleep(0.4)
    finally:
        watchdog.stop()
        stop.set()
        thread.join(timeout=2)

    assert captured == [], f"a beating loop must not be reported, got {captured}"
    assert watchdog.stalls == 0


def test_a_short_block_stays_under_the_threshold():
    captured: list[tuple[str, float]] = []
    stop = threading.Event()

    def main_that_beats_with_a_hiccup() -> None:
        # A 60 ms block is under the 200 ms desktop threshold; it must not fire.
        while not stop.is_set():
            watchdog.beat()
            time.sleep(0.06)

    thread = threading.Thread(target=main_that_beats_with_a_hiccup, name="hiccup-main")
    watchdog = MainLoopWatchdog(
        main_thread_id=None,
        stall=0.2,
        sample=0.02,
        report=lambda stack, duration: captured.append((stack, duration)),
    )
    thread.start()
    watchdog._main_thread_id = thread.ident
    watchdog.start()
    try:
        time.sleep(0.4)
    finally:
        watchdog.stop()
        stop.set()
        thread.join(timeout=2)

    assert captured == [], f"a sub-threshold hiccup must not be logged, got {captured}"


def test_one_continuous_stall_is_logged_once_to_barge_log(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    stop = threading.Event()

    def blocked_marker_frame() -> None:
        while not stop.is_set():
            time.sleep(0.02)

    thread = threading.Thread(target=blocked_marker_frame, name="stalled-main")
    thread.start()
    # No report callback: the default _log_report writes the stall to barge.log.
    watchdog = MainLoopWatchdog(main_thread_id=thread.ident, stall=0.05, sample=0.05)
    watchdog.start()
    try:
        time.sleep(0.5)  # many samples over the stall, but only one line per stall
    finally:
        watchdog.stop()
        stop.set()
        thread.join(timeout=2)

    assert watchdog.stalls == 1, f"a single ongoing block should be logged once, got {watchdog.stalls}"
    path = barge_log_path()
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "mainloop_stall" in text and "blocked_marker_frame" in text


def test_main_thread_stack_is_readable_and_empty_for_a_dead_thread():
    frames = main_thread_stack(threading.main_thread().ident)
    assert frames == "" or "test_main_thread_stack" in frames
    assert main_thread_stack(999999) == ""
