"""Non-destructive audit probes; NOT regression tests asserting desired behavior.

Run with a Python that has Voxa's dependencies, passing an audited checkout:
    python reproduce-2026-12-10.py /path/to/voxa
All process spawning, typing, playback and recovery operations are faked.
No microphone, desktop session, model server or network is used.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))


def backend_races():
    from voxa.config import Settings
    from voxa.server import AiServerManager

    spawned = []
    def popen(*args, **kwargs):
        process = SimpleNamespace(poll=lambda: None, terminate=lambda: None,
                                  wait=lambda **kw: 0, kill=lambda: None)
        spawned.append(process)
        return process

    barrier = threading.Barrier(2)
    def probe(_url):
        barrier.wait(timeout=3)
        return False
    manager = AiServerManager(Settings(ai_backend="ollama"), popen=popen,
                              is_reachable=probe, flatpak=lambda: False)
    manager._command = lambda *args: (["fake-engine"], None)
    workers = [threading.Thread(target=manager.start) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(4)
    simultaneous = len(spawned)
    assert not any(worker.is_alive() for worker in workers)

    entered, release = threading.Event(), threading.Event()
    def slow_probe(_url):
        entered.set()
        assert release.wait(3)
        return False
    spawned.clear()
    manager = AiServerManager(Settings(ai_backend="ollama"), popen=popen,
                              is_reachable=slow_probe, flatpak=lambda: False)
    manager._command = lambda *args: (["fake-engine"], None)
    worker = threading.Thread(target=manager.start)
    worker.start()
    assert entered.wait(2)
    manager.stop()
    release.set()
    worker.join(4)
    return {"simultaneous_start_spawn_count": simultaneous,
            "spawn_after_stop_returned": len(spawned)}


def builtin_player():
    from voxa.agent import player
    gst = player._ensure_gstreamer()
    instance = player.AudioPlayer()
    instance.pipeline = SimpleNamespace(set_state=lambda state: None)
    errors = {}
    try:
        instance.stop()
    except Exception as exc:
        errors["stop"] = f"{type(exc).__name__}: {exc}"
    # Creating an element without setting PLAYING does not output sound.
    instance.pipeline = gst.ElementFactory.make("fakesrc")
    try:
        errors["status"] = instance.status()
    except Exception as exc:
        errors["status"] = f"{type(exc).__name__}: {exc}"
    finally:
        instance.pipeline.set_state(gst.State.NULL)
    return errors


def stale_query():
    from voxa.query_controller import QueryController
    from voxa import query_controller as module
    instance = object.__new__(QueryController)
    recoveries, remembered = [], []
    instance._ui = SimpleNamespace(
        recover_memory_error=lambda: recoveries.append("restarted") or "recovered",
        current=lambda *args: False, schedule=lambda *args: None, web_mode=lambda: "auto")
    cancelled = threading.Event()
    cancelled.set()
    instance._recover_memory_error(1, cancelled)
    instance.last_site_url = (time.time(), "https://new.example/")
    with patch.object(module.websearch, "search_query_for", return_value="old"), \
         patch.object(module.websearch, "search", return_value=[SimpleNamespace(url="https://old.example/")]), \
         patch.object(module, "remember_domain", side_effect=remembered.append):
        instance.search_for_website("site", "old", "old", 1, cancelled)
    return {"cancelled_recovery_callback_count": len(recoveries),
            "website_after_stale_result": instance.last_site_url[1], "remembered": remembered}


def dictation_after_close():
    from voxa.livedictation import LiveDictationSession
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    typed = []
    def type_text(text):
        if not typed:
            entered.set()
            assert release.wait(3)
        typed.append(text)
        if len(typed) == 2:
            finished.set()
    session = LiveDictationSession(type_text, lambda count: None)
    session.final("alpha")
    assert entered.wait(2)
    session.final("beta")
    session.close()
    release.set()
    completed = finished.wait(3)
    session._worker.shutdown(wait=True)
    return {"queued_text_executed_after_close": completed, "typed": typed}


def speech_cancel():
    from voxa import speech
    instance = object.__new__(speech.SpeechService)
    instance.cancel_event = threading.Event()
    entered, release = threading.Event(), threading.Event()
    def source(on_chunk):
        entered.set()
        assert release.wait(3)
        return False
    with patch.object(speech, "_ensure_gstreamer", return_value=None):
        worker = threading.Thread(target=instance._speak_local_chunks,
                                  args=(source, instance.cancel_event), daemon=True)
        worker.start()
        assert entered.wait(2)
        instance.cancel_event.set()
        worker.join(0.2)
        stuck = worker.is_alive()
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    return {"consumer_still_waiting_after_cancel": stuck}


def hearing_restart():
    from voxa.hearing import HearingDirector
    director = HearingDirector()
    entered, release = threading.Event(), threading.Event()
    def judge(_event):
        entered.set()
        assert release.wait(5)
    director._judge = judge
    director.start()
    previous = director._thread
    director._events.put(object())
    assert entered.wait(2)
    director.stop()  # Real supported join timeout (2 seconds).
    director.start()
    current = director._thread
    duplicate = previous.is_alive() and current.is_alive() and previous is not current
    release.set()
    director.stop()
    previous.join(3)
    return {"two_workers_alive_after_stop_restart": duplicate}


def registry_timeout():
    from voxa.agent.registry import Tool, ToolRegistry
    from voxa.agent.result import ToolResult
    from voxa.agent.policy import RiskLevel
    registry = ToolRegistry()
    def handler(args):
        time.sleep(0.05)
        return ToolResult.success("done")
    registry.register(Tool("slow", "probe", {}, next(iter(RiskLevel)), handler,
                           timeout_seconds=0.005))
    started = time.monotonic()
    result = registry.call("slow", {})
    elapsed = time.monotonic() - started
    return {"timeout_seconds": 0.005, "elapsed_seconds": round(elapsed, 4), "returned_success": result.ok}


def launch_receipts():
    import subprocess
    from voxa.agent import player
    from voxa.agent.tools import desktoptheme, media
    from voxa.agent.ytdlp import Media
    clip = Media("Audit fixture", "", 0, "https://example.invalid/clip", "",
                 "https://example.invalid/watch", False)
    launches = []
    def failed_spawn(argv):
        launches.append(argv)
        return False
    with patch.object(media, "resolve", return_value=clip), \
         patch.object(media, "_vlc_installed", return_value=True), \
         patch.object(player, "spawn", side_effect=failed_spawn), \
         patch("voxa.agent.tools.windows.frame_vlc_window"):
        vlc = media._play_video_handler({"query": "fixture"})
    catalog = json.dumps({"themes": [{"id": "linux-dark", "name": "Spaced Linux Dark",
                                     "gtk_theme": "Spaced-Linux-Dark"}]})
    def run(argv, **kwargs):
        output = catalog if argv == ["cat", desktoptheme._THEMES_PATH] else ""
        return subprocess.CompletedProcess(argv, 0, output, "")
    with patch("voxa.agent.tools.windows._run", side_effect=run), \
         patch("voxa.agent.host.spawn", return_value=False):
        theme = desktoptheme.change_theme({"name": "linux dark"})
    return {"failed_vlc_launch_reported_ok": vlc.ok, "vlc_speech": vlc.speech,
            "launcher": launches[0][:3], "failed_theme_launch_reported_ok": theme.ok}


def warmup_and_record():
    from voxa.query_controller import QueryController
    instance = object.__new__(QueryController)
    calling_thread = threading.get_ident()
    observed_threads = []
    def loaded(model):
        observed_threads.append(threading.get_ident())
        time.sleep(0.05)
        return None
    instance._backend = lambda: SimpleNamespace(is_model_loaded=loaded)
    started = time.monotonic()
    instance.warm_up("fixture")
    elapsed = time.monotonic() - started
    instance._action_pending = ("new query", "ask", started, 2)
    instance.finish_action_record(1)
    return {"warmup_probe_on_calling_thread": observed_threads == [calling_thread],
            "warmup_elapsed_seconds": round(elapsed, 4),
            "new_record_discarded_by_old_completion": instance._action_pending is None}


if __name__ == "__main__":
    for probe in (backend_races, builtin_player, stale_query, dictation_after_close,
                  speech_cancel, hearing_restart, registry_timeout, launch_receipts,
                  warmup_and_record):
        try:
            print(json.dumps({"probe": probe.__name__, "observed": probe()}), flush=True)
        except Exception as exc:
            print(json.dumps({"probe": probe.__name__, "probe_error": f"{type(exc).__name__}: {exc}"}), flush=True)
            raise
