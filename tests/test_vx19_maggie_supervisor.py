"""vx19: Maggie's voice server is SUPERVISED, her speech STREAMED, and her own render
reference keeps following her. No model, no speakers: a fake launcher serves /health on
VOXA_VOICE_PORT like the installed one, and a fake /synthesize_stream flushes PCM clause
by clause like voice_server.py does.

The three promises under test are the task's: never dropped (the supervisor restarts a
killed server and speech never switches voice while it is starting), instant (the first
chunk is audible long before the server finishes the sentence), and never unheard (the
same appsrc -> render-tap -> sink chain feeds the timeline on Maggie's path).
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest

from voxa import speech as speech_mod
from voxa.speech import SpeechService
from voxa.timeline import RenderTimeline


def _wait_until(cond, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _closed_port() -> int:
    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = probe.server_address[1]
    probe.server_close()
    return port


# ---------------------------------------------------------------- the supervisor

_LAUNCH: list = [None]  # what the pinned voice_server_command() answers with


@pytest.fixture(scope="module", autouse=True)
def _never_spawn_the_installed_launcher():
    """The supervisor's watcher thread outlives its test; the INSTALLED launcher must never
    be what it finds when a per-test monkeypatch is undone. Pinned for the whole module."""
    real = speech_mod.voice_server_command

    def pinned() -> list[str] | None:
        return _LAUNCH[0]

    speech_mod.voice_server_command = pinned
    try:
        yield
    finally:
        speech_mod.voice_server_command = real


_FAKE_SERVER_SRC = """
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = b'{"ok": true, "device": "cpu", "voices": ["maggie"]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

open(os.environ["VOXA_FAKE_PIDFILE"], "w").write(str(os.getpid()))
HTTPServer(("127.0.0.1", int(os.environ["VOXA_VOICE_PORT"])), _Handler).serve_forever()
"""


def test_supervisor_restarts_a_killed_server(tmp_path, monkeypatch) -> None:
    """The launcher honoured by VOXA_VOICE_PORT is respawned when the server it started dies."""
    port = _closed_port()
    monkeypatch.setenv("VOXA_VOICE_PORT", str(port))
    monkeypatch.delenv("VOXA_VOICE_SERVER", raising=False)
    monkeypatch.delenv("VOXA_VOICE_SERVER_BIN", raising=False)
    script = tmp_path / "fake_launcher.py"
    script.write_text(_FAKE_SERVER_SRC)
    pidfile = tmp_path / "voice.pid"
    monkeypatch.setenv("VOXA_FAKE_PIDFILE", str(pidfile))
    _LAUNCH[0] = [sys.executable, str(script)]

    supervisor = speech_mod.VoiceServerSupervisor(
        interval=0.2, start_deadline=20.0, max_starts=3, backoff_floor=0.0
    )
    assert supervisor.active()
    supervisor.ensure()
    assert _wait_until(lambda: supervisor.healthy()), "the supervisor never brought the server up"
    first_pid = int(pidfile.read_text())
    assert supervisor.healthy()

    os.kill(first_pid, signal.SIGKILL)
    assert _wait_until(
        lambda: supervisor.healthy() and int(pidfile.read_text()) != first_pid
    ), "the killed server was not restarted on VOXA_VOICE_PORT"

    # stop the watcher for good: no launcher to run, and its next sleep never ends
    _LAUNCH[0] = None
    supervisor.interval = 10 ** 9
    for _ in range(20):
        proc = supervisor._proc  # noqa: SLF001 - teardown of the test's own supervisor
        if proc is not None and proc.poll() is None:
            supervisor._terminate(proc)  # noqa: SLF001
        await_time = time.monotonic() + 0.3
        while supervisor._proc is not None and supervisor._proc.poll() is None and time.monotonic() < await_time:  # noqa: SLF001
            time.sleep(0.05)
        if supervisor._proc is None or supervisor._proc.poll() is not None:  # noqa: SLF001
            break
        time.sleep(0.1)


class _FakeSupervisor:
    """active() True; ready_or_exhausted answers however the test wants."""

    def __init__(self, ready_after: float | None) -> None:
        self.ready_after = ready_after  # None: never ready (launcher gave up)
        self.gate = threading.Event()
        self.asked: list[float] = []

    def active(self) -> bool:
        return True

    def ready_or_exhausted(self, cancel_event=None, patience: float = 300.0) -> bool:
        self.asked.append(time.monotonic())
        if self.ready_after is None:
            return False
        return self.gate.wait(self.ready_after)


def test_speech_never_switches_voice_while_the_server_is_starting(monkeypatch) -> None:
    """Queued, not swapped: while a start is in flight the local voice is KEPT."""
    monkeypatch.setattr(speech_mod, "bundled_kokoro_voice", lambda voice: False)
    fake = _FakeSupervisor(ready_after=5.0)
    monkeypatch.setattr(speech_mod, "default_supervisor", lambda: fake)
    service = SpeechService()
    ladder: list[tuple] = []
    heard: list[float] = []

    def chunks(source, cancel_event) -> bool:
        heard.append(time.monotonic())
        return True

    monkeypatch.setattr(service, "_speak_local_chunks", chunks)
    monkeypatch.setattr(service, "_start_offline_worker", lambda *args: ladder.append(args))
    started = time.monotonic()
    service.speak("hello Maggie", 180, "local:maggie",
                  on_started=None, on_done=lambda: None, on_error=lambda m: None)
    time.sleep(0.4)
    assert not heard and not ladder, "spoke (or switched) before the server answered /health"
    assert fake.asked, "the worker never asked the supervisor"
    released = time.monotonic()
    fake.gate.set()
    assert _wait_until(lambda: bool(heard)), "the queued sentence never spoke when the server came up"
    assert heard[0] >= released, "the first words went out before the server was ready"
    assert heard[0] > started + 0.4
    assert not ladder, "the ladder ran while a start was still in flight"
    assert service._voice == "local:maggie"  # noqa: SLF001
    service.stop()


def test_the_ladder_only_runs_when_the_launcher_gave_up(monkeypatch) -> None:
    """ready_or_exhausted False means the launcher could not bring the server up at all:
    in-process Kokoro first (False here: no weights), then the announced switch."""
    monkeypatch.setattr(speech_mod, "default_supervisor", lambda: _FakeSupervisor(None))
    monkeypatch.setattr(speech_mod, "in_process_kokoro_chunks", lambda *args: False)
    service = SpeechService()
    ladder: list[tuple] = []
    monkeypatch.setattr(service, "_start_offline_worker",
                        lambda text, rate, ce, error: ladder.append((service._voice, error)))
    service.speak("hello Maggie", 180, "local:maggie",
                  on_started=None, on_done=lambda: None, on_error=lambda m: None)
    assert _wait_until(lambda: bool(ladder)), "the exhausted launcher never announced the ladder"
    assert ladder[0] == ("local:maggie", "the local voice server could not start")
    service.stop()


# ---------------------------------------------------------------- streamed synthesis


_LOOP: dict = {}


def _ensure_glib_loop() -> None:
    """The live window runs a GLib main loop; the speech bus delivers EOS through it."""
    if _LOOP:
        return
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import GLib

    loop = GLib.MainLoop()
    _LOOP["run"] = loop
    thread = threading.Thread(target=loop.run, name="test-glib-loop", daemon=True)
    _LOOP["thread"] = thread
    thread.start()


@pytest.fixture(autouse=True, scope="module")
def _stop_glib_loop_after_this_module():
    """The default main loop must not outlive this module: left running on a side thread it
    dispatches GTK sources off the main thread for every later GTK test (segfault in
    test_window_offline.py during the full suite)."""
    yield
    loop = _LOOP.pop("run", None)
    thread = _LOOP.pop("thread", None)
    if loop is not None:
        loop.quit()
    if thread is not None:
        thread.join(timeout=5)


def _tone_pcm(seconds: float, rate: int = 24000, amplitude: int = 12000) -> bytes:
    return b"".join(
        int(amplitude * math.sin(2 * math.pi * 40 * i / rate)).to_bytes(2, "little", signed=True)
        for i in range(int(seconds * rate))
    )


class _StreamingVoiceServer:
    """POST /synthesize_stream: meta line, then PCM flushed clause by clause.

    The first clause lands ``first_delay`` after the request; the connection stays open
    ``hold`` longer, so "the first words are audible" and "the whole sentence is done"
    are seconds apart - exactly the shape of the vx19 promise.
    """

    def __init__(self, first_delay: float = 0.7, second_delay: float = 0.3, hold: float = 1.2) -> None:
        outer = self
        self.first_delay = first_delay
        self.second_delay = second_delay
        self.hold = hold
        self.request: dict = {}
        self.path_seen: list[str] = []
        self.started_at = 0.0
        self.done_at = 0.0

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                outer.path_seen.append(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                outer.request = json.loads(self.rfile.read(length))
                outer.started_at = time.monotonic()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(json.dumps({"rate": 24000, "channels": 1, "bits": 16}).encode() + b"\n")
                time.sleep(outer.first_delay)
                self.wfile.write(_tone_pcm(0.5))
                self.wfile.flush()
                time.sleep(outer.second_delay)
                self.wfile.write(_tone_pcm(0.5))
                self.wfile.flush()
                time.sleep(outer.hold)
                outer.done_at = time.monotonic()

        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _StreamingVoiceServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def test_first_words_are_heard_before_the_sentence_is_done(monkeypatch, tmp_path) -> None:
    """vx19 instant: the first chunk reaches the sink seconds before the server closes the stream."""
    monkeypatch.setattr(speech_mod, "bundled_kokoro_voice", lambda voice: False)
    _ensure_glib_loop()
    with _StreamingVoiceServer() as fake:
        monkeypatch.setenv("VOXA_AUDIO_SINK", f"file:{tmp_path / 'reply.wav'}")
        monkeypatch.setenv("VOXA_VOICE_SERVER", fake.url)  # external: the supervisor stays away
        monkeypatch.delenv("VOXA_VOICE_SERVER_BIN", raising=False)
        service = SpeechService()
        timeline = RenderTimeline()
        service.attach_render_timeline(timeline)
        done = threading.Event()
        service.speak("Maggie streams her first words right away", 180, "local:maggie",
                      on_started=None, on_done=done.set, on_error=lambda m: done.set())
        assert done.wait(20), "streamed speech did not finish"
        assert fake.path_seen == ["/synthesize_stream"]
        assert fake.request == {"text": "Maggie streams her first words right away", "voice": "maggie"}
        assert service.audio_start_at is not None, "the sink never saw a first buffer"
        assert fake.started_at < service.audio_start_at < fake.done_at
        assert fake.done_at - service.audio_start_at > 1.0, (
            f"first audio was not early: sink t={service.audio_start_at:.3f} "
            f"server done t={fake.done_at:.3f}"
        )
        assert service.tap.get("attached"), f"render tap missing: {service.tap}"
        assert timeline.total > 0, "the render timeline never saw Maggie's PCM"
        assert not service.sink_gaps or max(service.sink_gaps) < 1.0, (
            f"long silence between clauses: {service.sink_gaps}"
        )
        service.stop()


def test_local_voice_pcm_reaches_the_wav_sink(monkeypatch, tmp_path) -> None:
    """The streamed chain really renders: the file sink holds non-silent audio."""
    _ensure_glib_loop()
    target = tmp_path / "spoken.wav"
    with _StreamingVoiceServer(first_delay=0.1, second_delay=0.1, hold=0.2) as fake:
        monkeypatch.setenv("VOXA_AUDIO_SINK", f"file:{target}")
        monkeypatch.setenv("VOXA_VOICE_SERVER", fake.url)
        monkeypatch.delenv("VOXA_VOICE_SERVER_BIN", raising=False)
        service = SpeechService()
        done = threading.Event()
        service.speak("one two three", 180, "local:maggie",
                      on_started=None, on_done=done.set, on_error=lambda m: done.set())
        assert done.wait(20)
        service.stop()
    data = target.read_bytes()
    assert len(data) > 1000, "the streamed reply did not render to the WAV sink"
    samples = [abs(int.from_bytes(data[i : i + 2], "little", signed=True))
               for i in range(44, len(data) - 1, 2)]
    assert max(samples) > 1000, "the rendered reply is silent"
