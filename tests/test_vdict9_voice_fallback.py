"""vdict9: the bundled Kokoro voice is everyone's default, and a stalled network voice
hands the REST of the reply to it mid-piece.

Three regressions this pins down:

* the Flatpak bundles the Kokoro weights, so Maggie speaks with NO network and NO host
  install - the in-process Kokoro path is the primary local path (:func:`voxa.speech.
  in_process_kokoro_chunks` via :meth:`SpeechService._prepared_local_wav`);
* a streaming (Edge) voice that goes quiet mid-piece fires ``on_stream_stall`` once
  (:meth:`SpeechService._push_natural_audio` + ``_emit_stream_stall``, issue #171);
* the window's stall hook swaps the reply's voice to the local one for every LATER piece
  (:meth:`MainWindow._on_stream_stall`).

The weights are faked: a real ``.npz`` of voice embeddings, a placeholder ``model.onnx``
file, and a fake ``kokoro_onnx`` module, so the test never loads ONNX or touches the net.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types

import numpy as np
import pytest

from voxa.config import designed_local_voice
from voxa.speech import SpeechService
from voxa.ui.preferences_constants import TTS_VOICES

# The real Maggie design (voice-server/voices/maggie.json): a Kokoro blend.
MAGGIE_BLEND = {"bf_emma": 0.34, "bf_isabella": 0.33, "bf_lily": 0.33}


class _FakeKokoro:
    """A stand-in for ``kokoro_onnx.Kokoro`` that speaks canned audio, no ONNX."""

    def __init__(self, model_path: str, voices_path: str) -> None:
        self.model_path = model_path
        self.voices_path = voices_path

    async def create_stream(self, text, voice=None, speed=1.0, lang="en-us"):
        for _ in range(3):
            yield np.zeros(240, dtype=np.float32), 24000


def _install_fake_kokoro(monkeypatch) -> None:
    fake = types.ModuleType("kokoro_onnx")
    fake.Kokoro = _FakeKokoro
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake)


def _write_weights(tmp_path):
    """A real voices .npz of the blend's embeddings + a placeholder model file."""
    voices_bin = tmp_path / "voices.bin"
    with open(voices_bin, "wb") as handle:
        np.savez(
            handle,
            bf_emma=np.zeros(256, dtype=np.float32),
            bf_isabella=np.zeros(256, dtype=np.float32),
            bf_lily=np.zeros(256, dtype=np.float32),
        )
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake-onnx-graph")
    clips = tmp_path / "voices"
    clips.mkdir()
    (clips / "maggie.json").write_text(
        json.dumps(
            {
                "voice": "maggie",
                "engine": "kokoro",
                "blend": MAGGIE_BLEND,
                "lang": "en-us",
                "speed": 1.0,
            }
        )
    )
    return model, voices_bin, clips


def test_bundled_maggie_speaks_with_no_network(monkeypatch, tmp_path) -> None:
    """The Flatpak ships the weights: a prepared local piece is spoken in-process even
    with the network unreachable and no voice server to fall back to."""
    model, voices_bin, clips = _write_weights(tmp_path)
    monkeypatch.setenv("VOXA_KOKORO_MODEL", str(model))
    monkeypatch.setenv("VOXA_KOKORO_VOICES", str(voices_bin))
    monkeypatch.setenv("VOXA_VOICE_CLIPS", str(clips))
    _install_fake_kokoro(monkeypatch)

    def _no_network(*args, **kwargs):
        raise AssertionError("the bundled voice touched the network")

    monkeypatch.setattr("voxa.speech.urlopen", _no_network)

    def _no_supervisor():
        raise AssertionError("the bundled in-process voice must not need the voice server")

    monkeypatch.setattr("voxa.speech.default_supervisor", _no_supervisor)

    service = SpeechService()
    wav = service._prepared_local_wav("Hello from Maggie.", "local:maggie", threading.Event())

    assert wav is not None
    assert wav[:4] == b"RIFF"  # a real WAV, not None and not an error string


class _StallingStream:
    """Yields one audio message, then goes silent forever: the mid-piece stall."""

    def __init__(self) -> None:
        self._yielded = False

    async def __anext__(self):
        if not self._yielded:
            self._yielded = True
            return {"type": "audio", "data": b"\x00" * 16}
        await asyncio.sleep(3600)  # never returns; wait_for cancels it into a TimeoutError

    async def aclose(self) -> None:
        return None


def _fake_gst_and_glib():
    flow_ok = types.SimpleNamespace(value_nick="ok")
    gst = types.ModuleType("Gst")
    gst.FlowReturn = types.SimpleNamespace(OK=flow_ok)
    gst.Buffer = types.SimpleNamespace(new_allocate=lambda *args: types.SimpleNamespace(fill=lambda *args: True))

    def _idle_add(fn, *args, **kwargs):
        fn(*args)
        return False

    glib = types.SimpleNamespace(PRIORITY_DEFAULT=0, idle_add=_idle_add)
    return gst, glib, flow_ok


def test_mid_piece_stall_fires_the_fallback_hook(monkeypatch) -> None:
    """A streaming voice that delivers one audio chunk then falls silent must fire
    ``on_stream_stall`` once, end the piece gracefully, and never hang on the socket."""
    gst, glib, flow_ok = _fake_gst_and_glib()
    monkeypatch.setattr("voxa.speech.Gst", gst)
    monkeypatch.setattr("voxa.speech.GLib", glib)
    monkeypatch.setattr("voxa.speech.STREAM_STALL_FALLBACK_SECONDS", 0.05)

    class _Communicate:
        def stream(self):
            return _StallingStream()

    monkeypatch.setattr("voxa.speech.edge_tts.Communicate", lambda *args, **kwargs: _Communicate())

    stalled: list[bool] = []
    service = SpeechService()
    service.on_stream_stall = lambda: stalled.append(True)

    emitted: list[str] = []

    def _emit(*args):
        emitted.append(args[0])
        return flow_ok

    appsrc = types.SimpleNamespace(emit=_emit)
    service.appsrc = appsrc

    asyncio.run(
        service._push_natural_audio(
            "hello world",
            180,
            "en-US-AriaNeural",
            appsrc,
            service.cancel_event,
            lambda: None,
        )
    )

    assert stalled == [True]  # the hook fired exactly once
    assert emitted == ["push-buffer", "end-of-stream"]  # the piece finished what arrived


def test_window_mid_piece_stall_switches_the_reply_to_local(monkeypatch) -> None:
    """The window's stall hook swaps a streaming reply's voice to the local one so every
    LATER piece is fetched and played locally (which never stalls on a socket)."""
    pytest.importorskip("gi")
    from voxa.window import MainWindow

    switches: list[tuple] = []
    monkeypatch.setattr("voxa.window.local_voice_installed", lambda: True)
    monkeypatch.setattr("voxa.window.log_voice_switch", lambda *args: switches.append(args))

    class _Fake:
        pass

    fake = _Fake()
    fake._early = {"voice": "en-US-AriaNeural", "finished": False}
    fake.settings = types.SimpleNamespace(character_id="")

    MainWindow._on_stream_stall(fake)

    assert fake._early["voice"] == "local:maggie"
    assert switches == [("stream stall mid-piece", "en-US-AriaNeural", "local:maggie")]


def test_window_stream_stall_is_a_noop_when_the_reply_is_already_local(monkeypatch) -> None:
    """A reply already on a local voice must not be 'switched' again or logged."""
    pytest.importorskip("gi")
    from voxa.window import MainWindow

    switches: list[tuple] = []
    monkeypatch.setattr("voxa.window.local_voice_installed", lambda: True)
    monkeypatch.setattr("voxa.window.log_voice_switch", lambda *args: switches.append(args))

    class _Fake:
        pass

    fake = _Fake()
    fake._early = {"voice": "local:maggie", "finished": False}
    fake.settings = types.SimpleNamespace(character_id="")

    MainWindow._on_stream_stall(fake)

    assert fake._early["voice"] == "local:maggie"
    assert switches == []

def test_local_voice_uses_shared_rate_for_live_and_prepared_audio(monkeypatch, tmp_path):
    from voxa import speech

    model, voices, _ = _write_weights(tmp_path)
    monkeypatch.setattr(speech, "_kokoro_paths", lambda name: (model, voices, {"blend": MAGGIE_BLEND, "speed": 1.0}))
    observed = []

    class Engine:
        async def create_stream(self, text, voice, speed, lang):
            observed.append(speed)
            yield np.zeros(240, dtype=np.float32), 24000

    monkeypatch.setattr(speech, "_kokoro_instance", lambda *_: Engine())
    assert speech.in_process_kokoro_chunks("Hi", "local:jack", lambda chunk: None)
    assert SpeechService._in_process_kokoro_wav("Hi", "local:maggie", 260)
    assert observed == pytest.approx([220 / 180, 260 / 180])


def test_charlotte_left_the_roster_and_speaks_as_maggie() -> None:
    """vc188 (#188): "local:charlotte" shipped with an empty Kokoro blend - the Qwen3-TTS
    design the voice server cannot serve - and left the roster. The character picker gives
    her Maggie's voice (the Aoife precedent), and a saved pick migrates to the default
    (test_config_migration.py)."""
    voices = {voice for _label, voice in TTS_VOICES}
    assert "local:charlotte" not in voices
    assert designed_local_voice("charlotte") == "local:maggie"
    assert designed_local_voice("aoife") == "local:maggie"  # the precedent, unchanged
