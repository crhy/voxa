"""vdict9: the bundled Kokoro voice is everyone's default.

The Flatpak bundles the Kokoro weights, so Maggie speaks with NO network and NO host install:
the in-process Kokoro path is the primary local path (:func:`voxa.speech.in_process_kokoro_chunks`
via :meth:`SpeechService._prepared_local_wav`).

The weights are faked: a real ``.npz`` of voice embeddings, a placeholder ``model.onnx``
file, and a fake Kokoro, so the test never loads ONNX or touches the net.
"""

from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from voxa.config import designed_local_voice
from voxa.speech import SpeechService
from voxa.ui.avatars import AVATARS
from voxa.ui.preferences_constants import TTS_VOICES

# The real Maggie design (voice-server/voices/maggie.json): a Kokoro blend.
MAGGIE_BLEND = {"bf_emma": 0.34, "bf_isabella": 0.33, "bf_lily": 0.33}


class _FakeKokoro:
    """A stand-in for ``kokoro_onnx.Kokoro`` that speaks canned audio, no ONNX."""

    def __init__(self, model_path: str, voices_path: str) -> None:
        self.model_path = model_path
        self.voices_path = voices_path

        self.tokenizer = types.SimpleNamespace(phonemize=lambda text, lang: text)
        self.speeds: list[float] = []

    def create_timed(self, phonemes, voice, speed=1.0, lang="en-us", is_phonemes=False, **_pauses):
        self.speeds.append(speed)
        return np.zeros(240, dtype=np.float32), 24000, []


def _install_fake_kokoro(monkeypatch) -> None:
    fake = types.ModuleType("kokoro_onnx")
    fake.Kokoro = _FakeKokoro
    fake.__path__ = []
    chunker, config = types.ModuleType("kokoro_onnx.chunker"), types.ModuleType("kokoro_onnx.config")
    chunker.pause_after = lambda batch, sentence, clause: sentence
    chunker.split_phonemes = lambda phonemes, limit: [phonemes]
    config.MAX_PHONEME_LENGTH = 510
    for name, module in (("kokoro_onnx", fake), ("kokoro_onnx.chunker", chunker), ("kokoro_onnx.config", config)):
        monkeypatch.setitem(sys.modules, name, module)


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


def test_local_voice_uses_shared_rate_for_live_and_prepared_audio(monkeypatch, tmp_path):
    from voxa import speech

    model, voices, _ = _write_weights(tmp_path)
    monkeypatch.setattr(speech, "_kokoro_paths", lambda name: (model, voices, {"blend": MAGGIE_BLEND, "speed": 1.0}))
    _install_fake_kokoro(monkeypatch)
    engine = _FakeKokoro("", "")
    monkeypatch.setattr(speech, "_kokoro_instance", lambda *_: engine)
    assert speech.in_process_kokoro_chunks("Hi", "local:jack", lambda chunk: None)
    assert SpeechService._in_process_kokoro_wav("Hi", "local:maggie", 260)
    assert engine.speeds == pytest.approx([220 / 180, 260 / 180])


def test_every_character_speaks_with_a_blend_of_their_own() -> None:
    """Charlotte shipped with an empty blend and borrowed Maggie's voice (#188): all 22 voices
    must be real, different blends, and every character must have one in Preferences."""
    offered = {voice for _label, voice in TTS_VOICES}
    blends = {}
    for path in sorted((Path(__file__).resolve().parents[1] / "voice-server" / "voices").glob("*.json")):
        blend = json.loads(path.read_text())["blend"]
        assert blend and sum(blend.values()) == pytest.approx(1.0), path.stem
        assert f"local:{path.stem}" in offered
        blends[path.stem] = tuple(sorted(blend.items()))
    assert len(blends) == len(set(blends.values())) == 22
    assert designed_local_voice("charlotte") == "local:charlotte"
    for avatar in AVATARS:
        name = designed_local_voice(avatar.id).removeprefix("local:")
        assert name in blends and avatar.voice == f"local:{name}"
