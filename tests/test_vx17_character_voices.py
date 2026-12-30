"""vx17: every Voxa character has a DESIGNED local voice (tools/design_voices.py).

Runs on Voxa's test venv without Kokoro or the screening venv: a fake model answers
create() and a fake screen_fn answers the report, exactly like vx16 drove
write_candidate with fake audio.
"""

from __future__ import annotations

import json
import wave

import numpy as np

import tools.design_voices as dv
import tools.voice_screen as vs
from voxa.speech import (
    LOCAL_VOICE_EDGE_FALLBACK,
    espeak_voice,
    local_voice_edge_fallback,
)
from voxa.ui.avatars import AVATARS
from voxa.ui.preferences_constants import TTS_VOICES

SR = 24_000


class _FakeKokoro:
    """1.5 s of 180 Hz tone per sentence: loud, quiet-free, deterministic."""

    def create(self, sentence: str, voice, speed: float, lang: str):  # noqa: A002
        t = np.arange(int(1.5 * SR)) / SR
        return (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), SR


def _embeds() -> dict:
    return {name: np.zeros((510, 1, 256), dtype=np.float32) for name in dv.used_embeddings()}


def _female_metrics(**over) -> dict:
    base = {
        "seconds": 14.0,
        "f0_median_hz": 200.0,
        "f0_std_hz": 30.0,
        "wer": 0.02,
        "heard": "hello",
        "language": "en",
        "language_probability": 0.99,
        "clipped": False,
        "internal_silence_s": 0.3,
        "lufs": -18.0,
        "passes": True,
        "fails": [],
    }
    base.update(over)
    return base


def test_every_roster_character_has_a_designed_voice() -> None:
    roster = {avatar.id for avatar in AVATARS}
    # Aoife is not designed here: her voice is Maggie (vx16), already installed.
    # Charlotte left the roster in vc188 (#188): her Qwen3-TTS design cannot be
    # served by the voice server and her shipped Kokoro blend was empty, so she
    # speaks as Maggie too (voxa.config.designed_local_voice).
    assert set(dv.CHARACTERS) == roster - {"aoife", "charlotte"}
    assert ("Maggie — Ireland female (local)", "local:maggie") in TTS_VOICES


def test_descriptions_follow_the_house_rules() -> None:
    for ch in dv.CHARACTERS.values():
        for word in ("adult", "21-26", "warm", "friendly", "sexy"):
            assert word in ch.description, (ch.id, word)
        assert "close microphone" in ch.description and "quiet room" in ch.description
        assert ch.gender in ("female", "male")


def test_blends_are_weighted_mixes_of_named_embeddings() -> None:
    seen_seeds: set[int] = set()
    for ch in dv.CHARACTERS.values():
        assert len(ch.candidates) >= 2, ch.id
        for cand in ch.candidates:
            assert cand.engine in ("kokoro", "qwen")
            if cand.engine == "kokoro":
                assert cand.blend, ch.id
                assert abs(sum(cand.blend.values()) - 1.0) < 1e-6, (ch.id, cand.tag)
                assert all(v > 0 for v in cand.blend.values())
            else:
                assert cand.instruct, ch.id
            assert cand.seed not in seen_seeds, cand.seed
            seen_seeds.add(cand.seed)
    assert dv.used_embeddings() <= set(_embeds())


def test_candidate_wav_plus_provenance_and_installed_voice(tmp_path) -> None:
    ch = dv.Character(
        "tester", "Tester", "male", "Testland",
        "A warm, friendly, sexy adult American man of 21-26, General American accent.",
        (dv._c("tone", {"am_michael": 1.0}, 7),),
    )
    made = dv.generate_character(ch, tmp_path, kokoro=_FakeKokoro(), embeds=_embeds(),
                                 screen_fn=lambda wav, gender: {"pass": True})
    wav = tmp_path / "tester-1.wav"
    assert made == [wav] and wav.is_file()
    with wave.open(str(wav)) as handle:
        assert handle.getframerate() == SR and handle.getnchannels() == 1
    prov = json.loads((tmp_path / "tester-1.json").read_text())
    assert prov["prompt"] == ch.description and prov["seed"] == 7
    assert prov["blend"] == {"am_michael": 1.0}
    assert prov["designed_not_cloned"] is True and prov["screen"]["pass"] is True

    target = dv.install_voice(ch, tmp_path, tmp_path / "voices")
    doc = json.loads((tmp_path / "voices" / "tester.json").read_text())
    assert doc["voice"] == "tester" and doc["engine"] == "kokoro"
    assert doc["blend"] == {"am_michael": 1.0} and doc["designed_not_cloned"] is True
    assert target.read_bytes() == wav.read_bytes()


def test_rhys_pick_is_never_overwritten(tmp_path) -> None:
    ch = next(c for c in dv.CHARACTERS.values() if c.chosen_by_rhy)
    assert ch.id == "grace"
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "grace.wav").write_bytes(b"rhY's pick")
    (voices / "grace.json").write_text('{"keep": true}')
    (tmp_path / "grace-1.wav").write_bytes(b"candidate")
    (tmp_path / "grace-1.json").write_text('{"screen": null}')
    assert dv.install_voice(ch, tmp_path, voices) is None
    assert (voices / "grace.wav").read_bytes() == b"rhY's pick"


def test_silence_compression(tmp_path) -> None:
    def tone(secs: float) -> np.ndarray:
        return (0.5 * np.sin(2 * np.pi * 200 * np.arange(int(secs * SR)) / SR)).astype(np.float32)

    def quiet(secs: float) -> np.ndarray:
        return np.zeros(int(secs * SR), dtype=np.float32)

    x = np.concatenate([tone(1), quiet(0.8), tone(1), quiet(0.3), tone(0.5), quiet(3.0)])
    y = dv.compress_silence(dv.trim_silence(x, SR), SR)
    assert abs(y.size / SR - 3.2) < 0.03  # edges trimmed, 0.8 s run -> 0.4 s, 0.3 s kept
    assert dv.compress_silence(tone(0.5), SR).size == tone(0.5).size
    assert dv.compress_silence(quiet(1.0), SR).size >= 0


def test_screen_is_gender_aware_without_moving_the_female_default() -> None:
    assert vs.F0_MALE_MIN_HZ == 85.0 and vs.F0_MALE_MAX_HZ == 155.0
    male_120 = _female_metrics(f0_median_hz=120.0)
    assert vs.apply_checks(male_120, gender="male")["pass"] is True
    assert "f0" in " ".join(vs.apply_checks(male_120, gender="female")["fails"]).lower()
    female_default = vs.apply_checks(_female_metrics())
    assert female_default["pass"] is True and female_default["fails"] == vs.apply_checks(
        _female_metrics(), gender="female")["fails"]


def test_local_voices_fall_back_to_their_characters_edge_voice() -> None:
    assert espeak_voice("local:maggie") == "en-gb+f3"  # vx16 unchanged
    assert local_voice_edge_fallback("local:maggie") == LOCAL_VOICE_EDGE_FALLBACK
    assert local_voice_edge_fallback("local:aoife") == LOCAL_VOICE_EDGE_FALLBACK
    for character_id, edge in (("koda", "en-US-ChristopherNeural"), ("hiroshi", "ja-JP-KeitaNeural"),
                               ("omar", "ar-SA-HamedNeural")):
        assert local_voice_edge_fallback(f"local:{character_id}") == edge
        assert espeak_voice(f"local:{character_id}") == espeak_voice(edge)
    assert local_voice_edge_fallback("local:nobody") == LOCAL_VOICE_EDGE_FALLBACK


def test_preferences_offer_every_designed_voice() -> None:
    voices = {voice for _label, voice in TTS_VOICES}
    for character_id in dv.CHARACTERS:
        assert f"local:{character_id}" in voices, character_id
    labels = {voice: label for label, voice in TTS_VOICES if voice.startswith("local:") and voice != "local:maggie"}
    for voice, label in labels.items():
        assert label.endswith("(local)"), (voice, label)
