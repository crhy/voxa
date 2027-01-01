"""0.1.15: Kokoro is the only natural voice. It speaks the reply languages too, says when each word
is heard, and nothing that Voxa ships can send her words to an online speech service."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tools import kokoro_durations
from voxa import kokorovoice
from voxa.replylang import LANGUAGES

ROOT = Path(__file__).resolve().parents[1]


class _Timed:
    """Kokoro with 10 ms per phoneme at 1000 Hz; ``timed`` False is a graph without durations."""

    def __init__(self, timed: bool = True) -> None:
        self.timed = timed
        self.tokenizer = types.SimpleNamespace(phonemize=lambda text, lang: self.phonemes)

    def create_timed(self, batch, voice, speed, lang, is_phonemes, sentence_pause, clause_pause):
        assert is_phonemes and sentence_pause == clause_pause == 0.0
        marks = [types.SimpleNamespace(phoneme=p, start=i / 100, end=(i + 1) / 100) for i, p in enumerate(batch)]
        return np.zeros(len(batch) * 10, dtype=np.float32), 1000, marks if self.timed else []


@pytest.fixture
def batches(monkeypatch):
    """kokoro-onnx's chunker, cutting at "|"."""
    package = types.ModuleType("kokoro_onnx")
    package.__path__ = []
    chunker, config = types.ModuleType("kokoro_onnx.chunker"), types.ModuleType("kokoro_onnx.config")
    chunker.split_phonemes = lambda phonemes, limit: [part.strip() for part in phonemes.split("|") if part.strip()]
    chunker.pause_after = lambda batch, sentence, clause: sentence
    config.MAX_PHONEME_LENGTH = 510
    for name, module in (("kokoro_onnx", package), ("kokoro_onnx.chunker", chunker), ("kokoro_onnx.config", config)):
        monkeypatch.setitem(sys.modules, name, module)


def _speak(text: str, phonemes: str, timed: bool = True):
    kokoro = _Timed(timed)
    kokoro.phonemes = phonemes
    parts = list(kokorovoice.speak(kokoro, text, None, 1.0, "en-us"))
    return parts, [word for _audio, _rate, words in parts for word in words]


def test_each_word_is_timed_by_its_own_phonemes(batches) -> None:
    _parts, words = _speak("Good day now", "ɡʊd deɪ naʊ")
    assert [word for word, _start, _duration in words] == ["Good", "day", "now"]
    assert [start for _word, start, _duration in words] == pytest.approx([0.0, 0.04, 0.08])
    assert [duration for _word, _start, duration in words] == pytest.approx([0.03, 0.03, 0.03])


def test_the_second_batch_counts_from_the_start_of_the_audio(batches) -> None:
    parts, words = _speak("One. Two.", "wan. | tuː.")
    assert len(parts) == 2 and [len(part[2]) for part in parts] == [1, 1]
    assert words[1][0] == "Two." and words[1][1] == pytest.approx(0.04 + 0.25)  # the pause counts


def test_words_that_are_spoken_as_one_still_stay_in_their_clause(batches) -> None:
    words, ends = kokorovoice.word_ends("One of the best, by far.", "wʌn əvðə bɛst, baɪ fɑːɹ.")
    assert words == ["One", "of", "the", "best,", "by", "far."]
    assert ends[3] == pytest.approx(len("wʌnəvðəbɛst,")) and ends[5] == pytest.approx(len("wʌnəvðəbɛst,baɪfɑːɹ."))


def test_a_graph_without_durations_spreads_the_words_evenly(batches) -> None:
    _parts, words = _speak("aaaa bbbb", "aaaa bbbb", timed=False)
    assert [start for _word, start, _duration in words] == pytest.approx([0.0, 0.045])


def test_every_word_is_reported_once_even_when_the_phonemes_do_not_match(batches) -> None:
    text = "In 2026 there were 1,500 of them, roughly."
    _parts, words = _speak(text, "ɪn twɛnti twɛnti sɪks ðɛɹ | wɜː fɪftiːn hʌndɹəd əv ðɛm, ɹʌfli.")
    assert [word for word, _start, _duration in words] == text.split()
    starts = [start for _word, start, _duration in words]
    assert starts == sorted(starts) and all(duration >= 0 for _word, _start, duration in words)


def test_the_patch_adds_one_output_and_rewrites_nothing(tmp_path) -> None:
    model = tmp_path / "model.onnx"
    original = b"graph ... /encoder/Cast_output_0 ... end"
    model.write_bytes(original)
    assert kokoro_durations.main(["", str(model)]) == 0
    assert model.read_bytes() == original + kokoro_durations.patch()
    assert kokoro_durations.main(["", str(model)]) == 1, "a second run must not add it again"
    other = tmp_path / "other.onnx"
    other.write_bytes(b"another graph")
    assert kokoro_durations.main(["", str(other)]) == 1 and other.read_bytes() == b"another graph"


def test_the_patch_is_a_graph_onnx_can_read() -> None:
    onnx = pytest.importorskip("onnx")
    graph = onnx.ModelProto.FromString(kokoro_durations.patch()).graph
    assert [(node.op_type, list(node.input), list(node.output)) for node in graph.node] == [
        ("Identity", ["/encoder/Cast_output_0"], ["duration"])]
    assert graph.output[0].name == "duration"


def test_both_flatpaks_time_their_words_and_carry_the_voices() -> None:
    for name in ("io.github.crhy.voxa.yml", "io.github.crhy.voxatest.yml"):
        manifest = (ROOT / name).read_text()
        assert "python3 kokoro_durations.py kokoro-v1.0.onnx" in manifest, name
        assert "/app/share/voxa/models/kokoro/voices.bin" in manifest, name
        assert "/app/share/voxa/voices" in manifest, name


def test_every_reply_language_has_a_local_voice() -> None:
    for name, (_tag, female, male) in LANGUAGES.items():
        for voice in (female, male):
            assert voice.startswith(("local:", "espeak:")), (name, voice)
    archive = {"a", "b", "e", "f", "h", "i", "j", "p", "z"}  # the first letter of Kokoro's voice names
    for lang, female, male in kokorovoice.SPOKEN.values():
        assert lang and female[1] == "f" and male[1] == "m" and {female[0], male[0]} <= archive


def test_nothing_shipped_can_speak_online() -> None:
    online = re.compile(r"edge[_-]tts|translate_tts|speech\.platform\.bing|\bgtts\b", re.IGNORECASE)
    shipped = [*ROOT.glob("voxa/**/*.py"), *ROOT.glob("voxatest/**/*.py"), *ROOT.glob("voice-server/*.py"),
               *ROOT.glob("*.yml"), ROOT / "pyproject.toml", ROOT / "python3-requirements-flatpak.json",
               ROOT / "packaging" / "flatpak" / "requirements.txt"]
    assert len(shipped) > 50
    assert [str(path) for path in shipped if online.search(path.read_text(encoding="utf-8"))] == []
    modules = json.loads((ROOT / "python3-requirements-flatpak.json").read_text())["modules"]
    assert "python3-aiohttp" in {module["name"] for module in modules}  # it only came in through edge-tts
