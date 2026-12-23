"""Talking over her works in every alphabet, not only in plain English letters."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest

from voxa.agent import brains
from voxa.bargectl import INTERRUPT, BargeInController, _foreign_core, _has_interrupt_words, _heard_tokens


@pytest.mark.parametrize(
    "heard",
    ["стоп, подожди", "περίμενε λίγο", "ちょっと待って", "arrête", "¿qué?", "hold on"],
)
def test_words_of_any_alphabet_can_interrupt(heard: str) -> None:
    assert _has_interrupt_words(heard, "", "voxa")


@pytest.mark.parametrize("heard", ["", "...", "[noise]", "(музыка)", "hmm", "15 20"])
def test_noise_still_does_not(heard: str) -> None:
    assert not _has_interrupt_words(heard, "", "voxa")


def test_her_name_alone_is_a_cue_even_when_it_is_two_words() -> None:
    assert not _has_interrupt_words("Hey Computer!", "", "hey computer")
    assert _has_interrupt_words("Hey computer, wait", "", "hey computer")


def test_accents_do_not_cut_a_word_in_two() -> None:
    assert _heard_tokens("Arrête, écoute-moi: 100x4") == ["arrête", "écoute-moi", "100x4"]
    hers, foreign = _foreign_core("что такое столица", "сегодня хорошая погода", "voxa")
    assert (hers, foreign) == (0, 3)


def _talk_over(spoken: str, heard: str, wake_word: str = "voxa") -> bool:
    """Whether ``heard``, said loudly over her reply, takes the floor. No echo reference."""
    now = [0.0]
    control = BargeInController(clock=lambda: now[0], listen_ms=100.0)
    control.reply_started(spoken)
    control.note_turn(spoken)
    for tick in range(300):
        now[0] += 0.02
        level = 0.02 if tick < 100 else 0.9
        outcome = control.observe(
            level, speaking=True, muted=True, wake_word=wake_word, candidate=lambda: (heard, heard)
        )
        if outcome.action == INTERRUPT:
            return True
    return False


WEATHER = "The weather in Moscow is nice today"


def test_a_russian_sentence_interrupts_her_reply() -> None:
    assert _talk_over("Сегодня хорошая погода", "Voxa, подожди минуту")


@pytest.mark.parametrize("name", ["voxa", "computer", "marvin", "hey computer"])
def test_calling_her_by_any_name_interrupts_her(name: str) -> None:
    assert _talk_over(WEATHER, f"{name.title()}, what about Paris", name)


@pytest.mark.parametrize("name", ["computer", "hey computer"])
def test_her_own_reply_saying_her_name_does_not(name: str) -> None:
    spoken = f"Just say {name} and ask me about the weather in Moscow"
    assert not _talk_over(spoken, f"{name} and ask me about the weather", name)


def test_no_word_in_the_code_mixes_alphabets() -> None:
    """One Cyrillic letter in "ciao" made that pattern match nothing."""
    mixed = []
    for path in Path("voxa").rglob("*.py"):
        for word in re.findall(r"\w+", path.read_text(encoding="utf-8")):
            scripts = {unicodedata.name(c, "").split(" ")[0] for c in word if c.isalpha()}
            if len(scripts & {"LATIN", "CYRILLIC", "GREEK"}) > 1:
                mixed.append(f"{path}: {word}")
    assert mixed == []
    assert brains._CHITCHAT.search("ciao")
