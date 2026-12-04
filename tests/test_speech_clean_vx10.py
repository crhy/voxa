"""vx10: the cleaning function strips citation source tags, blank lines and stray quote marks so
edge-tts does not add a long low-level pause inside a single spoken piece. It only touches the
text handed to the voice: the reply shown on screen keeps its citations and quotes.
"""

from __future__ import annotations

from voxa.speech import _speakable_text, is_speakable


def test_source_tag_is_stripped_from_the_spoken_text() -> None:
    text = "“Women should be caregivers in the home taking care of children.” (SpacedFacts1226.md:15), but that is a discriminatory view."
    spoken = _speakable_text(text)
    assert "(SpacedFacts1226.md:15)" not in spoken
    assert "SpacedFacts" not in spoken
    assert "children." in spoken and "discriminatory view" in spoken


def test_source_tag_without_parens_is_not_required_and_generic_tag_is_stripped() -> None:
    spoken = _speakable_text("See notes on it (report.py:42) for the rest.")
    assert "(report.py:42)" not in spoken
    assert "See notes on it" in spoken and "for the rest" in spoken


def test_blank_lines_between_sentences_are_collapsed() -> None:
    text = "First sentence here.\n\nSecond sentence here.\n\n\nThird sentence here."
    spoken = _speakable_text(text)
    assert "\n" not in spoken
    assert "First sentence here. Second sentence here. Third sentence here." == spoken


def test_stray_curly_and_straight_quotes_are_removed() -> None:
    spoken = _speakable_text('“quoted speech” and "double quoted" text')
    assert "“" not in spoken and "”" not in spoken and '"' not in spoken
    assert "quoted speech" in spoken and "double quoted" in spoken


def test_apostrophes_are_kept() -> None:
    assert _speakable_text("Don’t stop it's fine") == "Don’t stop it's fine"


def test_a_chunk_with_only_a_source_tag_is_not_speakable() -> None:
    assert _speakable_text("(SpacedFacts1226.md:15)") == ""
    assert not is_speakable("(SpacedFacts1226.md:15)")


def test_an_emoji_or_punctuation_only_chunk_is_not_speakable() -> None:
    assert not is_speakable("😀🎉")
    assert not is_speakable("...")
    assert is_speakable("A real sentence.")
