"""vx10: the sentence splitter must not split inside abbreviations, initials, decimals, times,
URLs, list markers or ellipses, and must drop a chunk with nothing to say.

The splitter lives in voxa/speakstream.py. ``_iter_sentence_ends`` yields the index just after
every genuine sentence end; a case below asserts those indices are exactly where a real sentence
ends and nowhere inside the tricky token. One test per case (cases from scorbo2/TalkWithMe's
splitter, MIT).
"""

from __future__ import annotations

from voxa.speakstream import SentenceFeeder, _iter_sentence_ends


def _boundaries(text: str) -> list[int]:
    return list(_iter_sentence_ends(text))


def test_does_not_split_inside_title_abbreviation() -> None:
    text = "Dr. Smith went home."
    # only the final period is a sentence end; "Dr." is not.
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_mr_mrs() -> None:
    text = "Mr. and Mrs. Jones left."
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_u_s_acronym() -> None:
    text = "The U.S. Army trained."
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_etc_and() -> None:
    text = "Buy fruit etc. now."
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_initials() -> None:
    text = "J. R. R. Tolkien wrote."
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_eg_and_ie() -> None:
    text = "Use fruit, e.g. apples, i.e. pears."
    assert _boundaries(text) == [len(text)]


def test_does_not_split_inside_decimals_and_versions() -> None:
    assert _boundaries("The disk is 3.5 GB now.") == [len("The disk is 3.5 GB now.")]
    assert _boundaries("version 11.26.4 is out.") == [len("version 11.26.4 is out.")]


def test_does_not_split_inside_times() -> None:
    text = "Meeting at 3:30 p.m. sharp."
    assert _boundaries(text) == [len(text)]


def test_splits_numbered_list_into_two_items_never_after_the_marker() -> None:
    text = "1. Install it. 2. Run it."
    # a boundary after the first item and after the second, never after "1." or "2."
    assert _boundaries(text) == [text.index("it.") + 3, len(text)]


def test_does_not_split_inside_urls_and_domains() -> None:
    assert _boundaries("see rhymusic.com now") == []
    assert _boundaries("crhy.github.io is the repo.") == [len("crhy.github.io is the repo.")]


def test_does_not_split_inside_ellipsis() -> None:
    text = "Well... ok."
    assert _boundaries(text) == [len(text)]
    assert _boundaries("Wait… ok.") == [len("Wait… ok.")]


def test_feeder_splits_numbered_list_into_two_pieces() -> None:
    feeder = SentenceFeeder()
    pieces = feeder.feed("1. Install the app first. ")
    pieces += feeder.feed("2. Run the app now.")
    pieces += feeder.finish()
    assert pieces == ["1. Install the app first.", "2. Run the app now."]


def test_feeder_keeps_abbreviation_whole_in_a_piece() -> None:
    feeder = SentenceFeeder()
    assert feeder.feed("The U.S. Army is huge. ") == ["The U.S. Army is huge."]


def test_feeder_skips_a_chunk_that_is_only_a_source_tag() -> None:
    feeder = SentenceFeeder()
    assert feeder.feed("(SpacedFacts1226.md:15)") == []
    assert feeder.finish("(SpacedFacts1226.md:15)") == []


def test_feeder_skips_a_chunk_that_is_only_punctuation() -> None:
    feeder = SentenceFeeder()
    assert feeder.finish("...") == []
    assert feeder.finish("!!!") == []


def test_feeder_skips_a_chunk_that_is_only_an_emoji() -> None:
    feeder = SentenceFeeder()
    assert feeder.finish("😀🎉") == []
