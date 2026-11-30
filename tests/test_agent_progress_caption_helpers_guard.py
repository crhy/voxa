"""Never-tested caption helpers in voxa/agent/progress.py.

working_caption is already guarded by tests/test_progress_captions.py; its five
private helpers (_generic, _fill, _parse, _normalise_folder, _fit) had ZERO test
references at this tip. This is a plain offline guard of what the code measures
there: the bracket-free generic form, the string.Formatter parse of the caption
templates, the folder-name normalisation behind _NORMALISED, and the 40-character
word-break fit. stdlib only, no GTK, no network, no hearing/audio behaviour.
"""

from __future__ import annotations

from voxa.agent.progress import (
    _fill,
    _fit,
    _generic,
    _normalise_folder,
    _parse,
)


def test_generic_first_word_plus_ellipsis():
    assert _generic("Open website now") == "Open…"


def test_parse_template_fields():
    assert _parse("A {x} {y!r} {1:{w}}> z") == [
        ("A ", "x", "", None),
        (" ", "y", "", "r"),
        (" ", "1", "{w}", None),
        ("> z", None, None, None),
    ]


def test_fill_substitutes_and_normalises_destination():
    args = {"name": "A", "destination": "the my Documents"}
    assert _fill("Copying {name} to {destination}…", args) == "Copying A to My Documents…"


def test_normalise_folder_strips_leading_the_or_my_and_capitalises():
    assert _normalise_folder("The my Documents") == "My Documents"
    assert _normalise_folder("my Downloads") == "Downloads"
    assert _normalise_folder("Downloads") == "Downloads"
    assert _normalise_folder("") == ""


def test_fit_keeps_short_captions():
    assert _fit("short…") == "short…"


def test_fit_word_breaks_long_captions_at_39():
    assert _fit("word " * 10) == "word word word word word word word…"
    assert len(_fit("word " * 10)) == 35
    assert _fit("word " * 20) == "word word word word word word word…"
    assert _fit("x" * 50) == "x" * 39 + "…"
    assert len(_fit("x" * 50)) == 40
