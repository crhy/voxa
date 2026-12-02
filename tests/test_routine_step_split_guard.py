r"""Never-tested step-splitting helpers of voxa/agent/routines.py: _starts_with_verb, _split_ambiguous, split_steps.

The existing routine tests (test_agent_routines.py, test_routines_spoken.py) drive the public
surface (Routine, RoutineStore, create_reply, delete_reply, list_reply, parse_create,
parse_delete, parse_list, match, default_path) end to end, but the three helpers below had
ZERO word-boundary references in tests/ at this tip (measured: `git grep -cw <name> -- tests`
returned nothing for each of _starts_with_verb, _split_ambiguous and split_steps). This file
guards only those three names; the public surface stays as it is.

Measured contracts at this tip (re-probed in the task):
_start_verb takes the FIRST [a-z]+ run of text.strip().casefold() and is True only when that
whole word is in voxa.agent.planner.COMMAND_VERBS (42 verbs, pinned one row per verb below):
"open the gate" and "Turn on it" -> True (case-insensitive), "the gate opens", "say hello",
"opening the gate" (whole-word match), "" and "123 open" (no leading letter run) -> False.
_split_ambiguous starts from the whole part, splits on ", " then on " and ", and keeps a split
only when EVERY piece starts with a command verb: "turn on the lights and turn off the tv" ->
2 steps, "play the song and pause" -> ["play the song", "pause"], "say hello and open the
gate" -> ONE segment ("say" is not a verb), a part holding both separators splits twice
("open the file, close it and save it" -> 3 pieces).
split_steps first re.splits on the strong separators (r"\s+and then\s+|\s+then\s+|,\s+and\s+"),
runs each part through _split_ambiguous, then strips each result (.strip().strip(".!?,;"))
keeping non-empty results: "open the gate, then mute the volume" and
"open the gate and then mute the volume" -> ["open the gate", "mute the volume"],
"read the report and then close it." -> ["read the report", "close it"] (trailing period
stripped), "say hello" -> ["say hello"], "open the file and save it" -> 2 steps while
"read the book and the paper" -> 1 step (second piece has no verb), empty/blank -> [].

Pure parsing: no RoutineStore, no routines.json, no filesystem, no host, no network, no GTK,
no audio.
"""

from __future__ import annotations

import pytest

from voxa.agent import routines
from voxa.agent.planner import COMMAND_VERBS


# --- _starts_with_verb --------------------------------------------------------

_VERB_ROWS = [
    "bring", "check", "close", "compose", "copy", "dictate", "enter", "find",
    "focus", "go", "launch", "look", "maximize", "minimize", "move", "mute",
    "open", "paste", "pause", "play", "press", "put", "quit", "read", "reply",
    "resume", "save", "scroll", "search", "select", "send", "set", "show",
    "skip", "start", "stop", "switch", "turn", "type", "undo", "unmute", "write",
]


@pytest.mark.parametrize("verb", _VERB_ROWS)
def test_starts_with_verb_true_for_every_command_verb(verb):
    assert routines._starts_with_verb(f"{verb} the thing") is True


def test_command_verbs_set_is_the_measured_forty_two():
    assert set(COMMAND_VERBS) == set(_VERB_ROWS)


@pytest.mark.parametrize(
    "text",
    [
        "say hello",
        "the gate opens",
        "hello world",
        "opening the gate",  # whole-word match: "opening" is not "open"
        "plays the song",
        "then close it",
    ],
)
def test_starts_with_verb_false_for_non_verbs(text):
    assert routines._starts_with_verb(text) is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Turn on it", True),  # case-insensitive
        ("OPEN the gate", True),
        ("The Gate Opens", False),
    ],
)
def test_starts_with_verb_is_case_insensitive(text, expected):
    assert routines._starts_with_verb(text) is expected


@pytest.mark.parametrize("text", ["123 open", "13 o clock", "3d open the gate"])
def test_starts_with_verb_false_when_no_leading_letter_run(text):
    assert routines._starts_with_verb(text) is False


def test_starts_with_verb_false_for_empty_text():
    assert routines._starts_with_verb("") is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [("  open it  ", True), ("\tturn it down\n", True), ("   ", False)],
)
def test_starts_with_verb_ignores_surrounding_whitespace(text, expected):
    assert routines._starts_with_verb(text) is expected


# --- _split_ambiguous ---------------------------------------------------------

@pytest.mark.parametrize(
    ("part", "expected"),
    [
        ("turn on the lights and turn off the tv", ["turn on the lights", "turn off the tv"]),
        ("play the song and pause", ["play the song", "pause"]),
        ("play the song and pause and open the gate", ["play the song", "pause", "open the gate"]),
        ("open the gate, close it", ["open the gate", "close it"]),  # ", " handled
        ("open the file, close it and save it", ["open the file", "close it", "save it"]),  # both separators: splits twice
    ],
)
def test_split_ambiguous_splits_when_every_piece_starts_with_a_verb(part, expected):
    assert routines._split_ambiguous(part) == expected


@pytest.mark.parametrize(
    "part",
    [
        "say hello and open the gate",  # left side is not a verb
        "open the gate and the curtain",  # right side is not a verb
        "read the book and the paper",
        "say hello, open the gate",  # ", " also only splits all-verb pieces
    ],
)
def test_split_ambiguous_keeps_segment_whole_when_a_piece_is_not_a_verb(part):
    assert routines._split_ambiguous(part) == [part]


@pytest.mark.parametrize("part", ["open the gate", "turn on the lights"])
def test_split_ambiguous_no_separator_returns_single_segment(part):
    assert routines._split_ambiguous(part) == [part]


# --- split_steps --------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("open the gate, then mute the volume", ["open the gate", "mute the volume"]),
        ("open the gate and then mute the volume", ["open the gate", "mute the volume"]),
        ("open the gate, and close it", ["open the gate", "close it"]),  # ", and" is a strong separator
        ("stop the song, and start the timer and set an alarm", ["stop the song", "start the timer", "set an alarm"]),
        ("turn on the lights, and turn off the tv, and play the radio", ["turn on the lights", "turn off the tv", "play the radio"]),
    ],
)
def test_split_steps_splits_on_strong_separators(text, expected):
    assert routines.split_steps(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("open the file and save it", ["open the file", "save it"]),  # both sides are verbs
        ("read the book and the paper", ["read the book and the paper"]),  # second piece has no verb
    ],
)
def test_split_steps_splits_on_ambiguous_and_only_when_all_verbs(text, expected):
    assert routines.split_steps(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("read the report and then close it.", ["read the report", "close it"]),  # trailing period stripped
        ("open the gate. then close it!", ["open the gate", "close it"]),
        (" open the gate then close it ", ["open the gate", "close it"]),  # outer spaces stripped
    ],
)
def test_split_steps_strips_punctuation_and_spaces(text, expected):
    assert routines.split_steps(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("say hello", ["say hello"]), ("open the gate", ["open the gate"])],
)
def test_split_steps_single_step_phrases(text, expected):
    assert routines.split_steps(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_split_steps_empty_or_blank_input_is_empty(text):
    assert routines.split_steps(text) == []
