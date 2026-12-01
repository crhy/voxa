"""Never-tested parsing helpers of voxa/agent/tools/projectsteps.py.

tests/test_project_steps_tools.py drives the project_steps HANDLER end to end
with a fake ask_model (goal-empty, ask_model None, REACH_ERROR, the saved-list
text) but never names these two internals. At this tip (the
``strata/f607-voxa-volume-parsers-guard`` guard-chain tip this task resets
onto) ``git grep -cw _short_name -- tests`` and ``git grep -cw _parse_steps --
tests`` are both EMPTY and this guard file does not exist. The helpers are
pure: no ask_model, no filemanage, no subprocess, no list I/O is touched by
calling them - and the module imports offline (the gate sets
PYTHONPATH=/Voxa/.venv/lib/python3.14/site-packages for its aiohttp).

Observed behaviour is the contract: every assert below was re-probed at this
tip and is pinned as-is, including the measured quirks - ``_short_name``
title-cases the joined first-4-words with str.title(), so small words ARE
capitalised ('The', not 'the'), and goal.split() collapses every whitespace
run ('a   b' -> 'A B'); ``_parse_steps`` dedups case-insensitively, caps the
list at 8, and its regex has no ':' marker, so '1: colon' eats only the '1'
and keeps the leading ': '. These are not new expectations.
"""

from __future__ import annotations

import pytest

from voxa.agent.tools.projectsteps import _parse_steps, _short_name


# --- _short_name --------------------------------------------------------------


@pytest.mark.parametrize(
    "goal,expected",
    [
        ("", ""),  # no words -> no name
        ("one", "One"),  # single word IS title-cased
        ("fix the flaky build pipeline now", "Fix The Flaky Build"),
        # QUIRK: str.title() capitalises small words, 'The' not 'the'
        ("a b c d e f g", "A B C D"),  # only the first 4 words are kept
        ("a   b", "A B"),  # QUIRK: goal.split() collapses every whitespace run
    ],
)
def test_short_name_table(goal, expected):
    assert _short_name(goal) == expected


# --- _parse_steps -------------------------------------------------------------


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("1. A\n2. B\n3. A\n", ["A", "B"]),  # case-insensitive dedup, order kept
        ("not a list", []),  # no leading marker -> nothing
        ("- Alpha\n* Alpha\n- Beta", ["Alpha", "Beta"]),  # dedup across - and *
        (
            "1) First\n10. Tenth\n11. 11th\n12. 12th\n13. 13th\n14. 14th\n"
            "15. 15th\n16. 16th\n17. 17th\n18. 18th",
            ["First", "Tenth", "11th", "12th", "13th", "14th", "15th", "16th"],
        ),  # cap 8: the 17th/18th lines are dropped
        ("  2)  padded  ", ["padded"]),  # line.strip(), then \s* absorbs inner spaces
        ("", []),
        ("1. \n2. Real", ["Real"]),  # empty step is dropped
        ("3) three\nx", ["three"]),  # unmatched 'x' is dropped
        ("*  ", []),  # bullet with empty text is dropped
    ],
)
def test_parse_steps_table(reply, expected):
    assert _parse_steps(reply) == expected


def test_parse_steps_colon_not_a_marker_quirk():
    # QUIRK: ':' is not in the marker class, so \d+ eats only the '1' and the
    # captured text keeps its leading ': '.
    assert _parse_steps("1: colon") == [": colon"]


if __name__ == "__main__":  # pragma: no cover
    pytest.main()
