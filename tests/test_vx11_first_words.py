"""vx11 (#116 §3): her first words land within the small brain's own budget.

The 20 bench questions (tests/data/vx11_questions.txt) are exactly what
tools/first_words_bench.py asks; this checks the ROUTING of every one of them
with no model, no network and no settings: the small brain answers chit-chat,
lookups and - once the lookup landed - open "about" turns; the big brain takes
the genuinely multi-step turns and, on every turn, only ever CONTINUES the
small answer (no bridge line, no thinking status line).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voxa.agent.brains import choose_brain

QUESTIONS = Path(__file__).resolve().parent / "data" / "vx11_questions.txt"


def _rows() -> list[tuple[str, str]]:
    return [
        (line.split("\t", 1)[0], line.split("\t", 1)[1])
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


ROWS = _rows()


@pytest.mark.parametrize("kind,question", ROWS, ids=[f"{i}:{r[1][:40]}" for i, r in enumerate(ROWS)])
def test_every_bench_question_lands_on_the_expected_brain(kind: str, question: str) -> None:
    plain = choose_brain(question, tool_hit=False, last_brain=None, search_results=False)
    searched = choose_brain(question, tool_hit=False, last_brain=None, search_results=True)
    if kind == "chitchat":
        assert plain == searched == "small", question
    elif kind == "fact":
        assert plain == searched == "small", question
    elif kind == "about":
        assert plain == "big", question
        assert searched == "small", "a lookup answered this; the small brain answers from it"
    elif kind == "multi":
        assert plain == searched == "big", question
    else:  # pragma: no cover - the file itself stays honest about its kinds
        raise AssertionError(f"unknown kind {kind!r} for {question!r}")


def test_the_question_set_covers_the_whole_shape_of_a_conversation() -> None:
    kinds = [kind for kind, _ in ROWS]
    assert len(ROWS) == 20
    assert kinds.count("chitchat") == 4
    assert kinds.count("fact") == 7
    assert kinds.count("about") == 4
    assert kinds.count("multi") == 5


def test_the_bridge_line_and_the_thinking_status_line_are_gone() -> None:
    from voxa import query_controller

    assert not hasattr(query_controller, "BRIDGE_LINES")
    assert not hasattr(query_controller, "BRIDGE_SECONDS")
    assert not hasattr(query_controller, "THINKING_STATUS_LINE")
    assert not hasattr(query_controller, "THINKING_STATUS_SECONDS")
    # and the one thing that replaced them is part of the continuation, not a spoken line
    assert "?" not in query_controller.BIG_CONTINUATION
