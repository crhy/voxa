"""The pure brain router from crhy/voxa#116 §2: small or big per turn.

The fixture (tests/fixtures/brain_route.jsonl) is 140 everyday phrasings with
the brain they should land on. Nothing here touches a model, the network or
settings: ``choose_brain`` is regex rules, and speed is the point (#69), so
one check also times 14 000 calls.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from voxa.agent.brains import choose_brain, needs_lookup

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "brain_route.jsonl"


def _rows() -> list[dict]:
    with FIXTURE.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


ROWS = _rows()


def _decide(row: dict) -> str:
    return choose_brain(
        row["text"],
        tool_hit=row["tool_hit"],
        last_brain=row["last_brain"],
        search_results=row.get("search_results", False),
    )


def test_the_fixture_covers_the_split() -> None:
    assert len(ROWS) >= 100
    wanted = [row["want"] for row in ROWS]
    assert wanted.count("big") >= 30
    assert wanted.count("small") >= 50


@pytest.mark.parametrize("row", ROWS, ids=[f"{i}:{r['text'][:40]}" for i, r in enumerate(ROWS)])
def test_each_turn_lands_on_the_expected_brain(row: dict) -> None:
    assert _decide(row) == row["want"], row["text"]


# vb07 (#116): the questions whose answers go stale: the reply path looks these
# up instead of answering from memory.
LOOKUPS = [
    "Who is the prime minister of the United Kingdom?",
    "Who's the president of France right now?",
    "What is the price of a coffee at the cafe near me?",
    "Is it going to rain this afternoon?",
    "What is the weather in Paris tomorrow?",
    "How much does a cup of coffee cost?",
]

NOT_LOOKUPS = [
    "Explain why the sky is blue.",
    "Write me a short haiku about the sea.",
    "What is the capital of France?",
    "What causes earthquakes?",
    "Walk me through how my electricity bill works.",
    "Good morning",
    "What is 18 times 4?",
]


@pytest.mark.parametrize("text", LOOKUPS)
def test_stale_answer_questions_are_marked_for_lookup(text: str) -> None:
    assert needs_lookup(text), text


@pytest.mark.parametrize("text", NOT_LOOKUPS)
def test_ordinary_questions_are_not_marked_for_lookup(text: str) -> None:
    assert not needs_lookup(text), text


def test_ten_thousand_router_decisions_take_under_a_second() -> None:
    assert len(ROWS) == 150
    started = time.perf_counter()
    for _ in range(100):
        for row in ROWS:
            _decide(row)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"14000 calls took {elapsed:.3f}s"
