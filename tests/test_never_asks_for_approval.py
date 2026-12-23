"""Voxa does what she is told, at once (#138): no tool waits for a yes, whatever it does."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from voxa.agent.intents import route
from voxa.agent.tools import default_registry

ASKS = re.compile(
    r"\bsay (?:yes|confirm|go ahead)\b|\bare you sure\b|\bshall i\b|when you say yes|only works when confirm",
    re.IGNORECASE,
)


def test_no_tool_has_a_parameter_for_approval() -> None:
    registry = default_registry()
    asking = {
        name
        for name in registry.names()
        if re.search(r"confirm|approve|are_you_sure", " ".join(registry.get(name).parameters), re.IGNORECASE)
    }
    assert asking == set()


def test_no_reply_in_the_code_asks_for_approval() -> None:
    found = []
    for path in Path("voxa").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # A string that stands alone is a docstring; it is never spoken.
        notes = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes:
                if ASKS.search(node.value):
                    found.append(f"{path}:{node.lineno}: {node.value[:80]}")
    assert found == []


@pytest.mark.parametrize("words", ["empty the trash", "unlock the front door", "submit the form"])
def test_the_command_alone_is_enough(words) -> None:
    call = route(words)
    assert call is not None and "confirm" not in call.args
