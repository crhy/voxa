from __future__ import annotations

from voxa.agent import datemath
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

_FAILURE = "I could not work that out."


def date_math(args: dict[str, str]) -> ToolResult:
    speech = datemath.answer(args.get("question", ""))
    if speech is None:
        return ToolResult.failure(_FAILURE)
    return ToolResult.success(speech)


def datemath_tools() -> list[Tool]:
    return [
        Tool(
            name="date_math",
            description="Answer how many days are in a year, a month, or whether a year is a leap year, exactly, without the AI model.",
            parameters={"question": "the days-in-year, leap-year or days-in-month question"},
            risk=RiskLevel.READ_ONLY,
            handler=date_math,
        ),
    ]