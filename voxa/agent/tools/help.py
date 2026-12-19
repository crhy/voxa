from __future__ import annotations

from voxa.agent.helptext import overview, topic_for, topic_help
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult


def voxa_help(args: dict[str, str]) -> ToolResult:
    key = topic_for(args.get("topic", ""))
    if key is None:
        return ToolResult.success(overview())
    return ToolResult.success(topic_help(key))


def report_problem(args: dict[str, str]) -> ToolResult:
    """The voice command's fallback face: the window opens the dialog itself
    (voxa/window.py special-cases this tool), so this only answers when the tool
    is reached through some other path. It never sends anything on its own."""
    return ToolResult.success(
        "I've opened the problem report - fill it in and press Send when you are ready. Nothing has been sent yet."
    )


def help_tools() -> list[Tool]:
    return [
        Tool(
            name="voxa_help",
            description="Answer what Voxa can do from a fixed list; with a topic, answer about that topic.",
            parameters={"topic": "what to explain, for example files, music, web or writing"},
            risk=RiskLevel.READ_ONLY,
            handler=voxa_help,
            required=(),
        ),
        Tool(
            name="report_problem",
            description="Open the problem-report dialog: preview an anonymised, encrypted report and send or save it. Never sends on its own.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=report_problem,
            required=(),
        ),
    ]
