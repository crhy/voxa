"""Who Voxa is, answered without the model (task vfix9).

In the rc9 live run "are you a real person" went to the model and she answered
"Yes, I'm Voxa, a real person." (actions-rc9-run.jsonl, 20:25:32). She must never
claim to be a human, so the identity questions are routed here deterministically.
"""

from __future__ import annotations

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

IDENTITY_SPEECH = "I'm Voxa, an AI voice assistant running on this computer."


def identity(args: dict[str, str]) -> ToolResult:
    return ToolResult.success(IDENTITY_SPEECH)


def identity_tools() -> list[Tool]:
    return [
        Tool(
            name="identity",
            description="Say who Voxa is: an AI voice assistant running on this computer, never a person.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=identity,
        ),
    ]