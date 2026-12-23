from __future__ import annotations

from dataclasses import dataclass

# The tool has nothing to say about this question: the brain answers it (#236).
ANSWER_IT = "answer it"


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    speech: str
    detail: str = ""

    @classmethod
    def success(cls, speech: str, detail: str = "") -> ToolResult:
        return cls(ok=True, speech=speech, detail=detail)

    @classmethod
    def failure(cls, speech: str, detail: str = "") -> ToolResult:
        return cls(ok=False, speech=speech, detail=detail)
