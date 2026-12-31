from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from voxa.agent.policy import RiskLevel
from voxa.agent.result import ToolResult

log = logging.getLogger(__name__)

Handler = Callable[[dict[str, Any]], ToolResult]

# A tool's timeout must cover the longest its steps may take plus this slack, so a host
# command that runs near its own timeout is not cut off while it is still working
# (crhy/voxa#161).
TIMEOUT_SLACK_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, str]
    risk: RiskLevel
    handler: Handler
    required: tuple[str, ...] = ()
    timeout_seconds: float = 15.0
    # The longest its steps may take, added up from the same named constants the handler
    # gives its host commands.
    work_seconds: float = 0.0


def work_tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, str],
    risk: RiskLevel,
    handler: Handler,
    required: tuple[str, ...] = (),
    work_seconds: float,
    timeout_seconds: float | None = None,
) -> Tool:
    """A tool whose timeout covers its work plus the slack, so the two can not drift apart."""
    return Tool(
        name=name,
        description=description,
        parameters=parameters,
        risk=risk,
        handler=handler,
        required=required,
        work_seconds=work_seconds,
        timeout_seconds=(
            work_seconds + TIMEOUT_SLACK_SECONDS if timeout_seconds is None else timeout_seconds
        ),
    )


class ToolError(Exception):
    """Raised when a tool can not be registered, found, or validated."""


class ToolTimeout(Exception):
    """Raised when a tool's handler runs past its declared timeout_seconds."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool: {name}")
        return tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        lines = []
        for name in self.names():
            tool = self._tools[name]
            args = ", ".join(tool.parameters)
            lines.append(f"{name}({args}): {tool.description}")
        return "\n".join(lines)

    def validate(self, name: str, args: dict[str, Any]) -> dict[str, str]:
        tool = self.get(name)
        cleaned: dict[str, str] = {}
        for key, value in args.items():
            if key not in tool.parameters:
                raise ToolError(f"unknown argument for tool {name}: {key}")
            cleaned[key] = str(value).strip()
        for key in tool.required:
            if not cleaned.get(key):
                raise ToolError(f"missing required argument for tool {name}: {key}")
        return cleaned

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        cleaned = self.validate(name, args)
        tool = self.get(name)
        try:
            return self._call_within_timeout(tool, cleaned)
        except ToolTimeout as exc:
            log.warning("tool %s timed out: %s", name, exc)
            return ToolResult.failure("That took too long, so I stopped it.", detail=str(exc))
        except Exception as exc:
            # Issue #175: the cause has to surface - the exception in the log, and a short
            # sanitized reason in the spoken failure. The ARGS stay out of both: they may
            # carry secrets or transcribed text.
            log.warning("tool %s failed: %s", name, exc)
            reason = " ".join(str(exc).split())[:100].strip().rstrip(".")
            speech = f"That didn't work: {reason}." if reason else "That didn't work."
            return ToolResult.failure(speech, detail=str(exc))

    def _call_within_timeout(self, tool: Tool, cleaned: dict[str, str]) -> ToolResult:
        """Run the handler, cutting it off when its timeout_seconds runs out (#161).

        The handler runs on its own daemon thread so a hung tool can be
        abandoned: Python can not kill a thread, so the abandoned handler keeps
        running and its late result is dropped. A handler that raises is
        re-raised here so call() reports it as before.
        """
        if tool.timeout_seconds <= 0:
            return tool.handler(cleaned)
        outcome: dict[str, Any] = {}

        def run() -> None:
            try:
                outcome["result"] = tool.handler(cleaned)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
                outcome["error"] = exc

        worker = threading.Thread(target=run, name=f"tool-{tool.name}", daemon=True)
        worker.start()
        worker.join(tool.timeout_seconds)
        if worker.is_alive():
            raise ToolTimeout(f"{tool.name} ran past its {tool.timeout_seconds:g}s limit")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["result"]
