from __future__ import annotations

import logging
import time

import pytest

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import TIMEOUT_SLACK_SECONDS, Tool, ToolError, ToolRegistry
from voxa.agent.result import ToolResult
from voxa.agent.tools import default_registry


def _tool(name: str, handler=None, required=(), parameters=None, risk=RiskLevel.READ_ONLY):
    return Tool(
        name=name,
        description=f"do {name}",
        parameters=parameters if parameters is not None else {"url": "the url"},
        risk=risk,
        handler=handler or (lambda args: ToolResult.success(f"Opening {name}.")),
        required=required,
    )


def test_register_get_names():
    registry = ToolRegistry()
    registry.register(_tool("open_url"))
    registry.register(_tool("copy_text"))
    assert registry.names() == ["copy_text", "open_url"]
    assert registry.get("open_url").name == "open_url"
    with pytest.raises(ToolError):
        registry.get("nope")


def test_duplicate_name_raises():
    registry = ToolRegistry()
    registry.register(_tool("open_url"))
    with pytest.raises(ToolError):
        registry.register(_tool("open_url"))


def test_describe():
    registry = ToolRegistry()
    registry.register(
        _tool(
            "open_url",
            parameters={"url": "the url", "tab": "which tab"},
            risk=RiskLevel.REVERSIBLE,
        )
    )
    assert registry.describe() == "open_url(url, tab): do open_url"


def test_validate_strips_and_converts():
    registry = ToolRegistry()
    registry.register(_tool("open_url", parameters={"url": "the url", "n": "count"}))
    assert registry.validate("open_url", {"url": " x ", "n": 3}) == {"url": "x", "n": "3"}


def test_validate_unknown_argument():
    registry = ToolRegistry()
    registry.register(_tool("open_url"))
    with pytest.raises(ToolError):
        registry.validate("open_url", {"bogus": "x"})


def test_validate_missing_and_blank_required():
    registry = ToolRegistry()
    registry.register(_tool("open_url", required=("url",)))
    with pytest.raises(ToolError):
        registry.validate("open_url", {})
    with pytest.raises(ToolError):
        registry.validate("open_url", {"url": "   "})


def test_call_returns_handler_result():
    registry = ToolRegistry()
    registry.register(_tool("open_url"))
    result = registry.call("open_url", {"url": "gmail.com"})
    assert result.ok is True
    assert result.speech == "Opening open_url."


def test_call_handler_exception(caplog):
    """Issue #175: a failed tool names its reason - the exception in the log, a short
    sanitized reason in the spoken failure - and the ARGS stay out of both."""
    def boom(args):
        raise RuntimeError("kaboom")

    registry = ToolRegistry()
    registry.register(_tool("open_url", handler=boom))
    with caplog.at_level(logging.WARNING):
        result = registry.call("open_url", {"url": "x"})
    assert result.ok is False
    assert result.speech == "That didn't work: kaboom."
    assert result.detail == "kaboom"
    assert any("open_url" in record.message and "kaboom" in record.message
               for record in caplog.records)


def test_call_handler_exception_without_a_message():
    def boom(args):
        raise RuntimeError()

    registry = ToolRegistry()
    registry.register(_tool("open_url", handler=boom))
    result = registry.call("open_url", {"url": "x"})
    assert result.ok is False
    assert result.speech == "That didn't work."
    assert result.detail == ""


def test_call_unknown_tool_raises():
    registry = ToolRegistry()
    with pytest.raises(ToolError):
        registry.call("ghost", {})


def test_call_cuts_a_tool_off_at_its_declared_timeout():
    """vrel6 (crhy/voxa#161): a tool that runs past timeout_seconds is stopped
    and reported, rather than holding the agent until it finishes."""
    def hangs(args):
        time.sleep(30)
        return ToolResult.success("never says this")

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="slow",
            description="takes far too long",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=hangs,
            timeout_seconds=0.2,
        )
    )
    started = time.monotonic()
    result = registry.call("slow", {})
    elapsed = time.monotonic() - started
    assert result.ok is False
    assert result.speech == "That took too long, so I stopped it."
    assert elapsed < 5.0


def test_every_tool_has_time_for_its_work():
    """crhy/voxa#161: a tool is cut off at timeout_seconds while its work is still going on.
    Every tool declares the longest its steps may take, added up from the same named constants
    its handler gives its host commands, and is given that plus the slack."""
    registry = default_registry()
    too_short = sorted(
        name
        for name in registry.names()
        if registry.get(name).timeout_seconds < registry.get(name).work_seconds + TIMEOUT_SLACK_SECONDS
    )
    assert too_short == [], f"cut off before their work can finish: {', '.join(too_short)}"


def test_policy_grants_nothing_and_asks_nothing():
    # No guardrail: needs_confirmation is gone; RiskLevel stays plain metadata.
    from voxa.agent import policy

    assert not hasattr(policy, "needs_confirmation")
    assert RiskLevel.READ_ONLY < RiskLevel.SENSITIVE


def test_toolresult_success_failure():
    ok = ToolResult.success("Opening Gmail.")
    bad = ToolResult.failure("That didn't work.", detail="boom")
    assert (ok.ok, ok.speech, ok.detail) == (True, "Opening Gmail.", "")
    assert (bad.ok, bad.speech, bad.detail) == (False, "That didn't work.", "boom")
