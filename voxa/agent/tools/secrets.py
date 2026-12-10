"""Voice tools for secrets (#41): keep, forget and ask about a secret by name.

The value never leaves the keyring and never reaches the action log: every spoken
reply names the secret, and every value handled here is registered for redaction
(voxa/agent/actionlog.py) before the tool returns.
"""

from __future__ import annotations

from collections.abc import Callable

from voxa.agent.actionlog import register_secret_value
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.secrets import SecretStore, default_store

# The store the tools use: the app or a test injects one, default_store() otherwise.
get_store: Callable[[], SecretStore] | None = None


def _store() -> SecretStore:
    if get_store is not None:
        return get_store()
    return default_store()


def _save_handler(args: dict[str, str]) -> ToolResult:
    value = args.get("value", "")
    result = _store().store(args.get("name", ""), value)
    register_secret_value(value)
    return result


def _forget_handler(args: dict[str, str]) -> ToolResult:
    return _store().forget(args.get("name", ""))


def _describe_handler(args: dict[str, str]) -> ToolResult:
    return _store().describe(args.get("name", ""))


def secret_tools() -> list[Tool]:
    return [
        Tool(
            name="save_secret",
            description="Keep a secret in the system keyring under a name, from something said out loud. The value is never said back, only its name.",
            parameters={
                "name": "the secret's name, as spoken, e.g. wifi password",
                "value": "the secret's value, said out loud",
            },
            risk=RiskLevel.EXTERNAL_WRITE,
            handler=_save_handler,
            required=("name", "value"),
        ),
        Tool(
            name="forget_secret",
            description="Forget a secret kept in the system keyring, by name.",
            parameters={"name": "the secret's name, as spoken"},
            risk=RiskLevel.EXTERNAL_WRITE,
            handler=_forget_handler,
            required=("name",),
        ),
        Tool(
            name="describe_secret",
            description="Say whether a secret is kept in the system keyring, by name, without repeating its value.",
            parameters={"name": "the secret's name, as spoken"},
            risk=RiskLevel.READ_ONLY,
            handler=_describe_handler,
            required=("name",),
        ),
    ]