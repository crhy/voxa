"""Voice tools for the secret store: keep a secret by voice, forget it by name (#41).

The value is spoken once into the keyring and never comes back out: the reply
names the key only, and the action log masks any registered value at its one
chokepoint (voxa/agent/actionlog.py). This is privacy plumbing, not a refusal -
Voxa has no guardrails, so nothing here asks or refuses beyond what the store
itself reports.
"""

from __future__ import annotations

from collections.abc import Callable

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.secrets import SecretStore, default_store

# The keyring store the handlers use: the wired helper, or the one this machine has.
get_store: Callable[[], SecretStore] | None = None


def _store() -> SecretStore:
    return get_store() if get_store is not None else default_store()


def _save_handler(args: dict[str, str]) -> ToolResult:
    return _store().store(args.get("name", ""), args.get("value", ""))


def _forget_handler(args: dict[str, str]) -> ToolResult:
    return _store().forget(args.get("name", ""))


def secret_tools() -> list[Tool]:
    return [
        Tool(
            name="save_secret",
            description=(
                "Keep a secret in the system keyring under its name, e.g. wifi password; "
                "the value is never said back and never reaches the action log."
            ),
            parameters={
                "name": "the secret's name, spoken, e.g. wifi password",
                "value": "the secret value itself, spoken once",
            },
            risk=RiskLevel.EXTERNAL_WRITE,
            handler=_save_handler,
            required=("name", "value"),
        ),
        Tool(
            name="forget_secret",
            description="Forget a secret kept in the system keyring, by its name.",
            parameters={"name": "the secret's name, spoken, e.g. wifi password"},
            risk=RiskLevel.EXTERNAL_WRITE,
            handler=_forget_handler,
            required=("name",),
        ),
    ]