"""Spoken secret saving and forgetting routes to the keyring tools, not plain facts (#41, f661).

Before f661 every secret utterance returned None or `remember_fact`, which reads the
value back aloud - exactly what the intents.py design comment forbids. What must hold:
"remember my password is ..." / "set my password to ..." route to `save_secret` with the
name and value, "forget my wifi password" routes to `forget_secret` with the qualified
name, the fridge memory utterances stay plain facts, and the routed calls run through the
FakeBackend keyring with the value absent from speech and detail.
"""

from __future__ import annotations

import pytest

from voxa.agent import secrets
from voxa.agent.intents import route
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import ToolRegistry
from voxa.agent.tools import default_registry
from voxa.agent.tools import secrets as secret_tools

SECRET = "hunter2"


class FakeBackend:
    """A keyring in memory: records the keys it was given."""

    label = "fake"

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str:
        return self.data.get(key, "")

    def set(self, key: str, value: str) -> bool:
        self.data[key] = value
        return True

    def delete(self, key: str) -> bool:
        return self.data.pop(key, None) is not None


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def registry(monkeypatch, backend) -> ToolRegistry:
    monkeypatch.setattr(secret_tools, "get_store", lambda: secrets.SecretStore(backend))
    return default_registry()


def test_secret_utterances_route_to_the_keyring_tools():
    cases = [
        ("remember my password is hunter2", "save_secret", {"name": "password", "value": "hunter2"}),
        ("set my password to hunter2", "save_secret", {"name": "password", "value": "hunter2"}),
        ("save my pin 1234", "save_secret", {"name": "pin", "value": "1234"}),
        ("store my token abc123", "save_secret", {"name": "token", "value": "abc123"}),
        ("forget my wifi password", "forget_secret", {"name": "wifi password"}),
        ("forget my password", "forget_secret", {"name": "password"}),
        ("forget my pin", "forget_secret", {"name": "pin"}),
    ]
    for phrase, tool, args in cases:
        r = route(phrase)
        assert r is not None and r.tool == tool, f"{phrase!r} -> {r}"
        assert r.args == args, f"{phrase!r} -> {r.args}"


def test_memory_facts_stay_plain():
    cases = [
        ("hey remember that the wifi password is on the fridge", "remember_fact"),
        ("don't forget that the wifi password is on the fridge", "remember_fact"),
        ("hey forget about the wifi password", "forget_fact"),
        ("please forget what I told you about the wifi password", "forget_fact"),
        ("remember my car registration expires in May", "remember_fact"),
        ("what do you remember about the wifi password", "recall_fact"),
        ("hey what do you know about the wifi password", "recall_fact"),
    ]
    for phrase, expected in cases:
        r = route(phrase)
        assert r is not None and r.tool == expected, f"{phrase!r} -> {r}"


def test_routed_save_stores_the_value_and_speaks_the_key_only(registry, backend):
    r = route("remember my password is hunter2")
    assert r is not None and r.tool == "save_secret"
    result = registry.call(r.tool, r.args)
    assert result.ok
    assert SECRET not in result.speech + result.detail
    assert backend.data == {"voxa/password": SECRET}


def test_routed_forget_removes_the_stored_value(registry, backend):
    assert registry.call("save_secret", {"name": "wifi password", "value": SECRET}).ok
    r = route("forget my wifi password")
    assert r is not None and r.tool == "forget_secret"
    result = registry.call(r.tool, r.args)
    assert result.ok
    assert SECRET not in result.speech + result.detail
    assert backend.data == {}


def test_both_secret_tools_are_registered_at_external_write(registry):
    names = registry.names()
    assert "save_secret" in names
    assert "forget_secret" in names
    assert registry.get("save_secret").risk == RiskLevel.EXTERNAL_WRITE
    assert registry.get("forget_secret").risk == RiskLevel.EXTERNAL_WRITE