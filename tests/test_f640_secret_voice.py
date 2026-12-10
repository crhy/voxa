"""f640 (#41 remainder): a secret can be kept and forgotten by voice, and its value
never reaches the action log.

Offline only: a fake keyring backend and a tempdir log. The spoken reply names the
secret and never repeats the value; every value a secret tool handled is registered
for redaction, so no JSONL line carries it (voxa/agent/actionlog.py).
"""

from __future__ import annotations

import json

import pytest

from voxa.agent import actionlog
from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.secrets import NO_KEYRING, SecretStore
from voxa.agent.tools import default_registry
from voxa.agent.tools import secrets as secret_voice

SECRET = "hunter2keepme"


class FakeBackend:
    """A keyring in memory, exactly like tests/test_secrets.py's."""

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


@pytest.fixture(autouse=True)
def _clear_registry():
    """The redaction registry is per-process: clear it around every test."""
    actionlog.clear_registered_values()
    yield
    actionlog.clear_registered_values()


@pytest.fixture
def injected_store(monkeypatch) -> SecretStore:
    """The voice tools reach the fake keyring through the injected store callable."""
    store = SecretStore(FakeBackend())
    monkeypatch.setattr(secret_voice, "get_store", lambda: store)
    return store


def test_save_secret_through_the_default_registry_keeps_and_names_only(injected_store):
    result = default_registry().call("save_secret", {"name": "My WiFi Password", "value": SECRET})
    assert result.ok
    assert result.speech == "Saved wifi_password in your keyring."
    assert SECRET not in result.speech + result.detail
    assert injected_store.backend.data == {"voxa/wifi_password": SECRET}


def test_the_handled_value_never_reaches_the_jsonl(tmp_path, injected_store):
    default_registry().call("save_secret", {"name": "wifi password", "value": SECRET})
    log = ActionLog(tmp_path / "actions.jsonl")
    log.append(
        ActionRecord(
            time="2026-12-09T22:00:00",
            heard=f"save my wifi password as {SECRET}",
            route="tool",
            tool="save_secret",
            args={"name": "wifi password", "value": SECRET},
            ok=True,
            speech="Saved wifi_password in your keyring.",
            detail=f"kept {SECRET}",
        )
    )
    line = (tmp_path / "actions.jsonl").read_text(encoding="utf-8")
    for start in range(len(SECRET)):
        for end in range(start + 4, len(SECRET) + 1):
            assert SECRET[start:end] not in line
    record = json.loads(line)
    assert list(record) == ["time", "heard", "route", "tool", "args", "ok", "speech", "detail", "ms"]
    assert record["heard"] == "save my wifi password as (value)"
    assert record["args"] == {"name": "wifi password", "value": "(value)"}
    assert record["detail"] == "kept (value)"
    assert record["ok"] is True


def test_forget_by_name_and_describe_speak_the_name_not_the_value(injected_store):
    registry = default_registry()
    assert registry.call("save_secret", {"name": "wifi password", "value": SECRET}).ok
    described = registry.call("describe_secret", {"name": "wifi password"})
    assert described.ok
    assert described.speech == "You have wifi_password saved in your keyring."
    assert SECRET not in described.speech + described.detail
    forgotten = registry.call("forget_secret", {"name": "wifi password"})
    assert forgotten.ok
    assert forgotten.speech == "Forgotten wifi_password."
    assert SECRET not in forgotten.speech + forgotten.detail
    assert injected_store.backend.data == {}
    missing = registry.call("describe_secret", {"name": "the door code"})
    assert not missing.ok
    assert missing.speech == "I do not have the_door_code saved."


def test_without_a_keyring_the_store_failure_texts_are_unchanged(monkeypatch):
    store = SecretStore(None)
    assert not store.available()
    monkeypatch.setattr(secret_voice, "get_store", lambda: store)
    registry = default_registry()
    stored = registry.call("save_secret", {"name": "wifi password", "value": SECRET})
    assert not stored.ok
    assert stored.speech == NO_KEYRING
    assert stored.detail == ""
    described = registry.call("describe_secret", {"name": "wifi password"})
    assert not described.ok
    assert described.speech == NO_KEYRING
    assert not registry.call("forget_secret", {"name": "wifi password"}).ok


def test_a_value_below_the_masking_floor_is_left_alone(tmp_path):
    log = ActionLog(tmp_path / "actions.jsonl")
    actionlog.register_secret_value("abc12")  # 5 chars: below the floor, too common to mask
    log.append(ActionRecord(time="2026-12-09T22:00:00", heard="the code is abc12", route="tool"))
    first = (tmp_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()
    assert "abc12" in first[0]
    actionlog.register_secret_value(SECRET)
    log.append(ActionRecord(time="2026-12-09T22:01:00", heard=f"the code is {SECRET}", route="tool"))
    lines = (tmp_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()
    assert SECRET not in lines[1]


def test_the_secret_store_behaviour_is_exactly_as_today():
    backend = FakeBackend()
    store = SecretStore(backend)
    assert store.store("My WiFi Password", SECRET).ok
    assert backend.data == {"voxa/wifi_password": SECRET}
    assert store.lookup("wifi password") == SECRET
    assert store.describe("wifi password").speech == "You have wifi_password saved in your keyring."
    assert store.forget("wifi password").ok
    assert backend.data == {}
    assert store.lookup("wifi password") == ""