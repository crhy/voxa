"""Speaking a secret by voice keeps its value out of the action log (#41 remainder, f643).

Offline only: a fake keyring backend and a tempdir log. What must hold:
save_secret and forget_secret are reachable through the default registry and
speak the key name only, and a record carrying the value is written to the
JSONL without it - the redaction sits at the ActionLog.append chokepoint, so
every log site is covered. No describe_secret tool in this slice.
"""

from __future__ import annotations

import pytest

from voxa.agent import secrets
from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.registry import ToolRegistry
from voxa.agent.tools import default_registry
from voxa.agent.tools import secrets as secret_tools

SECRET = "zephyr-9317-trove"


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


def test_save_secret_stores_and_speaks_the_key_only(registry, backend):
    result = registry.call("save_secret", {"name": "My WiFi Password", "value": SECRET})
    assert result.ok
    assert result.speech == "Saved wifi_password in your keyring."
    assert SECRET not in result.speech + result.detail
    assert backend.data == {"voxa/wifi_password": SECRET}


def test_secret_value_never_reaches_the_written_log(registry, tmp_path):
    result = registry.call("save_secret", {"name": "wifi password", "value": SECRET})
    assert result.ok
    log = ActionLog(tmp_path / "actions.jsonl")
    log.append(
        ActionRecord(
            time="2026-12-10T09:00:00",
            heard=f"save my wifi password {SECRET}",
            route="tool",
            tool="save_secret",
            args={"name": "wifi password", "value": SECRET},
            ok=True,
            speech="Saved wifi_password in your keyring.",
            detail=f"kept {SECRET} in the keyring",
        )
    )
    written = (tmp_path / "actions.jsonl").read_text(encoding="utf-8")
    assert SECRET not in written
    fragments = {
        SECRET[start:end] for start in range(len(SECRET)) for end in range(start + 4, len(SECRET) + 1)
    }
    assert not any(fragment in written for fragment in fragments)
    record = log.read()[0]
    assert list(record) == ["time", "heard", "route", "tool", "args", "ok", "speech", "detail", "ms"]
    assert record["tool"] == "save_secret"
    assert record["ok"] is True
    assert record["speech"] == "Saved wifi_password in your keyring."
    assert record["heard"].startswith("save my wifi password")
    assert SECRET not in record["heard"] + record["args"]["value"] + record["detail"]


def test_forget_secret_works_and_speaks_the_key_only(registry, backend):
    assert registry.call("save_secret", {"name": "wifi password", "value": SECRET}).ok
    result = registry.call("forget_secret", {"name": "wifi password"})
    assert result.ok
    assert result.speech == "Forgotten wifi_password."
    assert SECRET not in result.speech + result.detail
    assert backend.data == {}


def test_only_save_and_forget_are_registered(registry):
    names = registry.names()
    assert "save_secret" in names
    assert "forget_secret" in names
    assert "describe_secret" not in names