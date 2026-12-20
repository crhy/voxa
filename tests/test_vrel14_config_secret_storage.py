"""Issue #176: the config-file credentials live in the keyring, and config.json is owner-only.

A fake keyring backend stands in for the system one; the real helpers are never
run. What must hold: saving never writes the four credential fields into the
file, loading a config that still carries them in plaintext moves them to the
keyring once and leaves no plaintext copy behind, a machine with no keyring
keeps nothing anywhere, and the config file is 0600 on every write path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxa.agent.secrets import SecretStore
from voxa.backup import REDACTED_MARKER
from voxa.config import SECRET_FIELDS, ConfigStore, Settings

SECRETS = {
    "home_assistant_token": "ha-long-lived-token-value",
    "mail_password": "imap-hunter2",
    "exchange_key": "kraken-api-key",
    "exchange_secret": "kraken-api-secret",
}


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
def fake_home(tmp_path: Path, monkeypatch) -> Path:
    """A throwaway HOME: the store resolves its real default config path inside it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    return tmp_path


def _config_path(fake_home: Path) -> Path:
    return fake_home / ".config" / "voxa" / "config.json"


def _keyed() -> dict[str, str]:
    return {f"voxa/{name}": value for name, value in SECRETS.items()}


def test_saving_keeps_the_credentials_in_the_keyring(fake_home: Path, backend: FakeBackend) -> None:
    store = ConfigStore(secrets=SecretStore(backend))
    store.save(Settings(home_assistant_url="http://home.example:8123", **SECRETS))

    raw = _config_path(fake_home).read_text(encoding="utf-8")
    for value in SECRETS.values():
        assert value not in raw
    for field_name in SECRET_FIELDS:
        assert field_name not in raw
    assert "http://home.example:8123" in raw
    assert backend.data == _keyed()


def test_saving_writes_the_config_file_owner_only(fake_home: Path, backend: FakeBackend) -> None:
    ConfigStore(secrets=SecretStore(backend)).save(Settings())
    assert (_config_path(fake_home).stat().st_mode & 0o777) == 0o600


def test_loaded_settings_are_refilled_from_the_keyring(fake_home: Path, backend: FakeBackend) -> None:
    ConfigStore(secrets=SecretStore(backend)).save(Settings(**SECRETS))

    loaded = ConfigStore(secrets=SecretStore(backend)).load()
    for field_name, value in SECRETS.items():
        assert getattr(loaded, field_name) == value


def test_saving_without_a_keyring_writes_no_plaintext_fallback(fake_home: Path) -> None:
    ConfigStore(secrets=SecretStore(None)).save(Settings(**SECRETS))

    raw = _config_path(fake_home).read_text(encoding="utf-8")
    for value in SECRETS.values():
        assert value not in raw
    assert (_config_path(fake_home).stat().st_mode & 0o777) == 0o600


def test_old_plaintext_config_migrates_to_the_keyring_once(fake_home: Path, backend: FakeBackend) -> None:
    path = _config_path(fake_home)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ollama_model": "qwen3:8b", **SECRETS}), encoding="utf-8")

    loaded = ConfigStore(secrets=SecretStore(backend)).load()

    assert backend.data == _keyed()
    raw = path.read_text(encoding="utf-8")
    for value in SECRETS.values():
        assert value not in raw
    assert "qwen3:8b" in raw
    assert (path.stat().st_mode & 0o777) == 0o600
    for field_name, value in SECRETS.items():
        assert getattr(loaded, field_name) == value

    again = ConfigStore(secrets=SecretStore(backend)).load()
    for field_name, value in SECRETS.items():
        assert getattr(again, field_name) == value


def test_no_keyring_means_no_plaintext_copy_anywhere(fake_home: Path) -> None:
    path = _config_path(fake_home)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ollama_model": "qwen3:8b", **SECRETS}), encoding="utf-8")

    loaded = ConfigStore(secrets=SecretStore(None)).load()

    for candidate in fake_home.rglob("*"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            for value in SECRETS.values():
                assert value not in text
    for field_name in SECRET_FIELDS:
        assert getattr(loaded, field_name) == ""
    assert (path.stat().st_mode & 0o777) == 0o600


def test_restored_redaction_markers_are_not_kept_as_secrets(fake_home: Path, backend: FakeBackend) -> None:
    path = _config_path(fake_home)
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"mail_password": REDACTED_MARKER, "exchange_key": REDACTED_MARKER}),
        encoding="utf-8",
    )

    loaded = ConfigStore(secrets=SecretStore(backend)).load()

    assert backend.data == {}
    assert loaded.mail_password == ""
    assert loaded.exchange_key == ""
    assert REDACTED_MARKER not in path.read_text(encoding="utf-8")