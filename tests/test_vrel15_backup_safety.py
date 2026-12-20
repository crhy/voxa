"""vrel15: issues #177 and #178 - the backup fails closed, nothing downgrades silently.

#177: an unparseable config never rides into the archive in raw bytes (create
refuses), and a realistic OpenCode auth.json - a provider's credential under
a bare "key" - leaves no canary behind in a --no-encrypt backup.
#178: a newer archive format is refused and a newer app version is flagged at
restore; unknown config keys survive a load/save round-trip, so an older
build can never silently strip a newer one's settings.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from voxa import APP_VERSION
from voxa.agent.secrets import SecretStore
from voxa.backup import (
    BACKUP_FORMAT_VERSION,
    MANIFEST_TAR_KEY,
    REDACTED_MARKER,
    BackupError,
    BackupPaths,
    _is_secret_key,
    _is_secret_value,
    _sha256_bytes,
    create_backup,
    redact_payload,
    restore_backup,
)
from voxa.config import ConfigStore


def _write_archive(path: Path, manifest: dict[str, Any], members: dict[str, bytes] | None = None) -> None:
    """A hand-built archive: the given members plus a manifest.json."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (members or {}).items():
            member = tarfile.TarInfo(name=name)
            member.size = len(data)
            tar.addfile(member, fileobj=io.BytesIO(data))
        blob = (json.dumps(manifest) + "\n").encode("utf-8")
        member = tarfile.TarInfo(name=MANIFEST_TAR_KEY)
        member.size = len(blob)
        tar.addfile(member, fileobj=io.BytesIO(blob))


def _read_manifest(archive: Path) -> dict[str, Any]:
    with tarfile.open(archive, "r:gz") as tar:
        return json.loads(tar.extractfile(MANIFEST_TAR_KEY).read())


def _minimal_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / ".config" / "voxa").mkdir(parents=True)
    (home / ".config" / "opencode").mkdir(parents=True)
    return home


# --- issue #177: the redaction patterns ------------------------------------


def test_bare_key_is_a_secret_key_but_only_as_an_exact_match() -> None:
    assert _is_secret_key("key")
    assert _is_secret_key("Key")
    assert _is_secret_key("api_key")  # the base match still works
    assert not _is_secret_key("monkey")
    assert not _is_secret_key("keyboard_layout")
    assert not _is_secret_key("hockey")


def test_anthropic_key_prefix_is_redacted() -> None:
    assert _is_secret_value("sk-ant-api03-not-a-real-key-000000")
    redacted, paths = redact_payload({"anthropic": {"key": "sk-ant-api03-not-a-real-key-000000"}})
    assert redacted["anthropic"]["key"] == REDACTED_MARKER
    assert paths == ["anthropic.key"]


def test_realistic_opencode_auth_json_leaves_no_canary_in_an_unencrypted_backup(tmp_path: Path) -> None:
    """A realistic OpenCode auth.json: each provider holds its credential
    under a bare "key" (issue #177's fixture). After create --no-encrypt and
    a restore, not one canary survives anywhere in the archive."""
    home = _minimal_home(tmp_path)
    (home / ".config" / "voxa" / "config.json").write_text(json.dumps({"ollama_model": "qwen2.5:0.5b"}))
    anthropic_key = "sk-ant-api03-CANARYanthropic-0000000000000000"
    openrouter_key = "sk-or-v1-CANARYopenrouter-0000000000000000"
    (home / ".config" / "opencode" / "auth.json").write_text(
        json.dumps(
            {
                "anthropic": {"type": "api", "key": anthropic_key},
                "openrouter": {"type": "api", "key": openrouter_key},
            }
        )
    )

    out = tmp_path / "archive.tar.gz"
    create_backup(out, no_encrypt=True, paths=BackupPaths(home=home))

    with tarfile.open(out, "r:gz") as tar:
        for name in tar.getnames():
            blob = tar.extractfile(name).read()
            assert anthropic_key.encode() not in blob, f"canary survived in {name}"
            assert openrouter_key.encode() not in blob, f"canary survived in {name}"

    manifest = _read_manifest(out)
    auth_entry = next(item for item in manifest["items"] if item["name"] == "config:opencode:auth.json")
    assert sorted(auth_entry["redacted_keys"]) == ["anthropic.key", "openrouter.key"]

    root = tmp_path / "restore"
    restore_backup(out, destination_root=root)
    restored = json.loads((root / ".config" / "opencode" / "auth.json").read_text())
    assert restored["anthropic"]["key"] == REDACTED_MARKER
    assert restored["openrouter"]["key"] == REDACTED_MARKER
    assert restored["anthropic"]["type"] == "api"  # the non-secret shape is kept


def test_unparseable_config_aborts_the_backup_and_writes_nothing(tmp_path: Path) -> None:
    """Fail closed (#177): a config that will not parse may carry secrets
    redaction never sees, so create refuses it - no raw bytes, no archive,
    no staged leftover."""
    home = _minimal_home(tmp_path)
    (home / ".config" / "voxa" / "config.json").write_text("{}")
    canary = "sk-ant-api03-CANARYcorruptfile-0000000000"
    # Hand-edited and broken: a trailing comma makes it invalid JSON.
    (home / ".config" / "opencode" / "auth.json").write_text(
        '{"openrouter": {"type": "api", "key": "' + canary + '",}}'
    )

    out = tmp_path / "archive.tar.gz"
    with pytest.raises(BackupError, match="not valid JSON"):
        create_backup(out, no_encrypt=True, paths=BackupPaths(home=home))

    assert not out.exists()
    assert not list(tmp_path.glob("voxa-backup-*"))  # the staged archive was cleaned up


# --- issue #178: no silent downgrade ----------------------------------------


def test_restore_refuses_an_archive_from_a_newer_format(tmp_path: Path) -> None:
    archive = tmp_path / "newer-format.tar.gz"
    _write_archive(
        archive,
        {"format": BACKUP_FORMAT_VERSION + 1, "created": "2026-12-20T00:00:00Z", "app_version": APP_VERSION, "items": []},
    )
    root = tmp_path / "root"
    with pytest.raises(BackupError, match="newer"):
        restore_backup(archive, destination_root=root)
    assert not root.exists()  # nothing was written before the refusal


def test_restore_warns_on_a_newer_app_version_but_still_restores(tmp_path: Path) -> None:
    data = json.dumps({"ollama_model": "qwen3:8b"}).encode("utf-8")
    members = {"items/.config/voxa/config.json": data}

    def _manifest(app_version: str) -> dict[str, Any]:
        return {
            "format": BACKUP_FORMAT_VERSION,
            "created": "2026-12-20T00:00:00Z",
            "app_version": app_version,
            "items": [
                {
                    "key": "items/.config/voxa/config.json",
                    "kind": "config",
                    "name": "config:voxa",
                    "path": "/somewhere/config.json",
                    "sha256": _sha256_bytes(data),
                    "size": len(data),
                    "mtime": 0.0,
                }
            ],
        }

    newer = tmp_path / "newer-app.tar.gz"
    _write_archive(newer, _manifest("99.0.1"), members)
    notices: list[str] = []
    report = restore_backup(newer, destination_root=tmp_path / "root", warn=notices.append)
    assert report["restored"] == 1
    assert report["verify_failed"] == []
    assert any("99.0.1" in notice and "newer" in notice for notice in notices)
    assert (tmp_path / "root" / ".config" / "voxa" / "config.json").read_bytes() == data

    same = tmp_path / "same-app.tar.gz"
    _write_archive(same, _manifest(APP_VERSION), members)
    own_notices: list[str] = []
    report2 = restore_backup(same, destination_root=tmp_path / "root2", warn=own_notices.append)
    assert report2["restored"] == 1
    assert own_notices == []  # this build's own version never warns


def test_unknown_config_keys_survive_a_load_save_round_trip(tmp_path: Path) -> None:
    """A config from a newer build carries settings this one has no field
    for; saving must write them back unchanged (#178). The save happens on a
    fresh store instance - the pattern voxa/agent/tools/local.py uses - so
    the preservation reads the file, not instance state."""
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "ollama_model": "qwen3:8b",
                "some_future_setting": {"nested": [1, 2, 3]},
                "future_flag": True,
            }
        ),
        encoding="utf-8",
    )

    loaded = ConfigStore(path, secrets=SecretStore(None)).load()
    assert loaded.ollama_model == "qwen3:8b"
    assert not hasattr(loaded, "some_future_setting")

    ConfigStore(path, secrets=SecretStore(None)).save(loaded)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["ollama_model"] == "qwen3:8b"
    assert saved["some_future_setting"] == {"nested": [1, 2, 3]}
    assert saved["future_flag"] is True