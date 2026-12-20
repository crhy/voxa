"""vx23b (crhy/voxa#132): which program the server runs as ``ollama serve``.

The Flatpak install lands in the app's own data dir, visible to the host at the
same absolute path. Resolution (voxa/installer.py::ollama_program) tries the
host's ``ollama`` on PATH first - through the existing host-spawn channel - and
falls back to the installed binary by ABSOLUTE path. No real installs, no
network, no privileged process: the runner that answers ``command -v`` is a fake.

Task vdict11 (#185) adds the pin on top: when the update flow's choice (b)
moves the user onto Voxa's own Ollama, ``ollama_program_for`` runs the pinned
binary and never the host's PATH program.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from voxa import installer
from voxa.config import Settings
from voxa.server import AiServerManager


def _not_on_host(*_args, **_kwargs) -> SimpleNamespace:
    return SimpleNamespace(returncode=1)


def _on_host(*_args, **_kwargs) -> SimpleNamespace:
    return SimpleNamespace(returncode=0)


def _fake_flatpak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(installer, "is_flatpak", lambda: True)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    return tmp_path / "ollama" / "current" / "bin" / "ollama"


def test_the_host_binary_on_path_outranks_the_installed_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = _fake_flatpak(tmp_path, monkeypatch)
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"installed\n")
    assert installer.ollama_program(_on_host) == "ollama"
    assert installer.ollama_installed(_on_host)


def test_the_installed_binary_is_resolved_by_absolute_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = _fake_flatpak(tmp_path, monkeypatch)
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"installed\n")
    assert installer.ollama_program(_not_on_host) == str(installed)
    # The status check after an install finds the new binary without restarting Voxa.
    assert installer.ollama_installed(_not_on_host)


def test_no_binary_anywhere_keeps_the_bare_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_flatpak(tmp_path, monkeypatch)
    assert installer.ollama_program(_not_on_host) == "ollama"
    assert not installer.ollama_installed(_not_on_host)


def test_ollama_installed_answers_for_a_broken_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_flatpak(tmp_path, monkeypatch)

    def boom(*_args, **_kwargs):
        raise OSError("no subprocess")

    assert not installer.ollama_installed(boom)


class FakePopen:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __call__(self, command, *, env=None, stdout=None, stderr=None):
        self.calls.append((command, env))
        return SimpleNamespace(poll=lambda: None, stdout=None)


def _manager(fake: FakePopen, *, flatpak: bool, lookup) -> AiServerManager:
    return AiServerManager(
        Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434"),
        popen=fake,
        is_reachable=lambda _url: False,
        flatpak=lambda: flatpak,
        ollama_lookup=lookup,
    )


def test_flatpak_spawn_carries_the_installed_absolute_path(tmp_path: Path) -> None:
    binary = tmp_path / "ollama" / "current" / "bin" / "ollama"
    fake = FakePopen()
    with patch("voxa.hardware.detect_gpu_devices", lambda *args, **kwargs: []):
        manager = _manager(fake, flatpak=True, lookup=lambda: str(binary))
        assert manager.start() is True

    command, _env = fake.calls[0]
    assert command == [
        "flatpak-spawn",
        "--host",
        "--directory=/",
        "--watch-bus",
        "env",
        "OLLAMA_HOST=127.0.0.1:11434",
        str(binary),
        "serve",
    ]


def test_flatpak_spawn_still_prefers_the_host_program() -> None:
    fake = FakePopen()
    with patch("voxa.hardware.detect_gpu_devices", lambda *args, **kwargs: []):
        manager = _manager(fake, flatpak=True, lookup=lambda: "ollama")
        assert manager.start() is True

    command, _env = fake.calls[0]
    assert command[-2:] == ["ollama", "serve"]


def test_outside_the_flatpak_the_resolved_program_runs_directly(tmp_path: Path) -> None:
    binary = tmp_path / ".local" / "bin" / "ollama"
    fake = FakePopen()
    with patch("voxa.hardware.detect_gpu_devices", lambda *args, **kwargs: []):
        manager = _manager(fake, flatpak=False, lookup=lambda: str(binary))
        assert manager.start() is True

    command, _env = fake.calls[0]
    assert command == [str(binary), "serve"]


def test_the_pinned_binary_outranks_the_host_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task vdict11 (#185): choice (b) pins Voxa's own binary, and the host's
    ``ollama`` on PATH must never shadow it — the field failure was an update
    that installed 0.40.24 while the host's 0.24.0 kept serving."""
    _fake_flatpak(tmp_path, monkeypatch)
    pinned = tmp_path / "pinned" / "ollama"
    pinned.parent.mkdir(parents=True)
    pinned.write_bytes(b"pinned\n")
    settings = Settings(ai_backend="ollama", managed_ollama_binary=str(pinned))
    assert installer.ollama_program_for(settings, _on_host) == str(pinned)


def test_no_pin_falls_back_to_the_host_program_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_flatpak(tmp_path, monkeypatch)
    installed = tmp_path / "ollama" / "current" / "bin" / "ollama"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"installed\n")
    settings = Settings(ai_backend="ollama")
    assert installer.ollama_program_for(settings, _on_host) == "ollama"
    assert installer.ollama_program_for(settings, _not_on_host) == str(installed)


def test_a_pin_whose_file_is_gone_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_flatpak(tmp_path, monkeypatch)
    settings = Settings(ai_backend="ollama", managed_ollama_binary=str(tmp_path / "gone" / "ollama"))
    assert installer.ollama_program_for(settings, _not_on_host) == "ollama"


def test_the_manager_starts_the_pinned_binary(tmp_path: Path) -> None:
    """Task vdict11 (#185), gate: after choice (b) the managed server runs the
    private binary the update installed, on the managed port, with the host's
    ``ollama`` on PATH."""
    binary = tmp_path / "voxa-ollama" / "bin" / "ollama"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"#!/bin/sh\n")
    fake = FakePopen()
    with patch("voxa.hardware.detect_gpu_devices", lambda *args, **kwargs: []):
        manager = AiServerManager(
            Settings(
                ai_backend="ollama",
                ollama_url="http://127.0.0.1:11435",
                managed_ollama_binary=str(binary),
            ),
            popen=fake,
            is_reachable=lambda _url: False,
            flatpak=lambda: False,
        )
        assert manager.start() is True

    command, env = fake.calls[0]
    assert command == [str(binary), "serve"]
    assert env is not None and env["OLLAMA_HOST"] == "127.0.0.1:11435"


def test_under_flatpak_the_manager_starts_the_pinned_binary_on_the_host(tmp_path: Path) -> None:
    binary = tmp_path / "data" / "ollama" / "current" / "bin" / "ollama"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"#!/bin/sh\n")
    fake = FakePopen()
    with patch("voxa.hardware.detect_gpu_devices", lambda *args, **kwargs: []):
        manager = AiServerManager(
            Settings(
                ai_backend="ollama",
                ollama_url="http://127.0.0.1:11435",
                managed_ollama_binary=str(binary),
            ),
            popen=fake,
            is_reachable=lambda _url: False,
            flatpak=lambda: True,
        )
        assert manager.start() is True

    command, _env = fake.calls[0]
    assert command[:3] == ["flatpak-spawn", "--host", "--directory=/"]
    assert command[-2:] == [str(binary), "serve"]
