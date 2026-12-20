"""Task vrel29 (#197 finding 4): cancelling an Ollama install or upgrade must
never switch or break the working server.

Astra's rc1 review reproduced the defect in run_choice_b: with an existing
private binary and a pre-set cancellation event the flow still saved the
managed URL and binary and called restart, because the verification happens
after the persistence. These tests fake the whole world the way
test_ollama_update.py does — nothing touches the network, a shell or GTK —
and hold the flow to one contract: it either completes (the new server is
serving and the brain is re-created) or leaves the machine exactly as it was
found — the previous configuration intact and the previous server serving
again. The model re-creation is part of the upgrade, so it is reversible too.
"""

from __future__ import annotations

import threading
from pathlib import Path

from voxa import ollama_update
from voxa.config import Settings
from voxa.ollama import OllamaError
from voxa.ollama_update import MANAGED_OLLAMA_URL

OLD_URL = "http://127.0.0.1:11434"
OLD_VERSION = "0.24.0"
NEW_VERSION = "0.40.24"


def _no_sleep(_seconds: float) -> None:
    pass


def _never_install(**_kwargs) -> int:
    raise AssertionError("nothing may be installed in this test")


class FakeWorld:
    """The mocked world: one Ollama Voxa can point at, a settings store that
    records every save, and a restart that brings up whatever server the
    settings now name. ``probe`` answers with the version of the server the
    current settings point at, so a flow that restored the previous
    configuration really does end with the previous server serving again."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.saves: list[tuple[str, str]] = []
        self.restarts = 0
        self.probed_urls: list[str] = []
        self.fail_restarts = 0
        self.new_server_healthy = True

    def save_settings(self) -> None:
        self.saves.append((self.settings.ollama_url, self.settings.managed_ollama_binary))

    def restart_server(self) -> None:
        self.restarts += 1
        if self.fail_restarts:
            self.fail_restarts -= 1
            raise RuntimeError("the Ollama restart failed")

    def probe(self) -> str:
        url = self.settings.ollama_url
        self.probed_urls.append(url)
        if url == MANAGED_OLLAMA_URL:
            return NEW_VERSION if self.new_server_healthy else ""
        return OLD_VERSION

    @property
    def last_saved(self) -> tuple[str, str] | None:
        return self.saves[-1] if self.saves else None


def _private_binary(tmp_path: Path) -> Path:
    private = tmp_path / "ollama" / "bin" / "ollama"
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_bytes(b"#!/bin/sh\n")
    return private


def _settings() -> Settings:
    """The configuration before choice (b): the host's Ollama on 11434 and no
    private pin — the exact shape the field failure started from."""
    return Settings(ai_backend="ollama", ollama_url=OLD_URL, managed_ollama_binary="")


def _run_choice_b(settings: Settings, world: FakeWorld, private: Path, cancel: threading.Event, *, install=_never_install, pull=None, wait_seconds: float = 3.0):
    return ollama_update.run_choice_b(
        settings=settings,
        private_binary=private,
        install_release=install,
        save_settings=world.save_settings,
        restart_server=world.restart_server,
        probe=world.probe,
        cancel_event=cancel,
        on_output=lambda _line: None,
        pull_default_brain=pull,
        wait_seconds=wait_seconds,
        sleep=_no_sleep,
    )


def test_pre_cancelled_choice_b_touches_nothing(tmp_path: Path) -> None:
    """Astra's reproduction: existing private binary placeholder + pre-set
    cancellation. The flow returns failure having changed nothing — no
    switch, no save, no restart — so the working server is still the one
    serving."""
    settings = _settings()
    world = FakeWorld(settings)
    cancel = threading.Event()
    cancel.set()
    ok, served = _run_choice_b(settings, world, _private_binary(tmp_path), cancel)
    assert ok is False and served == ""
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.saves == []
    assert world.restarts == 0
    assert world.probed_urls == []


def test_pre_cancelled_choice_b_never_installs_either(tmp_path: Path) -> None:
    """A cancellation set before the flow starts is honoured before the
    installer runs, private binary or not."""
    settings = _settings()
    world = FakeWorld(settings)
    missing = tmp_path / "ollama" / "bin" / "ollama"  # deliberately not created
    cancel = threading.Event()
    cancel.set()
    ok, _served = _run_choice_b(settings, world, missing, cancel)
    assert ok is False
    assert world.saves == [] and world.restarts == 0


def test_cancel_during_install_never_switches(tmp_path: Path) -> None:
    """The user cancels while the private copy is installing: the install
    happened, but the switch never does — the settings and the server Voxa
    talks to are untouched."""
    settings = _settings()
    world = FakeWorld(settings)
    private = tmp_path / "ollama" / "bin" / "ollama"  # deliberately not created
    installs: list[str] = []

    def fake_release(*, on_output: object, cancel_event: threading.Event, **_kwargs) -> int:
        installs.append("release")
        cancel_event.set()
        private.parent.mkdir(parents=True, exist_ok=True)
        private.write_bytes(b"#!/bin/sh\n")
        return 0

    cancel = threading.Event()
    ok, served = _run_choice_b(settings, world, private, cancel, install=fake_release)
    assert installs == ["release"]
    assert ok is False and served == ""
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.saves == []
    assert world.restarts == 0


def test_failed_restart_restores_the_previous_configuration_and_server(tmp_path: Path) -> None:
    """The restart after the switch fails: the flow rolls the settings back to
    the previous configuration, saves the rollback, brings the previous server
    back up and reports failure — never a half-switched machine."""
    settings = _settings()
    world = FakeWorld(settings)
    world.fail_restarts = 1  # the switch's restart fails; the restore's succeeds
    cancel = threading.Event()
    ok, served = _run_choice_b(settings, world, _private_binary(tmp_path), cancel)
    assert ok is False and served == OLD_VERSION
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.last_saved == (OLD_URL, "")
    assert world.restarts == 2  # the failed switch, then the restored server
    assert world.probed_urls[-1] == OLD_URL  # the previous server is answering again


def test_verification_timeout_restores_the_previous_configuration_and_server(tmp_path: Path) -> None:
    """The new server never comes up new enough: verification fails and the
    flow restores the previous configuration and the previous server — the
    update is reported as not having taken effect."""
    settings = _settings()
    world = FakeWorld(settings)
    world.new_server_healthy = False  # the managed copy does not serve
    cancel = threading.Event()
    ok, served = _run_choice_b(settings, world, _private_binary(tmp_path), cancel, wait_seconds=2.0)
    assert ok is False and served == OLD_VERSION
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.last_saved == (OLD_URL, "")
    assert world.probed_urls[0] == MANAGED_OLLAMA_URL  # verification really happened
    assert world.restarts == 2
    assert world.probed_urls[-1] == OLD_URL


def test_cancel_during_verification_restores_the_previous_configuration(tmp_path: Path) -> None:
    """Cancelling while the re-check runs is a cancellation of the whole
    upgrade: the switch that already happened is rolled back, so the machine
    is left exactly as the cancel found it."""
    settings = _settings()
    world = FakeWorld(settings)
    cancel = threading.Event()
    probes = {"n": 0}

    def probe() -> str:
        probes["n"] += 1
        world.probed_urls.append(settings.ollama_url)
        return OLD_VERSION  # never new enough: the re-check is still running

    def sleep_then_cancel(_seconds: float) -> None:
        if probes["n"] >= 1:
            cancel.set()

    ok, served = ollama_update.run_choice_b(
        settings=settings,
        private_binary=_private_binary(tmp_path),
        install_release=_never_install,
        save_settings=world.save_settings,
        restart_server=world.restart_server,
        probe=probe,
        cancel_event=cancel,
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=sleep_then_cancel,
    )
    assert ok is False and served == OLD_VERSION
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.last_saved == (OLD_URL, "")
    assert world.restarts == 2


def test_failed_brain_pull_is_reversible(tmp_path: Path) -> None:
    """The model re-creation is part of the upgrade, so a pull that fails is
    reversible: the verified switch is rolled back and the previous
    configuration and server are restored."""
    settings = _settings()
    world = FakeWorld(settings)
    cancel = threading.Event()

    def pull() -> None:
        raise OllamaError("pull failed")

    ok, served = _run_choice_b(settings, world, _private_binary(tmp_path), cancel, pull=pull)
    assert ok is False and served == OLD_VERSION
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.last_saved == (OLD_URL, "")
    assert world.probed_urls == [MANAGED_OLLAMA_URL, OLD_URL]  # verified, then restored
    assert world.restarts == 2


def test_cancelled_brain_pull_is_reversible(tmp_path: Path) -> None:
    """Cancelling while the default brain is being re-created rolls the whole
    upgrade back: the previous configuration is restored and saved, and the
    previous server is brought back up."""
    settings = _settings()
    world = FakeWorld(settings)
    cancel = threading.Event()

    def pull() -> None:
        cancel.set()  # the real pull stops quietly when the cancel event is set

    ok, served = _run_choice_b(settings, world, _private_binary(tmp_path), cancel, pull=pull)
    assert ok is False and served == OLD_VERSION
    assert settings.ollama_url == OLD_URL
    assert settings.managed_ollama_binary == ""
    assert world.last_saved == (OLD_URL, "")
    assert world.restarts == 2