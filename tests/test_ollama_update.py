"""Task vdict11 (#185, #188): the gate's faked tests.

The field failure was an update that installed 0.40.24 while the host's
0.24.0 kept serving, so nothing here may touch the network, a shell or GTK:
the served version comes from a probe fake, the installers and the restart
are recording callables, and the verdict is always the version the server
in use answers with — never an exit code.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from voxa import ollama_update
from voxa.config import Settings
from voxa.installer import InstallerError


def _no_sleep(_seconds: float) -> None:
    pass


def _never_install(**_kwargs) -> int:
    raise AssertionError("the private binary is there; nothing may be installed")


def test_the_field_failure_is_the_choose_state_not_a_success() -> None:
    """Gate 1: host ollama on PATH + server reporting 0.24 + private 0.40
    installed gives the "too old, choose" state — the state, never success."""
    state = ollama_update.update_state("0.24.0", host_on_path=True, pinned_binary=False)
    assert state == ollama_update.STATE_CHOOSE
    # The same facts with a new-enough server, a private pin, or no host
    # program to shadow, are the other states — never the choose state.
    assert (
        ollama_update.update_state("0.40.24", host_on_path=True, pinned_binary=False)
        == ollama_update.STATE_UP_TO_DATE
    )
    assert ollama_update.update_state("0.24.0", host_on_path=True, pinned_binary=True) == ollama_update.STATE_UPDATE_OWN
    assert ollama_update.update_state("0.24.0", host_on_path=False, pinned_binary=False) == ollama_update.STATE_UPDATE_OWN
    assert ollama_update.update_state("", host_on_path=True, pinned_binary=False) == ollama_update.STATE_NO_SERVER


def test_choice_b_moves_voxa_to_her_own_ollama_on_its_own_port(tmp_path: Path) -> None:
    """Gate 2: choice (b) gives ollama_url on the managed port with the
    server started from the private binary — the pin is written before the
    restart, so the server that comes up is the one the update installed."""
    private = tmp_path / "ollama" / "bin" / "ollama"
    private.parent.mkdir(parents=True)
    private.write_bytes(b"#!/bin/sh\n")
    settings = Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434")
    started: list[str] = []

    def restart() -> None:
        # The manager resolves the program through the pin at start time;
        # recording it here proves the switch landed before the restart.
        started.append(settings.managed_ollama_binary)

    ok, served = ollama_update.run_choice_b(
        settings=settings,
        private_binary=private,
        install_release=_never_install,
        save_settings=lambda: None,
        restart_server=restart,
        probe=lambda: "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True and served == "0.40.24"
    assert settings.ollama_url == ollama_update.MANAGED_OLLAMA_URL
    assert settings.ollama_url != "http://127.0.0.1:11434"
    assert settings.managed_ollama_binary == str(private)
    assert started == [str(private)]


def test_choice_b_installs_the_private_copy_only_when_it_is_missing(tmp_path: Path) -> None:
    """Never silently install a copy that will not be used — and never
    reinstall one that is already there."""
    private = tmp_path / "ollama" / "bin" / "ollama"  # deliberately not created
    installs: list[str] = []

    def fake_release(*, on_output: object, cancel_event: object, **_kwargs) -> int:
        installs.append("release")
        private.parent.mkdir(parents=True, exist_ok=True)
        private.write_bytes(b"#!/bin/sh\n")
        return 0

    settings = Settings(ai_backend="ollama")
    ok, _served = ollama_update.run_choice_b(
        settings=settings,
        private_binary=private,
        install_release=fake_release,
        save_settings=lambda: None,
        restart_server=lambda: None,
        probe=lambda: "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True
    assert installs == ["release"]
    assert settings.managed_ollama_binary == str(private)


def test_choice_a_runs_the_privileged_path_then_still_must_verify() -> None:
    """Gates 3 and 4: choice (a) runs the privileged path, then a version
    re-check is required before success — and success is never reported
    while /api/version is still the old version."""
    ran: list[str] = []

    def fake_privileged(*, on_output: object, cancel_event: object, **_kwargs) -> int:
        ran.append("privileged")
        return 0

    # The service never came back new: the old version is still serving, so
    # the run is not a success no matter what the installer's exit code was.
    ok, served = ollama_update.run_choice_a(
        install_privileged=fake_privileged,
        probe=lambda: "0.24.0",
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ran == ["privileged"]
    assert ok is False and served == "0.24.0"

    # The same path, once the server in use answers with the new version,
    # is a success — and the served version is what gets reported.
    versions = iter(["0.24.0", "0.24.0", "0.40.24"])
    ok, served = ollama_update.run_choice_a(
        install_privileged=lambda **_kwargs: 0,
        probe=lambda: next(versions),
        cancel_event=threading.Event(),
        on_output=lambda _line: None,
        wait_seconds=5.0,
        sleep=_no_sleep,
    )
    assert ok is True and served == "0.40.24"


def test_a_cancelled_update_never_reports_success() -> None:
    cancel_event = threading.Event()
    cancel_event.set()
    ok, served = ollama_update.verify_update(
        lambda: "0.40.24",  # even a new server does not make a cancelled run a success
        cancel_event=cancel_event,
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is False and served == ""


def test_a_failed_privileged_installer_is_an_error_not_a_silent_success() -> None:
    with pytest.raises(InstallerError):
        ollama_update.run_choice_a(
            install_privileged=lambda **_kwargs: 1,
            probe=lambda: "0.40.24",
            cancel_event=threading.Event(),
            on_output=lambda _line: None,
            wait_seconds=3.0,
            sleep=_no_sleep,
        )


def test_the_release_path_restarts_before_it_checks_and_checks_before_it_shares() -> None:
    """The install button's own path under the new contract: the restart is
    announced, then the re-check decides — an exit code alone is never it."""
    events: list[str] = []
    ok, served = ollama_update.run_release_update(
        install_release=lambda **_kwargs: (events.append("install"), 0)[1],
        restart_server=lambda: events.append("restart"),
        probe=lambda: events.append("probe") or "0.40.24",
        cancel_event=threading.Event(),
        on_output=lambda line: events.append(line),
        wait_seconds=3.0,
        sleep=_no_sleep,
    )
    assert ok is True and served == "0.40.24"
    assert events[0] == "install"
    assert "Restarting Ollama…" in events
    assert events.index("restart") < events.index("probe")