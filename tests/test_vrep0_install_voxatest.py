"""vrep0r: the Help button's VoxaTest flow is pure argv + fake host, end to end.

No real flatpak ever runs: the installed check and the remote check take a fake
``runner``, the install streams through a fake ``popen`` that records the exact
argv and replays canned flatpak output. The release side is checked through
tools/release_check.py, which now names both bundles.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import release_check
from voxa import voxatest_install
from voxa.installer import InstallerError

VOXATEST = "io.github.crhy.voxatest"
REMOTE = "spaced-github"
DESCRIPTOR_URL = "https://crhy.github.io/spacedbazaar/spaced-github.flatpakrepo"
INSTALL_ARGV = [
    "flatpak-spawn",
    "--host",
    "--directory=/",
    "flatpak",
    "install",
    "--user",
    "-y",
    REMOTE,
    VOXATEST,
]


def _fake_runner(*, returncode: int = 0, stdout: str = ""):
    """A fake host runner that records every command it was asked to run."""
    recorded: list[list[str]] = []

    def runner(command, **_kwargs):
        recorded.append(list(command))
        return SimpleNamespace(returncode=returncode, stdout=stdout)

    return runner, recorded


def _fake_popen(*, lines: list[str], returncode: int = 0):
    """A fake subprocess.Popen: records the argv, replays ``lines`` on stdout."""
    recorded: list[list[str]] = []

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            recorded.append(list(command))
            self.stdout = iter(line + "\n" for line in lines)
            self._returncode = returncode

        def wait(self) -> int:
            return self._returncode

        def terminate(self) -> None:
            self._returncode = 143

    return recorded, FakeProcess


def test_button_reads_open_when_installed_and_install_when_missing() -> None:
    assert voxatest_install.button_label(True) == "Open VoxaTest"
    assert voxatest_install.button_label(False) == "Install VoxaTest…"


def test_installed_check_is_flatpak_info_on_the_host() -> None:
    runner, recorded = _fake_runner(returncode=0)
    assert voxatest_install.voxatest_installed(runner=runner, in_flatpak=True) is True
    assert recorded == [["flatpak-spawn", "--host", "--directory=/", "flatpak", "info", VOXATEST]]

    runner, recorded = _fake_runner(returncode=1)
    assert voxatest_install.voxatest_installed(runner=runner, in_flatpak=True) is False


def test_missing_flatpak_reads_as_not_installed() -> None:
    def runner(command, **_kwargs):
        raise FileNotFoundError(command[0])

    assert voxatest_install.voxatest_installed(runner=runner, in_flatpak=False) is False


def test_install_command_is_the_pinned_argv() -> None:
    assert voxatest_install.install_command(in_flatpak=True) == INSTALL_ARGV
    assert voxatest_install.install_command(in_flatpak=False) == [
        "flatpak",
        "install",
        "--user",
        "-y",
        REMOTE,
        VOXATEST,
    ]


def test_remote_add_is_signed_and_never_disables_gpg_verify() -> None:
    command = voxatest_install.remote_add_command(in_flatpak=True)
    assert command[:4] == ["flatpak-spawn", "--host", "--directory=/", "flatpak"]
    assert DESCRIPTOR_URL in command
    assert "--from" in command
    # The descriptor carries the GPG key; verification stays on because the
    # one flag that turns it off is never passed (task vrep0r step 3).
    assert "--no-gpg-verify" not in command


def test_missing_remote_is_added_from_the_descriptor_before_installing() -> None:
    runner, recorded = _fake_runner(returncode=0, stdout="flathub\nbzlocal\n")
    popen_recorded, FakeProcess = _fake_popen(lines=["Installing…"])
    lines: list[str] = []
    exit_code = voxatest_install.install_voxatest(
        on_output=lines.append,
        cancel_event=threading.Event(),
        runner=runner,
        popen=FakeProcess,
        in_flatpak=True,
    )
    assert exit_code == 0
    # The remote check ran first, then remote-add from the descriptor, then the
    # exact install argv — in that order, nothing else.
    assert recorded == [["flatpak-spawn", "--host", "--directory=/", "flatpak", "remotes", "--columns=name"]]
    assert popen_recorded == [
        voxatest_install.remote_add_command(in_flatpak=True),
        INSTALL_ARGV,
    ]
    assert any("signed" in line for line in lines)


def test_existing_remote_skips_the_remote_add() -> None:
    runner, _recorded = _fake_runner(returncode=0, stdout=f"flathub\n{REMOTE}\n")
    popen_recorded, FakeProcess = _fake_popen(lines=["done"])
    exit_code = voxatest_install.install_voxatest(
        on_output=lambda _line: None,
        cancel_event=threading.Event(),
        runner=runner,
        popen=FakeProcess,
        in_flatpak=True,
    )
    assert exit_code == 0
    assert popen_recorded == [INSTALL_ARGV]


def test_install_failure_reports_a_plain_message() -> None:
    runner, _recorded = _fake_runner(returncode=0, stdout=f"{REMOTE}\n")
    _recorded_popen, FakeProcess = _fake_popen(
        lines=["error: Not enough disk space to complete this operation"], returncode=1
    )
    with pytest.raises(InstallerError) as excinfo:
        voxatest_install.install_voxatest(
            on_output=lambda _line: None,
            cancel_event=threading.Event(),
            runner=runner,
            popen=FakeProcess,
            in_flatpak=True,
        )
    assert str(excinfo.value) == "Not enough disk space."


def test_offline_install_reports_no_internet_connection() -> None:
    runner, _recorded = _fake_runner(returncode=0, stdout=f"{REMOTE}\n")
    _recorded_popen, FakeProcess = _fake_popen(
        lines=["error: Can't load uri https://example.invalid: [6] Could not resolve hostname"],
        returncode=1,
    )
    with pytest.raises(InstallerError) as excinfo:
        voxatest_install.install_voxatest(
            on_output=lambda _line: None,
            cancel_event=threading.Event(),
            runner=runner,
            popen=FakeProcess,
            in_flatpak=True,
        )
    assert str(excinfo.value) == "No internet connection."


def test_release_check_knows_both_bundles() -> None:
    assert release_check.artifact_name("0.1.13") == "Voxa-0.1.13-x86_64.flatpak"
    assert release_check.voxatest_artifact_name("0.1.13") == "VoxaTest-0.1.13-x86_64.flatpak"
    assert release_check.voxatest_artifact_name("1.2.3", "aarch64") == "VoxaTest-1.2.3-aarch64.flatpak"
    # The real repository carries both build inputs, so the checker stays green.
    assert release_check.check() == []


@pytest.mark.parametrize("error", [
    f"Nothing matches {VOXATEST} in remote {REMOTE}",
    f"Can't find ref {VOXATEST}",
    f"No remote refs found for {VOXATEST}",
])
def test_missing_catalog_package_points_to_manual_download(error: str) -> None:
    assert "GitHub" in voxatest_install.plain_error(error)
    assert voxatest_install.VOXATEST_RELEASE_URL in (
        Path(__file__).resolve().parents[1] / "README.md"
    ).read_text(encoding="utf-8")


def test_missing_runtime_preserves_diagnostic() -> None:
    message = "Nothing matches org.gnome.Platform in remote flathub"
    assert voxatest_install.plain_error(message) == message
