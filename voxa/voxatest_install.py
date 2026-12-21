"""Install and launch VoxaTest from the signed spaced-github remote (vrep0r).

VoxaTest (``io.github.crhy.voxatest``) is released as a Flatpak bundle next to
Voxa's own; the Spaced Bazaar publishes it through the signed ``spaced-github``
remote. This module keeps every piece of that flow a pure, testable function:
the argv is built here, the checks take an injectable ``runner``/``popen``, and
only :func:`install_voxatest` and :func:`launch_voxatest` touch the real host.

The remote is added from the ``.flatpakrepo`` descriptor only (``--from``), so
Flatpak imports the descriptor's GPG key and verifies every commit; ``--no-gpg-verify``
is never passed and an unsigned remote is never created.
"""

from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable

from .agent import host
from .installer import InstallerError, is_flatpak

VOXATEST_APP_ID = "io.github.crhy.voxatest"
VOXATEST_RELEASE_URL = "https://github.com/crhy/voxa/releases/tag/voxatest-0.1.13-rc1"
SPACED_GITHUB_REMOTE = "spaced-github"
SPACED_GITHUB_FLATPAKREPO_URL = "https://crhy.github.io/spacedbazaar/spaced-github.flatpakrepo"


def host_flatpak(args: list[str], *, in_flatpak: bool | None = None) -> list[str]:
    """The flatpak argv for the host: inside the Flatpak it runs through
    ``flatpak-spawn --host --directory=/`` (needs ``--talk-name=org.freedesktop.Flatpak``;
    the ``--directory=/`` pin is the repo-wide invariant every host call carries,
    tests/test_host_directory.py — it only fixes the cwd, flatpak ignores it),
    outside it runs directly."""
    if in_flatpak is None:
        in_flatpak = is_flatpak()
    if in_flatpak:
        return ["flatpak-spawn", "--host", "--directory=/", "flatpak", *args]
    return ["flatpak", *args]


def button_label(installed: bool) -> str:
    """What the VoxaTest button reads: launch the installed app, or install it."""
    return "Open VoxaTest" if installed else "Install VoxaTest…"


def voxatest_installed(*, runner: Callable = subprocess.run, in_flatpak: bool | None = None) -> bool:
    """True when the VoxaTest Flatpak is installed on the host. ``flatpak info``
    exits 0 only for an installed app, so this never mistakes a remote match."""
    try:
        result = runner(
            host_flatpak(["info", VOXATEST_APP_ID], in_flatpak=in_flatpak),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return False
    return result.returncode == 0


def remote_present(*, runner: Callable = subprocess.run, in_flatpak: bool | None = None) -> bool:
    """True when the signed spaced-github remote is already configured for Flatpak."""
    try:
        result = runner(
            host_flatpak(["remotes", "--columns=name"], in_flatpak=in_flatpak),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return False
    if result.returncode != 0:
        return False
    return any(line.strip() == SPACED_GITHUB_REMOTE for line in result.stdout.splitlines())


def remote_add_command(*, in_flatpak: bool | None = None) -> list[str]:
    """Add the remote from its signed descriptor. ``--from`` makes the location a
    ``.flatpakrepo`` file, whose GPG key Flatpak imports and verifies with; GPG
    verification stays on because ``--no-gpg-verify`` is never passed."""
    return host_flatpak(
        ["remote-add", "--user", "--if-not-exists", "--from", SPACED_GITHUB_REMOTE, SPACED_GITHUB_FLATPAKREPO_URL],
        in_flatpak=in_flatpak,
    )


def install_command(*, in_flatpak: bool | None = None) -> list[str]:
    """The install argv the Help button runs (vrep0r): the task pins
    ``flatpak-spawn --host flatpak install --user -y spaced-github io.github.crhy.voxatest``;
    the repo-wide host-call invariant adds the harmless ``--directory=/`` pin."""
    return host_flatpak(["install", "--user", "-y", SPACED_GITHUB_REMOTE, VOXATEST_APP_ID], in_flatpak=in_flatpak)


def launch_command() -> list[str]:
    """Start the installed VoxaTest Flatpak."""
    return ["flatpak", "run", VOXATEST_APP_ID]


def plain_error(output: str) -> str:
    """One honest sentence for a failed flatpak run: the two failures the task
    names, else flatpak's own words (they are already plain)."""
    lowered = output.lower()
    if VOXATEST_APP_ID in lowered and any(
        marker in lowered for marker in ("nothing matches", "can't find ref", "no remote refs found")
    ):
        return "VoxaTest is missing from the catalog. Use the GitHub download in Preferences → Help."
    if "not enough disk space" in lowered:
        return "Not enough disk space."
    if (
        "could not resolve hostname" in lowered
        or "name resolution" in lowered
        or "network is unreachable" in lowered
    ):
        return "No internet connection."
    return output.strip() or "VoxaTest installation failed."


def _stream(
    command: list[str],
    on_output: Callable[[str], None],
    cancel_event: threading.Event,
    *,
    popen: Callable = subprocess.Popen,
) -> tuple[int, str]:
    """Run ``command`` on the host, forwarding its live output and returning its
    exit status and everything it said."""
    try:
        process = popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise InstallerError("Flatpak was not found on this computer, so VoxaTest could not be installed.") from exc
    assert process.stdout is not None
    lines: list[str] = []
    for line in process.stdout:
        if cancel_event.is_set():
            process.terminate()
            break
        stripped = line.rstrip("\n")
        if stripped:
            lines.append(stripped)
            on_output(stripped)
    return process.wait(), "\n".join(lines)


def install_voxatest(
    *,
    on_output: Callable[[str], None],
    cancel_event: threading.Event,
    runner: Callable = subprocess.run,
    popen: Callable = subprocess.Popen,
    in_flatpak: bool | None = None,
) -> int:
    """Install VoxaTest from the signed spaced-github remote, live.

    Adds the remote first from its ``.flatpakrepo`` descriptor when it is
    missing, then runs the pinned install argv. Every line flatpak prints goes
    to ``on_output``; ``cancel_event`` stops the host process. Raises
    :class:`~voxa.installer.InstallerError` with a plain message on failure.
    """
    if cancel_event.is_set():
        raise InstallerError("Installation cancelled.")
    if not remote_present(runner=runner, in_flatpak=in_flatpak):
        on_output(f"Adding the signed {SPACED_GITHUB_REMOTE} remote…")
        code, output = _stream(remote_add_command(in_flatpak=in_flatpak), on_output, cancel_event, popen=popen)
        if cancel_event.is_set():
            raise InstallerError("Installation cancelled.")
        if code != 0:
            raise InstallerError(plain_error(output))
    on_output("Installing VoxaTest…")
    code, output = _stream(install_command(in_flatpak=in_flatpak), on_output, cancel_event, popen=popen)
    if cancel_event.is_set():
        raise InstallerError("Installation cancelled.")
    if code != 0:
        raise InstallerError(plain_error(output))
    return code


def launch_voxatest() -> bool:
    """Start the installed VoxaTest; False when the host refused it at once."""
    return host.spawn(launch_command())