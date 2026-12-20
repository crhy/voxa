"""Task vdict11 (#185, #188): "Update Ollama" must change the Ollama Voxa
actually talks to — and report success only once the server in use answers
with a new-enough version.

The field failure (IdeaPad, 2026-12-19): the update installed Ollama 0.40.24
into Voxa's own data folder, but the Ollama serving on the configured address
was the host's 0.24.0 system service — installer.ollama_program() prefers the
host's PATH program — so the update silently did nothing, and the default
brain then failed to load ("qwen3next: layer 24 missing attn_qkv/attn_gate
projections"). The decision here is therefore made from the version the
server reports for itself, never from a file on disk, and every flow helper
ends in a re-check of that served version (step 3): an installer's exit code
is never success.

Every probe, installer and restart is an injected callable, so the tests
fake the whole world: nothing here touches the network, a shell or GTK.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from .config import Settings
from .installer import InstallerError
from .ollama import OllamaClient, version_at_least

# Choice (b) (#185) moves Voxa's own Ollama to a port the system service on
# 11434 does not own, so the two never fight over it: the host's service
# keeps serving what it serves, and Voxa talks to hers.
MANAGED_OLLAMA_URL = "http://127.0.0.1:11435"

# What the update flow owes the user about the Ollama actually serving. The
# gate's own words are the names: "too old, choose" is the state the field
# run needed and never got.
STATE_UP_TO_DATE = "up-to-date"
STATE_NO_SERVER = "no-server"
STATE_CHOOSE = "too-old-choose"
STATE_UPDATE_OWN = "too-old-update-own"

# The re-check waits for the restart to land: a managed Ollama is back in a
# couple of seconds, and a service that never comes back is reported as still
# old rather than waited on forever.
VERIFY_WAIT_SECONDS = 30.0
VERIFY_INTERVAL_SECONDS = 1.0


def update_state(served_version: str, *, host_on_path: bool, pinned_binary: bool) -> str:
    """What the update flow owes the user, given what the serving Ollama
    reports for itself.

    ``served_version`` is the output of ``GET /api/version`` on the configured
    address — the server in use, never the file on disk (#185). ``host_on_path``
    says the host's own ``ollama`` program is on PATH, so an old server there
    is the host's and a private copy would only be shadowed by it.
    ``pinned_binary`` says the update flow already moved the user onto Voxa's
    own Ollama (choice (b)): then an old server is hers to update in place,
    not the host's to choose between.
    """
    if version_at_least(served_version):
        return STATE_UP_TO_DATE
    if not served_version:
        return STATE_NO_SERVER
    if pinned_binary or not host_on_path:
        return STATE_UPDATE_OWN
    # The field failure's exact shape: the host's Ollama is serving and it is
    # too old, so installing a copy Voxa would not run would do nothing.
    return STATE_CHOOSE


def served_version(url: str) -> str:
    """The version the Ollama serving ``url`` reports for itself (step 1),
    "" when nothing answers — the server's own answer, never a file's."""
    return OllamaClient(url).version()


def verify_update(
    probe: Callable[[], str],
    *,
    cancel_event: threading.Event,
    wait_seconds: float = VERIFY_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """Step 3's contract: success is what the serving server answers, not
    what an installer's exit code claims. Polls ``probe`` until the served
    version is new enough or the wait runs out, and returns (ok, served):
    ok is True only when ``served`` itself is new enough, so no caller can
    report an update the server in use still denies.
    """
    served = ""
    attempts = max(1, int(wait_seconds / VERIFY_INTERVAL_SECONDS))
    for _ in range(attempts):
        if cancel_event.is_set():
            return False, served
        served = probe()
        if version_at_least(served):
            return True, served
        sleep(VERIFY_INTERVAL_SECONDS)
    return False, served


def run_release_update(
    *,
    install_release: Callable[..., int],
    restart_server: Callable[[], object],
    probe: Callable[[], str],
    cancel_event: threading.Event,
    on_output: Callable[[str], None],
    wait_seconds: float = VERIFY_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """The install button's own path (#112, #71) under the new contract:
    install the verified release, restart the server Voxa manages, and only
    then re-check the served version. Nothing is reported successful while
    the server still answers with an old version (#185)."""
    exit_code = install_release(on_output=on_output, cancel_event=cancel_event)
    if cancel_event.is_set():
        return False, ""
    if exit_code != 0:
        raise InstallerError(f"Installer exited with status {exit_code}.")
    on_output("Restarting Ollama…")
    restart_server()
    return verify_update(probe, cancel_event=cancel_event, wait_seconds=wait_seconds, sleep=sleep)


def run_choice_a(
    *,
    install_privileged: Callable[..., int],
    probe: Callable[[], str],
    cancel_event: threading.Event,
    on_output: Callable[[str], None],
    wait_seconds: float = VERIFY_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """Choice (a) (#185): update the system Ollama through the privileged
    path that already exists — the pinned official install script through
    installer.install_ollama, which restarts the service it manages itself.
    The exit code is never success: the re-check of the served version is
    (step 3), and when it still finds an old server the caller tells the
    user the one command that restarts the service."""
    exit_code = install_privileged(on_output=on_output, cancel_event=cancel_event)
    if cancel_event.is_set():
        return False, ""
    if exit_code != 0:
        raise InstallerError(f"Installer exited with status {exit_code}.")
    return verify_update(probe, cancel_event=cancel_event, wait_seconds=wait_seconds, sleep=sleep)


def run_choice_b(
    *,
    settings: Settings,
    private_binary: Path,
    install_release: Callable[..., int],
    save_settings: Callable[[], None],
    restart_server: Callable[[], object],
    probe: Callable[[], str],
    cancel_event: threading.Event,
    on_output: Callable[[str], None],
    pull_default_brain: Callable[[], None] | None = None,
    wait_seconds: float = VERIFY_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """Choice (b) (#185): stop asking the host's Ollama and run Voxa's own
    on a port of its own. The private copy is installed only when it is not
    there yet — never silently — and the switch is written to the settings
    so it survives a restart; the re-check then proves the server Voxa now
    talks to is the new one before anything is reported successful."""
    if not private_binary.is_file():
        on_output("Voxa's own Ollama is not installed yet — installing it…")
        exit_code = install_release(on_output=on_output, cancel_event=cancel_event)
        if cancel_event.is_set():
            return False, ""
        if exit_code != 0:
            raise InstallerError(f"Installer exited with status {exit_code}.")
    settings.ollama_url = MANAGED_OLLAMA_URL
    settings.managed_ollama_binary = str(private_binary)
    save_settings()
    on_output("Restarting Ollama…")
    restart_server()
    ok, served = verify_update(probe, cancel_event=cancel_event, wait_seconds=wait_seconds, sleep=sleep)
    if not ok:
        return False, served
    if pull_default_brain is not None:
        on_output("Re-creating the default brain…")
        pull_default_brain()
    return True, served