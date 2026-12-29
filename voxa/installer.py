from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .agent.host import host_command  # noqa: E402
from .hardware import detect_gpu_devices  # noqa: E402

INSTALL_SCRIPT_URL = "https://ollama.com/install.sh"

# vx23 (crhy/voxa#132): the install the button runs. Official GitHub release
# assets, each matched against the SHA-256 the release itself publishes, into a
# user-owned prefix; no root and no remote script reaches a shell. vx23b: inside
# the Flatpak that prefix is the app's own data folder, which the sandbox can
# write and the host sees at the same absolute path (see install_ollama_release).
RELEASES_BASE_URL = "https://github.com/ollama/ollama"

# Scripts Voxa is willing to hand to a root shell, keyed by SHA-256 of their exact
# bytes. A digest may only be added after a human has read the script it pins. Run
# ``python tools/pin_ollama_installer.py`` to fetch the current script and print the
# line to paste here (see docs/notes/voxa-verify-before-root.md).
# Task vdict11 (#185): the first pin — the script read on 2026-12-19 installs
# whatever ollama.com/download serves at run time; the pin covers the script's
# bytes, not the release it fetches. Re-run the tool to re-verify.
PINNED_SCRIPT_DIGESTS: dict[str, str] = {
    "17659c2456c9e65a3b11056b76da51774911cb822f47bf44f7f3ecc0c40528a8": "Ollama install.sh, read 2026-12-19",
}


class InstallerError(RuntimeError):
    pass


def is_flatpak() -> bool:
    return Path("/.flatpak-info").exists()


def ollama_data_dir() -> Path:
    """Where vx23b installs Ollama inside the Flatpak: the app's own data folder
    (``~/.var/app/io.github.crhy.voxa/data``), which the sandbox can write and
    the host sees at the same absolute path — no extra Flatpak permission."""
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")).expanduser() / "ollama"


def installed_ollama_binary() -> Path:
    """The `ollama` program Voxa's install button placed, or one that never arrived.
    Inside the Flatpak the release sits behind a ``current`` symlink; outside it,
    vx23's ``~/.local/bin`` symlink names the binary itself."""
    if is_flatpak():
        return ollama_data_dir() / "current" / "bin" / "ollama"
    return Path.home() / ".local" / "bin" / "ollama"


def host_has_ollama(runner=subprocess.run) -> bool:
    """True when the host's PATH already names an `ollama` program."""
    try:
        result = runner(
            host_command(["sh", "-c", "command -v ollama"]),
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
    except Exception:
        return False
    return result.returncode == 0


def ollama_program(runner=subprocess.run) -> str:
    """The program to run as ``ollama serve`` (voxa/server.py): the host's own when
    PATH has one, else the one Voxa installed by ABSOLUTE path (the host sees the
    app's data folder at the same path the sandbox wrote), else the bare name so a
    start fails exactly as it did before."""
    if host_has_ollama(runner):
        return "ollama"
    binary = installed_ollama_binary()
    return str(binary) if binary.exists() else "ollama"


def ollama_program_for(settings, runner=subprocess.run) -> str:
    """The program ``ollama serve`` runs for these settings (voxa/server.py).

    Task vdict11 (#185): when the update flow moved the user onto Voxa's own
    Ollama (choice (b)), the pin in ``settings.managed_ollama_binary`` is the
    program to run — the host's PATH ``ollama`` must never shadow the binary
    the update flow installed and verified. With no pin (the default) the
    answer is exactly ``ollama_program()``: host PATH first, else the private
    binary. A pin whose file is gone falls back the same way, so a deleted
    private copy starts the old way rather than failing to start at all."""
    pinned = str(getattr(settings, "managed_ollama_binary", "") or "").strip()
    if pinned and Path(pinned).is_file():
        return pinned
    return ollama_program(runner)


def ollama_installed(runner=subprocess.run) -> bool:
    """True when an `ollama` program exists: on the host's PATH, or installed by Voxa."""
    return host_has_ollama(runner) or installed_ollama_binary().exists()


def _fetch_install_script(timeout: float = 15.0) -> str:
    request = urllib.request.Request(INSTALL_SCRIPT_URL, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise InstallerError(f"Could not download the Ollama install script: {exc}") from exc


def script_digest(script: str) -> str:
    """SHA-256 of the install script's UTF-8 bytes, as 64 lowercase hex characters."""
    return hashlib.sha256(script.encode("utf-8")).hexdigest()


def verify_install_script(script: str, pinned: dict[str, str] | None = None) -> str:
    """Return the script's digest, or raise when that digest is not pinned.

    Hashing is pure ``hashlib`` over bytes already in memory: no network, no subprocess.
    Callers must not start a privileged process unless this function returns.
    """
    known = pinned if pinned is not None else PINNED_SCRIPT_DIGESTS
    digest = script_digest(script)
    if digest in known:
        return digest
    raise InstallerError(
        f"The Ollama installer downloaded from ollama.com has SHA-256 {digest}, which "
        "Voxa has not pinned, so Voxa will not run unverified content as root. Two "
        "honest routes: review that script and pin this digest in voxa/installer.py "
        "(tools/pin_ollama_installer.py prints the line), or install Ollama from your "
        "distribution's package manager or from https://ollama.com/download"
    )


def _privileged_shell_command() -> list[str]:
    # "-s" reads the script from stdin, so the elevated process only ever
    # sees bytes we already fetched ourselves and verified (see install_ollama).
    base = ["pkexec", "sh", "-s"]
    if is_flatpak():
        # flatpak-spawn --host hands the command to the *host* pkexec, since
        # a sandboxed process cannot show a PolicyKit prompt or install onto
        # the host itself. Requires --talk-name=org.freedesktop.Flatpak.
        return ["flatpak-spawn", "--host", "--directory=/", *base]
    return base


def _feed_stdin(process: subprocess.Popen, script: str) -> None:
    assert process.stdin is not None
    try:
        process.stdin.write(script)
    except (BrokenPipeError, OSError):
        pass
    finally:
        with contextlib.suppress(OSError):
            process.stdin.close()


def install_ollama(
    *,
    on_output: Callable[[str], None],
    cancel_event: threading.Event,
) -> int:
    """Fetch the official Ollama install script and run it as root via pkexec.

    The downloaded bytes are hashed and matched against ``PINNED_SCRIPT_DIGESTS``
    (``verify_install_script``) before any privileged process is started; only bytes
    whose digest someone has pinned are handed over, so the elevated shell never
    reaches the network itself and never runs mutable web content. The user sees a
    native PolicyKit password prompt from ``pkexec`` rather than a terminal.

    Requires ``pkexec`` on the host, and under Flatpak also requires
    ``--talk-name=org.freedesktop.Flatpak`` so ``flatpak-spawn --host`` can
    reach the host's ``pkexec``.
    """
    script = _fetch_install_script()
    verify_install_script(script)
    command = _privileged_shell_command()
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise InstallerError(
            "Could not find pkexec. Install Ollama from your distribution's package "
            "manager or from https://ollama.com/download, or use Voxa's own verified "
            "Ollama install (Preferences → Local AI), which needs no password."
        ) from exc

    assert process.stdout is not None
    threading.Thread(target=_feed_stdin, args=(process, script), daemon=True).start()

    for line in process.stdout:
        if cancel_event.is_set():
            process.terminate()
            break
        stripped = line.rstrip("\n")
        if stripped:
            on_output(stripped)

    return process.wait()


# --- vx23: verified official-release install (crhy/voxa#132) --------------------
#
# What the button runs instead of the script-to-root path above: download the
# official GitHub release archive for this machine, authenticate it against the
# SHA-256 that same release publishes (fail closed: an unverified byte never
# reaches the disk where it can run), extract it into a user-owned prefix under
# ~/.local, and point ~/.local/bin/ollama at it. No administrator password: a
# user prefix needs no service step, because Voxa starts and stops the server
# itself (voxa/server.py runs ``ollama serve``, BackendCapabilities.managed).
# Spaced is sysvinit-only, so a systemd unit is never created or named here.
# Nothing is moved into place until the archive is fully verified and extracted
# in a staging folder, so a refused checksum, a cancel or a bad archive leaves
# the prefix exactly as it was; the final step is one rename.

_ASSET_ARCHES = {"x86_64": "amd64", "aarch64": "arm64"}


def host_arch(machine: str | None = None) -> str:
    """The Ollama release architecture for this machine, or a clear refusal."""
    name = machine or platform.machine()
    try:
        return _ASSET_ARCHES[name]
    except KeyError as exc:
        raise InstallerError(
            f"Ollama publishes no official release build for '{name}'. "
            "Install Ollama yourself from a terminal, following your distribution's instructions."
        ) from exc


def _fetch_url(url: str, timeout: float):
    request = urllib.request.Request(url, method="GET")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise InstallerError(f"Voxa could not reach {url} ({exc}). Check your network connection and try again.") from exc


def _latest_release_tag(base_url: str, timeout: float) -> str:
    with _fetch_url(f"{base_url}/releases/latest", timeout) as response:
        path = urllib.parse.urlparse(response.geturl()).path
    marker = "/releases/tag/"
    if marker not in path:
        raise InstallerError("GitHub did not say which Ollama release is the latest, so Voxa will not guess one.")
    return path.rsplit(marker, 1)[-1]


def _fetch_checksums(base_url: str, tag: str, timeout: float) -> dict[str, str]:
    with _fetch_url(f"{base_url}/releases/download/{tag}/sha256sum.txt", timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    known: dict[str, str] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            known[fields[1].removeprefix("./")] = fields[0]
    if not known:
        raise InstallerError(f"The checksum file published for Ollama {tag} could not be understood; Voxa installs nothing without it.")
    return known


def _select_asset(arch: str, checksums: dict[str, str]) -> tuple[str, str]:
    for name in (f"ollama-linux-{arch}.tar.zst", f"ollama-linux-{arch}.tgz"):
        if name in checksums:
            return name, checksums[name]
    raise InstallerError(f"Ollama publishes no official build for this machine ('ollama-linux-{arch}.tar.zst' is missing).")


# vc132b (crhy/voxa#132): Ollama publishes the AMD part as its own asset,
# ollama-linux-amd64-rocm.tar.zst, unpacked over the normal amd64 build.
# Without it an AMD card sits idle and everything runs on the CPU.
ROCM_ASSET = "ollama-linux-amd64-rocm.tar.zst"


def _machine_has_amd_gpu() -> bool:
    """True when this machine's card listing (voxa/hardware.py, the same one
    Preferences shows) names an AMD card. Best effort and never raising: a
    machine nothing is found on simply has no AMD card, as before."""
    return any(device.vendor == "amd" for device in detect_gpu_devices())


def _download_verified(
    url: str,
    dest: Path,
    expected: str,
    *,
    cancel_event: threading.Event,
    timeout: float,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:
    hasher = hashlib.sha256()
    with _fetch_url(url, timeout) as response, dest.open("wb") as out:
        headers = getattr(response, "headers", None)
        raw_total = headers.get("Content-Length") if headers is not None else None
        total: int | None = None
        if raw_total is not None:
            try:
                parsed = int(raw_total)
            except (TypeError, ValueError):
                parsed = 0
            if parsed > 0:
                total = parsed
        bytes_read = 0
        last_report = time.monotonic()
        last_reported = 0
        while True:
            if cancel_event.is_set():
                raise InstallerError("Installation cancelled.")
            chunk = response.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
            out.write(chunk)
            bytes_read += len(chunk)
            if on_progress is not None:
                now = time.monotonic()
                if now - last_report >= 0.1:
                    last_report = now
                    last_reported = bytes_read
                    on_progress(bytes_read, total)
        if on_progress is not None and bytes_read != last_reported:
            on_progress(bytes_read, total)
    actual = hasher.hexdigest()
    if actual != expected:
        raise InstallerError(
            f"The Ollama download has SHA-256 {actual}, but the release publishes {expected}. "
            "Voxa will not install content it cannot verify."
        )


def _plain_tar(archive: Path, workdir: Path) -> Path:
    """The uncompressed .tar inside ``archive``; only official release bytes reach it."""
    if not archive.name.endswith(".tar.zst"):
        return archive
    tar_path = workdir / archive.name.removesuffix(".zst")
    try:
        from compression import zstd  # Python 3.14+: the stdlib, no extra programs
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise InstallerError(
                "This system cannot decompress the Ollama release: it has neither Python 3.14's zstd support "
                "nor a 'zstd' command. Install zstd, or install Ollama yourself from a terminal."
            ) from None
        with tar_path.open("wb") as out:
            try:
                subprocess.run([zstd_bin, "-dc", "--", str(archive)], check=True, stdout=out, stderr=subprocess.DEVNULL)  # noqa: S603
            except (subprocess.CalledProcessError, OSError) as exc:
                tar_path.unlink(missing_ok=True)
                raise InstallerError("The zstd command could not decompress the Ollama release download.") from exc
        return tar_path
    with archive.open("rb") as source, tar_path.open("wb") as out, zstd.ZstdFile(source, mode="rb") as plain:
        shutil.copyfileobj(plain, out)
    return tar_path


def _safe_extract(tar_path: Path, staging: Path) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, mode="r") as tar:
            try:
                tar.extractall(staging, filter="data")
            except TypeError:  # Python before 3.11.4 has no filter keyword: check by hand instead.
                for member in tar.getmembers():
                    parts = Path(member.name).parts
                    if Path(member.name).is_absolute() or ".." in parts or member.issym() or member.islnk():
                        raise tarfile.ExtractError(f"unsafe entry {member.name!r}") from None
                tar.extractall(staging)
    except (tarfile.TarError, OSError) as exc:
        raise InstallerError(f"The Ollama release archive was rejected or unreadable ({exc}). Nothing was installed.") from exc


def install_ollama_release(
    *,
    on_output: Callable[[str], None],
    cancel_event: threading.Event,
    base_url: str = RELEASES_BASE_URL,
    prefix: Path | None = None,
    arch: str | None = None,
    timeout: float = 30.0,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> int:
    """Install Ollama from its official GitHub release without ever using root.

    The download is matched against the SHA-256 the same release publishes
    before anything is extracted, extraction happens in a staging folder that
    can only be written inside the prefix, and the only step that touches the
    prefix is one atomic rename of the verified folder plus one symlink. A
    mismatched checksum, an unknown architecture, a cancelled download or a
    rejected archive leave the prefix untouched. Voxa manages the server itself,
    so no service (and on sysvinit-only Spaced, never a systemd unit) is needed.

    vc132b (crhy/voxa#132): on x86_64 with an AMD card (voxa/hardware.py's own
    listing), the release's ``ollama-linux-amd64-rocm.tar.zst`` is downloaded
    and verified beside the standard build and unpacked over it, so the card
    is used; a release without that file installs the standard build and says
    so. NVIDIA, cardless and arm64 machines get the standard build alone.

    vx23b (crhy/voxa#132): inside the Flatpak the prefix is the app's own data
    folder, ``$XDG_DATA_HOME/ollama``: the sandbox can write it, the host sees
    the same absolute path, and ``voxa/server.py`` runs the binary from
    ``.../ollama/current/bin/ollama`` (bin/ and its lib/ollama GPU runners sit
    beside each other as in the archive, so the GPU works). Outside the
    Flatpak the prefix stays vx23's ``~/.local``.
    """
    release_arch = arch or host_arch()
    if cancel_event.is_set():
        raise InstallerError("Installation cancelled.")

    in_flatpak = is_flatpak()
    if in_flatpak:
        root_prefix = (prefix if prefix is not None else ollama_data_dir()).expanduser()
        try:
            root_prefix.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InstallerError(f"Voxa's own data folder {root_prefix} could not be created ({exc}).") from exc
        user_owned = os.access(root_prefix, os.W_OK)
    else:
        home_prefix = Path.home()
        root_prefix = (prefix if prefix is not None else home_prefix / ".local").expanduser()
        user_owned = root_prefix == home_prefix / ".local"
        if not user_owned and prefix is not None:
            user_owned = prefix.exists() and os.access(prefix, os.W_OK)
    if not user_owned:
        raise InstallerError(
            f"{root_prefix} is not yours to write, so Voxa cannot install Ollama there without an administrator password. "
            "Install it from a terminal instead."
        )

    on_output(f"Looking up the latest Ollama release from {base_url}…")
    tag = _latest_release_tag(base_url, timeout)
    on_output(f"Latest Ollama release: {tag}")
    checksums = _fetch_checksums(base_url, tag, timeout)
    asset, expected_digest = _select_asset(release_arch, checksums)

    # vc132b: an AMD card gets the ROCm build too, unpacked over the normal one.
    rocm_asset: str | None = None
    if release_arch == "amd64" and _machine_has_amd_gpu():
        if ROCM_ASSET in checksums:
            rocm_asset = ROCM_ASSET
        else:
            on_output("This Ollama release has no AMD build, so the standard build is installed.")

    if in_flatpak:
        # <data dir>/ollama/<tag>/ plus a `current` symlink the server follows.
        release_parent = root_prefix
        release_dir = root_prefix / tag
        workdir = root_prefix / f".ollama-install-{tag}"
        link = root_prefix / "current"
    else:
        release_parent = root_prefix / "lib" / "voxa" / "ollama"
        release_dir = release_parent / tag
        workdir = root_prefix / "lib" / "voxa" / f".ollama-install-{tag}"
        link = root_prefix / "bin" / "ollama"
    if release_dir.exists():
        on_output(f"Ollama {tag} is already installed in {release_dir}; reinstalling it.")
        shutil.rmtree(release_dir)

    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    try:
        on_output(f"Downloading {asset}…")
        _download_verified(
            f"{base_url}/releases/download/{tag}/{asset}",
            workdir / asset,
            expected_digest,
            cancel_event=cancel_event,
            timeout=timeout,
            on_progress=on_progress,
        )
        if rocm_asset is not None:
            # Both files are verified against the release's own checksums while
            # they stream, before any extraction or move: a bad second file
            # raises here and leaves the old installation as it was.
            on_output(f"Downloading {rocm_asset} for the AMD card…")
            _download_verified(
                f"{base_url}/releases/download/{tag}/{rocm_asset}",
                workdir / rocm_asset,
                checksums[rocm_asset],
                cancel_event=cancel_event,
                timeout=timeout,
                on_progress=on_progress,
            )
        on_output(f"SHA-256 verified against the published checksum for {tag}.")
        on_output("Extracting…")
        _safe_extract(_plain_tar(workdir / asset, workdir), workdir / "staging")
        if rocm_asset is not None:
            # Unpacked over the standard one, exactly as Ollama publishes it:
            # the ROCm runners land beside the cuda and vulkan ones.
            _safe_extract(_plain_tar(workdir / rocm_asset, workdir), workdir / "staging")
        staged_binary = workdir / "staging" / "bin" / "ollama"
        if not staged_binary.is_file():
            raise InstallerError(f"The {asset} archive has no bin/ollama; nothing was installed.")

        link.parent.mkdir(parents=True, exist_ok=True)
        staged_binary.chmod(staged_binary.stat().st_mode | 0o755)
        release_parent.mkdir(parents=True, exist_ok=True)
        os.replace(workdir / "staging", release_dir)  # the only step that touches the prefix
        temp_link = link.parent / f".{link.name}-{tag}.tmp"
        target = tag if in_flatpak else os.path.relpath(release_dir / "bin" / "ollama", link.parent)
        temp_link.symlink_to(target)
        os.replace(temp_link, link)  # atomic swap: the old link keeps working until the new one lands
        # The update landed: an older release folder is dead weight (gigabytes),
        # and a failed install never reached this point to delete anything.
        # (The data-dir layout also holds the `current` link and the staging
        # folder; neither is an old release.)
        for stale in release_dir.parent.iterdir():
            if stale == link or stale.name.startswith("."):
                continue
            if stale.is_dir() and stale.name != tag:
                shutil.rmtree(stale, ignore_errors=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    on_output(f"Ollama {tag} installed into {release_dir}; {link.name} links to it.")
    on_output("Voxa starts and stops Ollama itself, so no administrator password was needed.")
    return 0
