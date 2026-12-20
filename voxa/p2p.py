# SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch Voxa's release models over a BitTorrent swarm and seed them back (issue #117).

The Spaced 0.8b brain is published as a GitHub release asset with a .torrent next to
it; the GitHub file itself is that torrent's web seed (BEP 19), so the swarm works
with zero peers: a download starts from GitHub immediately and every machine that
already fetched the model seeds it to the others. aria2c carries BitTorrent, DHT,
trackers and web seeds in one binary, so this module drives it as a subprocess.

Three rules shape the code:

* a fetch that goes wrong falls back to the plain HTTPS download, no question asked:
  no aria2c binary, no bytes inside STALL_TIMEOUT, or an aria2c failure all end in
  voxa.smallbrain's download with the same progress callback;
* a fetched file is only trusted when it hashes to the release's published sha256;
  a wrong hash deletes the file and raises DownloadError (a peer must never change
  what users install);
* the Seeder never runs on a metered connection (network-manager's GENERAL.METERED)
  and stops with Voxa, so no orphan aria2c is left seeding after the app quits.

voxa/torrentsource.py reads these torrents offline; this module only reuses its
strict bencode decoder (GitHub's .torrent files carry url-list as a string, which
read_torrent rejects), and never contacts the network through it.
"""

from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import smallbrain
from . import torrentsource as ts

# No downloaded byte inside this long means the swarm is dead to us: fall back.
STALL_TIMEOUT = 20.0
# The Seeder's default upload cap, the p2p_upload_kbps setting's default (KB/s).
DEFAULT_UPLOAD_KBPS = 2048
# Where the fetched .torrent files are cached, so the Seeder can re-use them.
CACHE_DIRNAME = ".voxa-p2p"
# The seeding policy, read from Settings once at startup (p2p_seed,
# p2p_upload_kbps) so smallbrain stays a pure downloader.
_seed_enabled = True
_upload_kbps = DEFAULT_UPLOAD_KBPS

# aria2c's connection count in its status line: "[#e3fe58 ... CN:1 SV:1 DL:30MiB ...]".
_CONNECTIONS_RE = re.compile(r"CN:(\d+)")


def configure(seed_enabled: bool, upload_kbps: int) -> None:
    """Apply the p2p_seed / p2p_upload_kbps settings at startup."""
    global _seed_enabled, _upload_kbps
    _seed_enabled = bool(seed_enabled)
    try:
        _upload_kbps = max(0, int(upload_kbps))
    except (TypeError, ValueError):
        _upload_kbps = DEFAULT_UPLOAD_KBPS


def seed_policy() -> tuple[bool, int]:
    return _seed_enabled, _upload_kbps


class TorrentFields:
    """The three facts p2p needs from a fetched .torrent's metadata."""

    def __init__(self, name: str, length: int, webseed: str) -> None:
        self.name = name
        self.length = length
        self.webseed = webseed


def _decoded_torrent(data: bytes) -> TorrentFields | None:
    """The single file name, byte length and web seed of a readable .torrent.

    None for anything else: an unreadable (strict decoder), multi-file or
    nameless torrent. A multi-file torrent would change where the bytes land,
    and the plain HTTPS download knows nothing about it."""
    try:
        value, _ = ts.decode_bencode(data)
    except ts.TorrentError:
        return None
    if not isinstance(value, dict):
        return None
    info = value.get(b"info")
    if not isinstance(info, dict) or b"files" in info:
        return None
    name = info.get(b"name")
    length = info.get(b"length")
    if not isinstance(name, bytes) or not isinstance(length, int):
        return None
    try:
        filename = name.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not filename or "/" in filename or "\\" in filename or filename in (".", "..") or filename.startswith("."):
        return None
    urls = value.get(b"url-list", b"")
    if isinstance(urls, bytes):
        urls = [urls]
    if not isinstance(urls, list):
        urls = []
    # Issue #183: https-only, the same bar voxa/torrentsource.py::web_seed_urls holds: a plain
    # http seed can be rewritten on the way to the machine and the release it stands for is
    # published over https; a file:// entry is a local path, never a release URL.
    webseed = next(
        (url.decode("utf-8") for url in urls if isinstance(url, bytes) and url.startswith(b"https://")),
        "",
    )
    return TorrentFields(filename, length, webseed)


def cache_dir(dest_dir: Path) -> Path:
    return Path(dest_dir) / CACHE_DIRNAME


def _cache_path(dest_dir: Path, name: str) -> Path:
    return cache_dir(dest_dir) / (name + ".torrent")


def _read_torrent_bytes(torrent_url: str, opener, cancel: threading.Event) -> bytes | None:
    if cancel.is_set():
        return None
    try:
        request = urllib.request.Request(torrent_url)
        with opener(request, timeout=30) as response:
            return response.read()
    except (urllib.error.URLError, OSError):
        return None


def _name_from_torrent_url(torrent_url: str) -> str:
    """The model's file name when the .torrent could not be read: the URL's last
    path segment, with the .torrent suffix GitHub release assets append removed."""
    tail = urllib.parse.urlparse(torrent_url).path.rsplit("/", 1)[-1]
    return tail[: -len(".torrent")] if tail.endswith(".torrent") else tail


def _plain_url(torrent_url: str, webseed: str) -> str:
    """Where the plain HTTPS fallback reads: the torrent's own web seed when it
    has one, else the release URL GitHub's .torrent asset name is built from."""
    return webseed or _name_from_torrent_url(torrent_url)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _terminate(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _discard_partial(dest_dir: Path, name: str) -> None:
    """Drop the half file and aria2c's control file after a cancelled or stalled run."""
    (dest_dir / name).unlink(missing_ok=True)
    (dest_dir / (name + ".aria2")).unlink(missing_ok=True)


def _run_aria2c(
    binary: str,
    torrent_path: Path,
    dest_dir: Path,
    name: str,
    total: int,
    on_progress: Callable[[int, int], None],
    cancel: threading.Event,
    stall_timeout: float,
    stats: dict | None,
) -> str:
    """Run one aria2c fetch of the cached torrent. "done", "failed", "cancelled" or "stalled".

    aria2c with a piped stdout holds its status lines back until it exits, so
    progress is measured from the bytes landing in the partial file: no byte in
    stall_timeout means the swarm is silent and the caller falls back to HTTPS.
    The console still gets read for the connection count in the stats."""
    proc = subprocess.Popen(
        [
            binary,
            f"--dir={dest_dir}",
            "--seed-ratio=0",
            "--seed-time=0",  # fetch only; the Seeder seeds, aria2c must not
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--file-allocation=none",
            str(torrent_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
    )
    fd = proc.stdout.fileno()
    last_size = -1
    last_bytes_at = time.monotonic()
    try:
        while True:
            if cancel.is_set():
                _terminate(proc)
                return "cancelled"
            if select.select([fd], [], [], 0.25)[0]:
                chunk = os.read(fd, 65536)
                if not chunk:
                    rc = proc.wait()
                    return "done" if rc == 0 else "failed"
                if stats is not None:
                    found = [int(x) for x in _CONNECTIONS_RE.findall(chunk.decode("utf-8", errors="replace"))]
                    if found:
                        stats["peers"] = max(stats.get("peers", 0), max(found))
            target = dest_dir / name
            size = target.stat().st_size if target.is_file() else 0
            if size > last_size:
                last_size = size
                last_bytes_at = time.monotonic()
                on_progress(size, total)
            if time.monotonic() - last_bytes_at > stall_timeout:
                _terminate(proc)
                return "stalled"
    finally:
        try:
            proc.stdout.close()
        except (OSError, ValueError):
            pass


def fetch(
    torrent_url: str,
    dest_dir: Path | str,
    sha256: str,
    on_progress: Callable[[int, int], None],
    cancel: threading.Event,
    *,
    stall_timeout: float = STALL_TIMEOUT,
    aria2c: str | None = None,
    opener=urllib.request.urlopen,
    stats: dict | None = None,
) -> Path:
    """Fetch ``<file>.torrent`` from the release, download its file over the swarm
    with aria2c, and return the verified path; wrong sha256 deletes the file and
    raises DownloadError. Without aria2c, or without bytes in ``stall_timeout``,
    fall back to smallbrain's plain HTTPS download, no question asked."""
    if cancel.is_set():
        raise smallbrain.DownloadCancelled()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    torrent_bytes = _read_torrent_bytes(torrent_url, opener, cancel)
    meta = _decoded_torrent(torrent_bytes) if torrent_bytes else None
    name = meta.name if meta else _name_from_torrent_url(torrent_url)
    total = meta.length if meta else 0
    webseed = meta.webseed if meta else ""
    if stats is not None:
        stats.setdefault("peers", 0)
        stats["webseed"] = bool(webseed)

    cache = _cache_path(dest_dir, name)
    if torrent_bytes:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(torrent_bytes)

    binary = aria2c or shutil.which("aria2c")
    if binary and not os.path.isfile(binary):
        binary = None  # a missing aria2c is no binary at all: fall back, no crash
    if binary and meta is not None:
        result = _run_aria2c(binary, cache, dest_dir, name, total, on_progress, cancel, stall_timeout, stats)
        if result == "cancelled":
            _discard_partial(dest_dir, name)
            raise smallbrain.DownloadCancelled()
        if result == "done":
            final = dest_dir / name
            if not final.is_file() or (total and final.stat().st_size != total) or _sha256(final) != sha256:
                final.unlink(missing_ok=True)
                raise smallbrain.DownloadError("The download was damaged; please try again.")
            if stats is not None:
                stats["mode"] = "p2p"
            return final
        _discard_partial(dest_dir, name)

    if stats is not None:
        stats["mode"] = "https"
    model = smallbrain.ModelFile("", "", "", name, total, sha256, direct_url=_plain_url(torrent_url, webseed))
    return smallbrain.download(model, on_progress, cancel, directory=dest_dir, opener=opener)


def metered_connection() -> bool:
    """True when a network-manager device reports the connection as metered
    (yes or guess-yes). No nmcli, or one that cannot be asked, is not metered."""
    try:
        out = subprocess.run(
            ["nmcli", "-t", "-f", "GENERAL.METERED", "dev", "show"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    for line in out.splitlines():
        _, _, value = line.partition(":")
        if value.strip().lower() in ("yes", "guess-yes"):
            return True
    return False


@dataclass
class Seeder:
    """Keep one verified file seeding with aria2c while Voxa runs.

    The controller thread checks the connection once every poll: on a metered
    connection the aria2c process is stopped (the swarm pauses), and it starts
    again the moment the connection is not metered. stop() shuts the process
    down cleanly so no orphan aria2c outlives Voxa."""

    torrent_path: Path
    file_path: Path
    upload_kbps: int = DEFAULT_UPLOAD_KBPS
    poll_s: float = 5.0
    aria2c: str | None = None
    metered: Callable[[], bool] = metered_connection
    proc: subprocess.Popen | None = field(default=None, init=False)
    stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    thread: threading.Thread | None = field(default=None, init=False)

    def _binary(self) -> str | None:
        return self.aria2c or shutil.which("aria2c")

    def _spawn(self) -> None:
        binary = self._binary()
        if not binary or not os.path.isfile(binary):
            return
        self.proc = subprocess.Popen(
            [
                binary,
                f"--dir={self.file_path.parent}",
                "--seed-ratio=0",  # seed on, not stop at ratio 1
                "--check-integrity=true",  # verify the file we seed against the torrent
                f"--max-overall-upload-limit={self.upload_kbps}K",
                "--auto-file-renaming=false",
                str(self.torrent_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _loop(self) -> None:
        while not self.stop_event.wait(self.poll_s):
            if self.metered():
                self._halt()
            elif self.proc is None or self.proc.poll() is not None:
                self._spawn()
        self._halt()

    def _halt(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            _terminate(self.proc)
        self.proc = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="p2p-seeder", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None
        self._halt()


_active: Seeder | None = None
_lock = threading.Lock()


def start_seeding(torrent_url: str, path: Path, upload_kbps: int = DEFAULT_UPLOAD_KBPS) -> Seeder | None:
    """Seed the verified model at ``path`` while Voxa runs; a previous seeding stops."""
    global _active
    path = Path(path)
    cache = _cache_path(path.parent, path.name)
    if not cache.is_file():
        data = _read_torrent_bytes(torrent_url, urllib.request.urlopen, threading.Event())
        if data is None:
            return None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    with _lock:
        if _active is not None:
            _active.stop()
        seeder = Seeder(cache, path, upload_kbps=upload_kbps)
        _active = seeder
        seeder.start()
    return seeder


def stop_seeding() -> None:
    """Stop any seeding Voxa started; called when Voxa quits."""
    global _active
    with _lock:
        if _active is not None:
            _active.stop()
            _active = None
