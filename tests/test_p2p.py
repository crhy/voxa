"""Task vd02b (crhy/voxa#117): Spaced 0.8b arrives over a BitTorrent swarm whose web
seed is the GitHub release file, and Voxa seeds it back. All of it runs against a
fake aria2c script: the swarm itself is proven by tools/p2p_smoke.py."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from voxa import p2p
from voxa.smallbrain import DownloadError

FAKE_BODY = """import base64, os, sys, time
outdir = None
for a in sys.argv[1:]:
    if a.startswith("--dir="):
        outdir = a.split("=", 1)[1]
mode = os.environ["FAKE_MODE"]
name = os.environ.get("FAKE_NAME", "out.bin")
if mode in ("ok", "bad"):
    with open(os.path.join(outdir, name), "wb") as fh:
        fh.write(base64.b64decode(os.environ["FAKE_CONTENT"]))
    print("[#a1b2c3 0/100(0%) CN:1 SV:1 DL:0B]")
    print("[#a1b2c3 100/100(100%) CN:1 SV:1 DL:0B]", flush=True)
    raise SystemExit(0)
if mode == "stall":
    print("[#a1b2c3 50/100(50%) CN:1 SV:1 DL:0B]", flush=True)
    time.sleep(30)
    raise SystemExit(0)
if mode == "crash":
    print("Download failed.", flush=True)
    raise SystemExit(3)
if mode == "seeder":
    with open(os.environ["FAKE_MARKER"], "w") as fh:
        fh.write(str(os.getpid()))
    os.execvp("sleep", ["sleep", "300"])
raise SystemExit(2)
"""

PAYLOAD = b"spaced brain bytes, many of them" * 256


def _bencode(value) -> bytes:
    if isinstance(value, int):
        return f"i{value}e".encode()
    if isinstance(value, bytes):
        return f"{len(value)}:".encode() + value
    if isinstance(value, str):
        return _bencode(value.encode())
    if isinstance(value, dict):
        return b"d" + b"".join(_bencode(k) + _bencode(value[k]) for k in sorted(value)) + b"e"
    if isinstance(value, list):
        return b"l" + b"".join(_bencode(v) for v in value) + b"e"
    raise TypeError(value)


def make_torrent(name: str, length: int, webseed: str = "") -> bytes:
    info = {"name": name, "piece length": 16384, "pieces": b"0" * 20, "length": length}
    top = {"announce": "udp://tracker.example.invalid/announce", "info": info}
    if webseed:
        top["url-list"] = webseed  # GitHub's .torrent files carry a string here
    return _bencode(top)


def fake_aria2c(tmp_path: Path, mode: str, **env) -> str:
    """A fake aria2c whose mode and data are baked in: fetch() cannot hand the
    test extra environment, so the script knows who it is by construction."""
    script = tmp_path / f"aria2c-{mode}"
    baked = "\n".join(
        f"os.environ[{key!r}] = {value!r}" for key, value in (("FAKE_MODE", mode), *env.items())
    )
    script.write_text("#!/usr/bin/env python3\n" + FAKE_BODY.replace(
        "import base64, os, sys, time", "import base64, os, sys, time\n" + baked, 1
    ))
    script.chmod(0o755)
    return str(script)


def write_torrent(tmp_path: Path, name: str, webseed: str = "") -> str:
    url = tmp_path / (name + ".torrent")
    url.write_bytes(make_torrent(name, len(PAYLOAD), webseed))
    return url.as_uri()


# Issue #183: the web seed a .torrent may carry is https-only now, so the fallback tests
# seed with an https URL and a fake opener serves its bytes from memory (the .invalid TLD
# never resolves; the opener never lets the request reach the network).
WEBSEED = "https://example.invalid/model.gguf"


def fake_opener(request, timeout=None):
    """Serve the fake https web seed from memory; everything else (the file:// .torrent)
    goes to the real urlopen."""
    if request.full_url.startswith("https://"):
        return io.BytesIO(PAYLOAD)
    return urllib.request.urlopen(request, timeout=timeout)


def progress_records() -> tuple[list, object]:
    seen: list[tuple[int, int]] = []

    def on_progress(done: int, total: int) -> None:
        seen.append((done, total))

    return seen, on_progress


def wait_for(cond, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_fetch_success_with_the_published_hash(tmp_path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    torrent_url = write_torrent(tmp_path, "model.gguf")
    aria2c = fake_aria2c(tmp_path, "ok", FAKE_NAME="model.gguf", FAKE_CONTENT=base64.b64encode(PAYLOAD).decode())
    seen, on_progress = progress_records()
    stats: dict = {}
    path = p2p.fetch(torrent_url, tmp_path / "dl", sha, on_progress, threading.Event(), aria2c=aria2c, stats=stats)
    assert path.read_bytes() == PAYLOAD
    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert stats["mode"] == "p2p" and stats["peers"] == 1 and stats["webseed"] is False
    # the .torrent is cached next to the file for the Seeder
    assert (tmp_path / "dl" / p2p.CACHE_DIRNAME / "model.gguf.torrent").is_file()


def test_fetch_wrong_hash_deletes_the_file_and_raises(tmp_path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    torrent_url = write_torrent(tmp_path, "model.gguf")
    tampered = b"somebody else's bytes" * 512
    aria2c = fake_aria2c(tmp_path, "bad", FAKE_NAME="model.gguf", FAKE_CONTENT=base64.b64encode(tampered).decode())
    dest = tmp_path / "dl"
    with pytest.raises(DownloadError):
        p2p.fetch(torrent_url, dest, sha, lambda *a: None, threading.Event(), aria2c=aria2c)
    assert not (dest / "model.gguf").exists()


def test_fetch_stalled_swarm_falls_back_to_https(tmp_path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    torrent_url = write_torrent(tmp_path, "model.gguf", webseed=WEBSEED)
    aria2c = fake_aria2c(tmp_path, "stall")
    stats: dict = {}
    path = p2p.fetch(
        torrent_url, tmp_path / "dl", sha, lambda *a: None,
        threading.Event(), stall_timeout=1.0, aria2c=aria2c, stats=stats, opener=fake_opener,
    )
    assert path.read_bytes() == PAYLOAD
    assert stats["mode"] == "https" and stats["webseed"] is True


def test_fetch_missing_aria2c_falls_back_to_https(tmp_path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    torrent_url = write_torrent(tmp_path, "model.gguf", webseed=WEBSEED)
    stats: dict = {}
    path = p2p.fetch(
        torrent_url, tmp_path / "dl", sha, lambda *a: None,
        threading.Event(), aria2c=str(tmp_path / "no-aria2c"), stats=stats, opener=fake_opener,
    )
    assert path.read_bytes() == PAYLOAD
    assert stats["mode"] == "https" and stats["webseed"] is True


def test_fetch_aria2c_failure_falls_back_to_https(tmp_path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    torrent_url = write_torrent(tmp_path, "model.gguf", webseed=WEBSEED)
    aria2c = fake_aria2c(tmp_path, "crash")
    path = p2p.fetch(
        torrent_url, tmp_path / "dl", sha, lambda *a: None,
        threading.Event(), aria2c=aria2c, opener=fake_opener,
    )
    assert path.read_bytes() == PAYLOAD


def test_web_seed_extraction_is_https_only() -> None:
    """Issue #183: only an https:// web seed is taken - the same bar torrentsource.web_seed_urls
    holds. A plain http seed can be rewritten on the way to the machine, and a file:// entry is a
    local path, never a release URL; neither may steer the plain-HTTPS fallback."""
    https = p2p._decoded_torrent(make_torrent("model.gguf", 10, "https://example.invalid/m.gguf"))
    assert https is not None and https.webseed == "https://example.invalid/m.gguf"
    plain_http = p2p._decoded_torrent(make_torrent("model.gguf", 10, "http://example.invalid/m.gguf"))
    assert plain_http is not None and plain_http.webseed == ""
    local = p2p._decoded_torrent(make_torrent("model.gguf", 10, "file:///tmp/m.gguf"))
    assert local is not None and local.webseed == ""


def test_seeding_pauses_on_a_metered_connection(tmp_path) -> None:
    marker = tmp_path / "aria2c.pid"
    torrent = tmp_path / "model.gguf.torrent"
    torrent.write_bytes(make_torrent("model.gguf", len(PAYLOAD)))
    metered = [True]
    aria2c = fake_aria2c(tmp_path, "seeder", FAKE_MARKER=str(marker))
    seeder = p2p.Seeder(
        torrent_path=torrent,
        file_path=tmp_path / "model.gguf",
        upload_kbps=1,
        poll_s=0.05,
        aria2c=aria2c,
        metered=lambda: metered[0],
    )
    seeder.start()
    try:
        assert not wait_for(marker.exists, 1.0)  # metered: nothing may spawn
        assert not marker.exists()
        metered[0] = False
        assert wait_for(marker.exists)  # no longer metered: seeding starts
        pid = int(marker.read_text())
        metered[0] = True
        assert wait_for(lambda: not _alive(pid))  # metered again: the swarm pauses
    finally:
        seeder.stop()


def test_seeder_quit_leaves_no_process(tmp_path) -> None:
    marker = tmp_path / "aria2c.pid"
    torrent = tmp_path / "model.gguf.torrent"
    torrent.write_bytes(make_torrent("model.gguf", len(PAYLOAD)))
    aria2c = fake_aria2c(tmp_path, "seeder", FAKE_MARKER=str(marker))
    seeder = p2p.Seeder(
        torrent_path=torrent,
        file_path=tmp_path / "model.gguf",
        upload_kbps=2048,
        poll_s=0.05,
        aria2c=aria2c,
        metered=lambda: False,
    )
    seeder.start()
    try:
        assert wait_for(marker.exists)
        pid = int(marker.read_text())
        assert _alive(pid)
    finally:
        seeder.stop()
    assert wait_for(lambda: not _alive(pid))  # Voxa quit: the aria2c went with it


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
