"""vdict9 (#188): the voice-server download the Preferences Voice section drives.

The other designed voices install through ``voiceinstall.install``: the bash INSTALL_SCRIPT
downloads each part, refuses bytes whose sha256 does not match the manifest, unpacks
atomically into ``.new`` and moves it into place. These tests pin the two promises the
release depends on - a checksum mismatch is a hard failure, and a cancel stops the download
instead of orphaning it - with a fake process, no network and no real disk writes.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import pytest

from voxa.voiceinstall import INSTALL_SCRIPT, Manifest, Part, install, install_command, parse_manifest

SHA_A = "a" * 64
SHA_B = "b" * 64


def _manifest() -> Manifest:
    return Manifest(
        version="1",
        download_bytes=0,
        install_bytes=0,
        parts=(Part(name="p0", url="https://example.com/p0", bytes=1, sha256=SHA_A),),
    )


class FakeProc:
    def __init__(self, lines: list[str]) -> None:
        self.stdout = lines
        self.terminated = False
        self.waited = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self) -> None:
        self.waited = True


def _popen(lines: list[str]):
    def make(cmd, **kwargs):
        return FakeProc(lines)

    return make


def test_a_checksum_mismatch_is_a_hard_failure() -> None:
    ok, msg = install(
        _manifest(), lambda *a: None, threading.Event(),
        popen=_popen(["ERROR checksum p0\n"]), free_bytes=lambda: 10**9,
    )
    assert ok is False
    assert "checksum" in msg


def test_a_cancelled_download_stops_instead_of_orphaning_it() -> None:
    cancel = threading.Event()
    cancel.set()
    holder: dict = {}

    def popen(cmd, **kwargs):
        proc = FakeProc(["PROGRESS 50 100\n", "DONE\n"])
        holder["proc"] = proc
        return proc

    ok, msg = install(_manifest(), lambda *a: None, cancel, popen=popen, free_bytes=lambda: 10**9)
    assert ok is False
    assert msg == "Cancelled."
    assert holder["proc"].terminated is True


def test_the_install_script_verifies_the_manifest_sha256_before_it_unpacks() -> None:
    # The download is only accepted after sha256sum matches the manifest pin, and a wrong
    # checksum aborts the install before the unpack step ever runs.
    assert 'sha256sum "$f"' in INSTALL_SCRIPT
    assert 'echo "ERROR checksum $name"; exit 1' in INSTALL_SCRIPT
    assert INSTALL_SCRIPT.index("ERROR checksum") < INSTALL_SCRIPT.index("UNPACKING")


def test_a_wrong_sha256_in_the_manifest_is_refused_at_parse_time() -> None:
    # A part whose sha256 is not 64 hex characters never reaches the download.
    with pytest.raises(ValueError):
        parse_manifest(
            '{"version": "1", "parts": [{"name": "p0", "url": "https://x/p0",'
            ' "bytes": 1, "sha256": "not-a-sha"}]}'
        )


def test_the_real_script_refuses_bytes_that_do_not_match_the_pin(tmp_path: Path) -> None:
    # End to end through bash: a stubbed curl serves bytes that are NOT the release's, so the
    # checksum gate must reject them and leave nothing installed.
    payload = b"wrong bytes"
    home = tmp_path / "home"
    home.mkdir()
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "curl").write_text(
        "#!/bin/sh\n"
        'out=""; url=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in -o) shift; out="$1" ;; *) url="$1" ;; esac\n'
        "  shift\n"
        "done\n"
        "printf '%s' \"wrong bytes\" > \"$out\"\n"
    )
    (stub / "curl").chmod(0o755)
    # The manifest pin is a DIFFERENT sha from anything the stub could serve, so the served
    # bytes must be refused and nothing installed.
    env = dict(os.environ, HOME=str(home), PATH=f"{stub}:{os.environ['PATH']}")
    argv = [
        "bash", "-c", INSTALL_SCRIPT, "bash", "1", "1",
        "p0", "https://example.com/p0", str(len(payload)), "c" * 64,
    ]
    result = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=60)
    assert "ERROR checksum p0" in result.stdout
    assert not (home / ".local/share/voxa/voice-server").exists()


def test_install_command_carries_the_pin_to_the_script() -> None:
    cmd = install_command(_manifest())
    assert SHA_A in cmd