"""Tests for voxa/voiceinstall.py, mirroring tests/test_faceinstall.py (crhy/voxa#162).

The voice bundle has no hard GPU floor and no external parts, so these cover the same
three trust behaviors the face install got: the manifest's own SHA-256 is pinned, the
unpack refuses members that escape the install folder, and a good bundle installs.
"""

import hashlib
import os
import subprocess
import threading
from pathlib import Path

import pytest

from voxa.voiceinstall import (
    INSTALL_SCRIPT,
    Manifest,
    Part,
    gb,
    install,
    install_command,
    offer_text,
    parse_manifest,
    remove_command,
    verify_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _good_manifest_text() -> str:
    return (
        '{"version": "1", "download_bytes": 2000000000, "install_bytes": 4000000000,'
        ' "parts": [{"name": "voice-server-1.tar.xz.part00",'
        ' "url": "https://example.com/p0", "bytes": 2000000000, "sha256": "' + "a" * 64 + '"}]}'
    )


def _bundle_tar_xz(members: list[dict]) -> bytes:
    """A tar.xz built from {name, type?, linkname?, data?} member dicts."""
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for member in members:
            info = tarfile.TarInfo(member["name"])
            info.type = member.get("type", tarfile.REGTYPE)
            if member.get("linkname"):
                info.linkname = member["linkname"]
            data = member.get("data", b"")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data) if data else None)
    return buf.getvalue()


def _run_install_script(tmp_path, payload: bytes):
    """Run INSTALL_SCRIPT with the part already downloaded (sha matches), no network needed."""
    home = tmp_path / "home"
    dl = home / ".local/share/voxa/voice-server.download"
    dl.mkdir(parents=True)
    (dl / "p0").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    argv = ["bash", "-c", INSTALL_SCRIPT, "bash", "1", "1", "p0", "https://x/p0", str(len(payload)), sha]
    env = dict(os.environ, HOME=str(home))
    return subprocess.run(argv, capture_output=True, text=True, env=env, timeout=60), home


# --- manifest pin ---


def test_the_voice_pin_is_empty_until_the_bundle_is_published():
    # voice-server-1 is not published yet; the empty pin must fail closed, not install.
    import voxa.voiceinstall as vi

    assert vi.MANIFEST_SHA256 == ""
    with pytest.raises(ValueError, match="has not pinned"):
        verify_manifest(b'{"parts": []}')


def test_verify_manifest_accepts_the_pinned_bytes(monkeypatch):
    import voxa.voiceinstall as vi

    raw = _good_manifest_text().encode("utf-8")
    monkeypatch.setattr(vi, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    verify_manifest(raw)  # must not raise


def test_fetch_manifest_verifies_the_pin_before_parsing(monkeypatch):
    import voxa.voiceinstall as vi

    raw = _good_manifest_text().encode("utf-8")
    monkeypatch.setattr(vi, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self):
            return raw

    monkeypatch.setattr(vi.urllib.request, "urlopen", lambda url, timeout=15.0: FakeResponse())
    manifest = vi.fetch_manifest()
    assert manifest.version == "1"


def test_fetch_manifest_refuses_a_manifest_that_is_not_the_pinned_one(monkeypatch):
    import voxa.voiceinstall as vi

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self):
            return _good_manifest_text().encode("utf-8") + b" "

    monkeypatch.setattr(vi.urllib.request, "urlopen", lambda url, timeout=15.0: FakeResponse())
    with pytest.raises(ValueError, match="has not pinned"):
        vi.fetch_manifest()


# --- safe unpack ---


def test_the_script_refuses_a_member_that_escapes_the_install_folder(tmp_path):
    import tarfile

    payload = _bundle_tar_xz([
        {"name": "voice_server.py", "data": b"print(1)\n"},
        {"name": "../evil.txt", "data": b"bad"},
        {"name": "esc", "type": tarfile.SYMTYPE, "linkname": "/etc/passwd"},
        {"name": "dev", "type": tarfile.CHRTYPE},
    ])
    result, home = _run_install_script(tmp_path, payload)
    assert "ERROR unpack" in result.stdout
    assert not (home / ".local/share/voxa/voice-server").exists()
    assert not (home / ".local/share/voxa/evil.txt").exists()


def test_the_script_installs_a_good_bundle_with_its_relative_links(tmp_path):
    import tarfile

    payload = _bundle_tar_xz([
        {"name": "voice_server.py", "data": b"print(1)\n"},
        {"name": "voices/hi.wav", "data": b"RIFF...."},
        {"name": "venvlink", "type": tarfile.SYMTYPE, "linkname": "voice_server.py"},
    ])
    result, home = _run_install_script(tmp_path, payload)
    assert result.stdout.split()[-1] == "DONE"
    installed = home / ".local/share/voxa/voice-server"
    assert (installed / "voice_server.py").read_text() == "print(1)\n"
    assert (installed / "voices/hi.wav").read_text() == "RIFF...."
    assert os.readlink(installed / "venvlink") == "voice_server.py"
    assert (installed / "BUNDLE_VERSION").read_text().strip() == "1"


def test_script_syntax():
    subprocess.run(["bash", "-n", "-c", INSTALL_SCRIPT], check=True)


# --- manifest parsing (crhy/voxa#182: mirror test_faceinstall's coverage) -----
# The #162 tests above pin the manifest's own bytes; these cover what the pin lets
# through: a well-formed manifest parses into its parts, and a malformed one is refused.


def test_parse_manifest_good():
    m = parse_manifest(_good_manifest_text())
    assert m.version == "1"
    assert m.download_bytes == 2000000000
    assert m.install_bytes == 4000000000
    assert len(m.parts) == 1
    assert m.parts[0].name == "voice-server-1.tar.xz.part00"
    assert m.parts[0].sha256 == SHA_A


def test_parse_bad_json():
    with pytest.raises(ValueError):
        parse_manifest("not json")


def test_parse_manifest_must_be_an_object():
    with pytest.raises(ValueError):
        parse_manifest("[]")


def test_parse_no_parts():
    with pytest.raises(ValueError):
        parse_manifest('{"version": "1"}')
    with pytest.raises(ValueError):
        parse_manifest('{"version": "1", "parts": []}')


def test_parse_part_name_slash():
    with pytest.raises(ValueError):
        parse_manifest('{"parts": [{"name": "a/b", "url": "https://x", "bytes": 1, "sha256": "' + SHA_A + '"}]}')


def test_parse_part_name_dot():
    with pytest.raises(ValueError):
        parse_manifest('{"parts": [{"name": ".hidden", "url": "https://x", "bytes": 1, "sha256": "' + SHA_A + '"}]}')


def test_parse_non_https_url():
    with pytest.raises(ValueError):
        parse_manifest('{"parts": [{"name": "p0", "url": "http://x", "bytes": 1, "sha256": "' + SHA_A + '"}]}')


def test_parse_bad_sha():
    with pytest.raises(ValueError):
        parse_manifest('{"parts": [{"name": "p0", "url": "https://x", "bytes": 1, "sha256": "abc"}]}')


def test_parse_bad_bytes():
    with pytest.raises(ValueError):
        parse_manifest('{"parts": [{"name": "p0", "url": "https://x", "bytes": "1", "sha256": "' + SHA_A + '"}]}')


# --- install command construction (crhy/voxa#182) ----------------------------


def test_install_command_order():
    m = Manifest(
        version="7",
        download_bytes=0,
        install_bytes=0,
        parts=(
            Part(name="p0", url="https://x/0", bytes=100, sha256=SHA_A),
            Part(name="p1", url="https://x/1", bytes=200, sha256=SHA_B),
        ),
    )
    cmd = install_command(m)
    assert cmd[:3] == ["bash", "-c", INSTALL_SCRIPT]
    assert cmd[3] == "bash"
    assert cmd[4] == "7"
    assert cmd[5] == "2"
    assert cmd[6:] == [
        "p0", "https://x/0", "100", SHA_A,
        "p1", "https://x/1", "200", SHA_B,
    ]


def test_remove_command_targets_the_voice_bundle_dirs():
    cmd = remove_command()
    assert cmd[:2] == ["bash", "-c"]
    script = cmd[2]
    assert "$HOME/.local/share/voxa/voice-server" in script
    assert "voice-server.download" in script
    assert "voice-server.new" in script


# --- the install driver (crhy/voxa#182, mirrors test_faceinstall) -------------


class FakeProc:
    def __init__(self, lines):
        self.stdout = lines
        self.terminated = False
        self.waited = False

    def terminate(self):
        self.terminated = True

    def wait(self):
        self.waited = True


def _popen(lines):
    def make(cmd, **kwargs):
        proc = FakeProc(lines)
        proc.cmd = cmd
        proc.kwargs = kwargs
        return proc

    return make


def test_install_done():
    m = Manifest(version="1", download_bytes=0, install_bytes=0, parts=(Part("p0", "https://x", 1, SHA_A),))
    calls = []

    def popen(cmd, **kwargs):
        return FakeProc(["PROGRESS 50 100\n", "UNPACKING\n", "DONE\n"])

    ok, msg = install(m, lambda frac, text: calls.append((frac, text)), threading.Event(), popen=popen, free_bytes=lambda: 1)
    assert ok is True
    assert msg == ""
    assert calls[0] == (0.95 * 50 / 100, "Downloading Maggie's voice… 50%")
    assert calls[1] == (0.96, "Unpacking Maggie's voice…")
    assert calls[2] == (1.0, "Maggie installed.")


def test_install_error_checksum():
    m = Manifest(version="1", download_bytes=0, install_bytes=0, parts=(Part("p0", "https://x", 1, SHA_A),))
    ok, msg = install(m, lambda *a: None, threading.Event(), popen=_popen(["ERROR checksum part00\n"]), free_bytes=lambda: 1)
    assert ok is False
    assert msg == "Maggie's voice file part00 failed its checksum."


def test_install_error_download():
    m = Manifest(version="1", download_bytes=0, install_bytes=0, parts=(Part("p0", "https://x", 1, SHA_A),))
    ok, msg = install(m, lambda *a: None, threading.Event(), popen=_popen(["ERROR download part00\n"]), free_bytes=lambda: 1)
    assert ok is False
    assert msg == "Maggie's voice download of part00 failed."


def test_install_no_done():
    m = Manifest(version="1", download_bytes=0, install_bytes=0, parts=(Part("p0", "https://x", 1, SHA_A),))
    ok, msg = install(m, lambda *a: None, threading.Event(), popen=_popen(["PROGRESS 10 100\n"]), free_bytes=lambda: 1)
    assert ok is False
    assert msg == "Maggie's voice download stopped."


def test_install_cancel_stops_the_download():
    m = Manifest(version="1", download_bytes=0, install_bytes=0, parts=(Part("p0", "https://x", 1, SHA_A),))
    cancel = threading.Event()
    cancel.set()
    holder = {}

    def popen(cmd, **kwargs):
        proc = FakeProc(["PROGRESS 10 100\n"])
        holder["p"] = proc
        return proc

    ok, msg = install(m, lambda *a: None, cancel, popen=popen, free_bytes=lambda: 1)
    assert ok is False
    assert msg == "Cancelled."
    assert holder["p"].terminated is True


def test_install_refuses_when_the_disk_is_too_full():
    m = Manifest(version="1", download_bytes=2 * 10**9, install_bytes=3 * 10**9, parts=(Part("p0", "https://x", 1, SHA_A),))

    def no_popen(*_args, **_kwargs):
        raise AssertionError("must not start the download")

    ok, message = install(m, lambda *_a: None, threading.Event(), popen=no_popen, free_bytes=lambda: 10**9)
    assert not ok
    assert message == "Maggie's voice needs about 5 GB of free disk space, and there is 1 GB."


def test_gb_formats_gibibytes():
    assert gb(1024**3) == "1.0"
    assert gb(0) == "0.0"


def test_offer_text_names_maggie_and_the_disk_use():
    m = Manifest(version="1", download_bytes=1024**3, install_bytes=2 * 1024**3, parts=(Part("p0", "https://x", 1, SHA_A),))
    heading, body = offer_text(m)
    assert heading == "Install Maggie (local voice)?"
    assert "Maggie" in body
    # gb() reports GiB, so 1 GiB / 2 GiB bundles read as "1.0" / "2.0".
    assert "1.0" in body and "2.0" in body

# --- the voice-server download the Preferences Voice section drives (vdict9, #188) ---

# The other designed voices install through voiceinstall.install: the bash INSTALL_SCRIPT
# downloads each part, refuses bytes whose sha256 does not match the manifest, unpacks
# atomically into .new and moves it into place. These tests pin the promises the release
# depends on - a checksum mismatch is a hard failure, and a cancel stops the download
# - with a fake process, no network and no real disk writes.


def _manifest() -> Manifest:
    return Manifest(
        version="1",
        download_bytes=0,
        install_bytes=0,
        parts=(Part(name="p0", url="https://example.com/p0", bytes=1, sha256=SHA_A),),
    )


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
