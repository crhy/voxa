"""Tests for voxa/voiceinstall.py, mirroring tests/test_faceinstall.py (crhy/voxa#162).

The voice bundle has no hard GPU floor and no external parts, so these cover the same
three trust behaviors the face install got: the manifest's own SHA-256 is pinned, the
unpack refuses members that escape the install folder, and a good bundle installs.
"""

import hashlib
import os
import subprocess

import pytest

from voxa.voiceinstall import INSTALL_SCRIPT, verify_manifest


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