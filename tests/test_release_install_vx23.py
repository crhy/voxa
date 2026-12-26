"""vx23 (crhy/voxa#132): the verified official-release install of Ollama.

A fake HTTP server on 127.0.0.1 serves a miniature GitHub release; the install
prefix is always a temp folder owned by the test. Nothing here touches the real
network, a real home folder, or a privileged process: the whole point of vx23 is
that no privileged process exists on this path.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from voxa import installer

TAG = "v99.0.0"
TAG2 = "v99.0.1"
BINARY = b"#!/bin/sh\necho ollama\n"


def _release_archive(
    binary: bytes = BINARY,
    version: str = "99.0.0",
    bad_member: str | None = None,
    mode: str = "w:gz",
) -> bytes:
    """A miniature Ollama release archive: bin/ollama plus lib/ollama/version."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode=mode) as tar:

        def add(name: str, data: bytes, file_mode: int) -> None:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = file_mode
            tar.addfile(info, io.BytesIO(data))

        add("bin/ollama", binary, 0o755)
        add("lib/ollama/version", version.encode(), 0o644)
        if bad_member is not None:
            add(bad_member, b"escaped\n", 0o644)
    return archive.getvalue()





def _release_files(
    tag: str = TAG,
    *,
    binary: bytes = BINARY,
    version: str = "99.0.0",
    wrong_digest: str | None = None,
    bad_member: str | None = None,
    zst: bytes | None = None,
) -> dict[str, bytes]:
    """The files a miniature release publishes under /releases/download/<tag>/."""
    payload = _release_archive(binary=binary, version=version, bad_member=bad_member)
    digest = hashlib.sha256(payload).hexdigest() if wrong_digest is None else wrong_digest
    lines = [f"{digest}  ./ollama-linux-amd64.tgz"]
    files = {
        f"/releases/download/{tag}/ollama-linux-amd64.tgz": payload,
    }
    if zst is not None:
        lines.append(f"{hashlib.sha256(zst).hexdigest()}  ./ollama-linux-amd64.tar.zst")
        files[f"/releases/download/{tag}/ollama-linux-amd64.tar.zst"] = zst
    files[f"/releases/download/{tag}/sha256sum.txt"] = ("\n".join(lines) + "\n").encode()
    return files


def _real_like_link_archive(link_target: str | None = None) -> bytes:
    """A miniature of the real Ollama v0.40.26 archive: its listing was read
    first, and this keeps the real entry kinds, names and their order, with
    tiny payloads instead of the gigabytes."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:

        def add_file(name: str, data: bytes, file_mode: int) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = file_mode
            tar.addfile(info, io.BytesIO(data))

        def add_dir(name: str) -> None:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)

        def add_link(name: str, target: str) -> None:
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.mode = 0o777
            info.linkname = target
            tar.addfile(info)

        add_file("bin/ollama", BINARY, 0o755)
        for license_name in (
            "CPP_HTTPLIB_LICENSE",
            "DLPACK_LICENSE",
            "FMT_LICENSE",
            "GO_LICENSE",
            "LLAMA_CPP_LICENSE",
            "LLAMA_CPP_VENDORS_LICENSE",
            "MLX_C_LICENSE",
            "MLX_LICENSE",
            "PICOJSON_LICENSE",
            "XGRAMMAR_LICENSE",
            "XGRAMMAR_NOTICE",
        ):
            add_file(f"lib/ollama/{license_name}", b"license\n", 0o644)

        add_dir("lib/ollama/cuda_v12/")
        add_file("lib/ollama/cuda_v12/libcudart.so.12.8.90", b"cudart\n", 0o755)
        add_file("lib/ollama/cuda_v12/libggml-cuda.so", b"ggml-cuda\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcublas.so.12.8.5.5", b"cublas\n", 0o755)
        add_link("lib/ollama/cuda_v12/libcublas.so.12", "libcublas.so.12.8.5.5")
        add_link("lib/ollama/cuda_v12/libcudart.so.12", "libcudart.so.12.8.90")
        add_link("lib/ollama/cuda_v12/libcublasLt.so.12", "libcublasLt.so.12.8.5.5")
        add_file("lib/ollama/cuda_v12/libcublasLt.so.12.8.5.5", b"cublaslt\n", 0o755)

        add_dir("lib/ollama/cuda_v13/")
        add_link("lib/ollama/cuda_v13/libnvJitLink.so", "libnvJitLink.so.13")
        add_file("lib/ollama/cuda_v13/libnvJitLink.so.13.0.88", b"jitlink\n", 0o644)
        add_link("lib/ollama/cuda_v13/libcublasLt.so.13", "./libcublasLt.so.13.1.1.3")
        add_file("lib/ollama/cuda_v13/libcublasLt.so.13.1.1.3", b"cublaslt13\n", 0o644)

        add_link(
            "lib/ollama/libggml-base.so",
            link_target if link_target is not None else "libggml-base.so.1",
        )
        add_link("lib/ollama/libggml-base.so.1", "libggml-base.so.1.3.0")
        add_file("lib/ollama/libggml-base.so.1.3.0", b"ggml-base\n", 0o755)
    return archive.getvalue()


def _link_release_files(payload: bytes) -> dict[str, bytes]:
    digest = hashlib.sha256(payload).hexdigest()
    return {
        f"/releases/download/{TAG}/ollama-linux-amd64.tgz": payload,
        f"/releases/download/{TAG}/sha256sum.txt": f"{digest}  ./ollama-linux-amd64.tgz\n".encode(),
    }


class _ReleaseServer:
    """A fake GitHub releases endpoint on 127.0.0.1; every request is recorded."""

    def __init__(self, latest_tag: str, files: dict[str, bytes]) -> None:
        self.latest_tag = latest_tag
        self.files = files
        self.paths_seen: list[str] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.paths_seen.append(self.path)
                if self.path == "/releases/latest":
                    self.send_response(302)
                    self.send_header("Location", f"/releases/tag/{outer.latest_tag}")
                    self.end_headers()
                    return
                if self.path.startswith("/releases/tag/"):
                    body = b"the release page"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = outer.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _ReleaseServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"


def _install(
    prefix: Path,
    server: _ReleaseServer,
    *,
    arch: str = "amd64",
    outputs: list[str] | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    return installer.install_ollama_release(
        on_output=(outputs.append if outputs is not None else (lambda _line: None)),
        cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        base_url=server.base_url,
        prefix=prefix,
        arch=arch,
    )


@pytest.fixture
def prefix(tmp_path: Path) -> Path:
    root = tmp_path / "local"
    root.mkdir()
    return root


def test_good_checksum_installs_into_user_prefix(prefix: Path) -> None:
    outputs: list[str] = []
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server, outputs=outputs) == 0

    link = prefix / "bin" / "ollama"
    assert link.is_symlink()
    assert link.read_bytes() == BINARY
    assert installed_version(prefix) == "99.0.0"
    joined = "\n".join(outputs)
    assert f"Latest Ollama release: {TAG}" in joined
    assert "SHA-256 verified" in joined
    assert "administrator password" in joined


def test_bad_checksum_refuses_and_installs_nothing(prefix: Path) -> None:
    files = _release_files(wrong_digest="0" * 64)
    with _ReleaseServer(TAG, files) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server)

    message = str(excinfo.value)
    assert "SHA-256" in message
    assert "0" * 64 in message
    assert not (prefix / "bin" / "ollama").exists()
    assert not (prefix / "lib" / "voxa" / "ollama").exists()
    assert not list((prefix / "lib" / "voxa").glob(".ollama-install-*"))


def test_asset_missing_from_the_published_checksums_refuses(prefix: Path) -> None:
    files = _release_files()
    digest = hashlib.sha256(files[f"/releases/download/{TAG}/ollama-linux-amd64.tgz"]).hexdigest()
    files[f"/releases/download/{TAG}/sha256sum.txt"] = f"{digest}  ./ollama-linux-arm64.tgz\n".encode()
    with _ReleaseServer(TAG, files) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server)
    assert "ollama-linux-amd64.tar.zst" in str(excinfo.value)
    assert server.paths_seen == ["/releases/latest", f"/releases/tag/{TAG}", f"/releases/download/{TAG}/sha256sum.txt"]


def test_no_network_says_so(prefix: Path) -> None:
    outputs: list[str] = []
    with pytest.raises(installer.InstallerError) as excinfo:
        installer.install_ollama_release(
            on_output=outputs.append,
            cancel_event=threading.Event(),
            base_url="http://127.0.0.1:1",
            prefix=prefix,
            arch="amd64",
        )
    assert "could not reach" in str(excinfo.value).lower()
    assert not (prefix / "bin").exists()


def test_unsupported_arch_refuses_before_downloading(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server, arch="riscv64")
    assert "riscv64" in str(excinfo.value)
    # The release metadata is read, but the big asset download never starts.
    assert server.paths_seen == ["/releases/latest", f"/releases/tag/{TAG}", f"/releases/download/{TAG}/sha256sum.txt"]


# vx23b: inside the Flatpak the button does NOT give up - it installs into the
# app's own data dir, which the sandbox can write and the host sees at the same
# absolute path. Same verify/staging/rename, plus a `current` symlink.


def _flatpak_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pretend to be the shipped Flatpak; return the data dir we would install into."""
    monkeypatch.setattr(installer, "is_flatpak", lambda: True)
    data_home = tmp_path / "var-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    return data_home / "ollama"


def _install_flatpak(server: _ReleaseServer, *, cancel_event: threading.Event | None = None) -> int:
    return installer.install_ollama_release(
        on_output=lambda _line: None,
        cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        base_url=server.base_url,
        arch="amd64",
    )


def test_in_flatpak_install_lands_in_the_apps_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _flatpak_env(tmp_path, monkeypatch)
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install_flatpak(server) == 0

    assert (root / TAG / "bin" / "ollama").read_bytes() == BINARY
    assert (root / "current").is_symlink()
    # The GPU runners from lib/ollama sit beside bin/ as in the archive.
    assert (root / "current" / "lib" / "ollama" / "version").read_text() == "99.0.0"
    assert not (tmp_path / "var-data" / "bin").exists()


def test_in_flatpak_bad_checksum_leaves_no_partial_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _flatpak_env(tmp_path, monkeypatch)
    files = _release_files(wrong_digest="0" * 64)
    with _ReleaseServer(TAG, files) as server:
        with pytest.raises(installer.InstallerError):
            _install_flatpak(server)
    assert not (root / TAG).exists()
    assert not (root / "current").exists()
    assert not list(root.glob(".ollama-install-*"))


def test_in_flatpak_cancelled_run_installs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _flatpak_env(tmp_path, monkeypatch)
    cancelled = threading.Event()
    cancelled.set()
    with _ReleaseServer(TAG, _release_files()) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install_flatpak(server, cancel_event=cancelled)
    assert "cancel" in str(excinfo.value).lower()
    assert not (root / TAG).exists()
    assert not (root / "current").exists()


def test_in_flatpak_update_replaces_and_repoints_current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _flatpak_env(tmp_path, monkeypatch)
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install_flatpak(server) == 0
    files = _release_files(TAG2, binary=b"ollama-v2\n", version="99.0.1")
    with _ReleaseServer(TAG2, files) as server:
        assert _install_flatpak(server) == 0

    assert (root / "current" / "bin" / "ollama").read_bytes() == b"ollama-v2\n"
    assert (root / TAG2).is_dir()
    assert not (root / TAG).exists()


def test_tar_escape_is_refused_and_leaves_nothing(prefix: Path, tmp_path: Path) -> None:
    files = _release_files(bad_member="../escaped")
    with _ReleaseServer(TAG, files) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server)
    assert "archive" in str(excinfo.value).lower()
    assert not (tmp_path / "escaped").exists()
    assert not (prefix / "bin" / "ollama").exists()


def test_archive_with_real_links_is_installed_and_the_links_resolve(prefix: Path) -> None:
    payload = _real_like_link_archive()
    with _ReleaseServer(TAG, _link_release_files(payload)) as server:
        assert _install(prefix, server) == 0

    release = prefix / "lib" / "voxa" / "ollama" / TAG
    cublas = release / "lib" / "ollama" / "cuda_v12" / "libcublas.so.12"
    assert cublas.is_symlink()
    assert os.readlink(cublas) == "libcublas.so.12.8.5.5"
    assert cublas.read_bytes() == b"cublas\n"

    cudart = release / "lib" / "ollama" / "cuda_v12" / "libcudart.so.12"
    assert cudart.is_symlink()
    assert cudart.read_bytes() == b"cudart\n"

    cublaslt13 = release / "lib" / "ollama" / "cuda_v13" / "libcublasLt.so.13"
    assert cublaslt13.is_symlink()
    assert os.readlink(cublaslt13).removeprefix("./") == "libcublasLt.so.13.1.1.3"
    assert cublaslt13.read_bytes() == b"cublaslt13\n"

    base = release / "lib" / "ollama" / "libggml-base.so"
    assert base.is_symlink()
    assert base.read_bytes() == b"ggml-base\n"


@pytest.mark.parametrize("link_target", ["../../../etc/passwd", "/etc/passwd"])
def test_link_that_leads_out_of_the_folder_is_refused(prefix: Path, link_target: str) -> None:
    payload = _real_like_link_archive(link_target=link_target)
    with _ReleaseServer(TAG, _link_release_files(payload)) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server)

    assert "archive" in str(excinfo.value).lower()
    assert not (prefix / "bin" / "ollama").exists()
    assert not list((prefix / "lib" / "voxa").glob(".ollama-install-*"))
    assert not (prefix / "lib" / "voxa" / "ollama").exists()


def test_verified_tar_zst_release_installs(prefix: Path) -> None:
    zstd = pytest.importorskip("compression.zstd")
    payload = _release_archive(binary=b"ollama-zst-binary\n", version="99.0.1-zst", mode="w")
    zst = zstd.compress(payload)
    files = _release_files(zst=zst)
    with _ReleaseServer(TAG, files) as server:
        assert _install(prefix, server) == 0
    assert (prefix / "bin" / "ollama").read_bytes() == b"ollama-zst-binary\n"
    assert installed_version(prefix) == "99.0.1-zst"


def test_update_over_an_existing_install_replaces_it(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server) == 0
    assert installed_version(prefix) == "99.0.0"

    files = _release_files(TAG2, binary=b"ollama-v2\n", version="99.0.1")
    with _ReleaseServer(TAG2, files) as server:
        assert _install(prefix, server) == 0

    assert (prefix / "bin" / "ollama").read_bytes() == b"ollama-v2\n"
    assert installed_version(prefix) == "99.0.1"
    assert not (prefix / "lib" / "voxa" / "ollama" / TAG).exists()


def test_cancelled_run_installs_nothing(prefix: Path) -> None:
    cancelled = threading.Event()
    cancelled.set()
    with _ReleaseServer(TAG, _release_files()) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server, cancel_event=cancelled)
    assert "cancel" in str(excinfo.value).lower()
    assert not (prefix / "bin" / "ollama").exists()


class _CancelAfterFirstChunkResponse:
    """One asset response that stops mid-download: the cancel lands after one chunk."""

    def __init__(self, payload: bytes, cancel_event: threading.Event) -> None:
        self.payload = payload
        self.cancel_event = cancel_event

    def __enter__(self) -> _CancelAfterFirstChunkResponse:
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def read(self, _size: int) -> bytes:
        chunk = self.payload[:1]
        self.cancel_event.set()
        return chunk


def _assert_existing_install_untouched(prefix: Path) -> None:
    assert installed_version(prefix) == "99.0.0"
    assert (prefix / "bin" / "ollama").is_symlink()
    assert (prefix / "bin" / "ollama").read_bytes() == BINARY
    assert not list((prefix / "lib" / "voxa").glob(".ollama-install-*"))
    assert not list((prefix / "bin").glob(".ollama-*.tmp"))


def test_cancel_in_the_middle_of_the_download_leaves_the_old_install_working(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server) == 0
    assert installed_version(prefix) == "99.0.0"

    replacement = _release_files(TAG, binary=b"ollama-v2\n", version="99.0.2")
    payload = replacement[f"/releases/download/{TAG}/ollama-linux-amd64.tgz"]
    cancel_event = threading.Event()
    real_fetch = installer._fetch_url

    def fetch(url: str, timeout: float):
        if url.endswith("/ollama-linux-amd64.tgz"):
            return _CancelAfterFirstChunkResponse(payload, cancel_event)
        return real_fetch(url, timeout)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(installer, "_fetch_url", fetch)
    try:
        with _ReleaseServer(TAG, replacement) as server:
            with pytest.raises(installer.InstallerError) as excinfo:
                _install(prefix, server, cancel_event=cancel_event)
    finally:
        monkeypatch.undo()

    assert "cancel" in str(excinfo.value).lower()
    _assert_existing_install_untouched(prefix)


def test_cancel_while_unpacking_leaves_the_old_install_working(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server) == 0
    assert installed_version(prefix) == "99.0.0"

    replacement = _release_files(TAG, binary=b"ollama-v2\n", version="99.0.2")
    cancel_event = threading.Event()

    def on_output(line: str) -> None:
        if line == "Extracting…":
            cancel_event.set()

    with _ReleaseServer(TAG, replacement) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            installer.install_ollama_release(
                on_output=on_output,
                cancel_event=cancel_event,
                base_url=server.base_url,
                prefix=prefix,
                arch="amd64",
            )

    assert "cancel" in str(excinfo.value).lower()
    _assert_existing_install_untouched(prefix)


def test_failure_while_unpacking_leaves_the_old_install_working(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server) == 0
    assert installed_version(prefix) == "99.0.0"

    payload = b"this is not an ollama release archive\n"
    digest = hashlib.sha256(payload).hexdigest()
    corrupt = {
        f"/releases/download/{TAG}/ollama-linux-amd64.tgz": payload,
        f"/releases/download/{TAG}/sha256sum.txt": f"{digest}  ./ollama-linux-amd64.tgz\n".encode(),
    }
    with _ReleaseServer(TAG, corrupt) as server:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server)

    assert "archive" in str(excinfo.value).lower()
    _assert_existing_install_untouched(prefix)


def test_reinstall_same_tag_replaces_and_points_at_the_new_install(prefix: Path) -> None:
    with _ReleaseServer(TAG, _release_files()) as server:
        assert _install(prefix, server) == 0
    replacement = _release_files(TAG, binary=b"ollama-v2\n", version="99.0.2")
    with _ReleaseServer(TAG, replacement) as server:
        assert _install(prefix, server) == 0

    assert (prefix / "bin" / "ollama").read_bytes() == b"ollama-v2\n"
    assert installed_version(prefix) == "99.0.2"
    assert not list((prefix / "lib" / "voxa" / "ollama").glob(".*"))


def test_host_arch_maps_supported_machines() -> None:
    assert installer.host_arch("x86_64") == "amd64"
    assert installer.host_arch("aarch64") == "arm64"


def test_host_arch_refuses_other_machines() -> None:
    with pytest.raises(installer.InstallerError) as excinfo:
        installer.host_arch("riscv64")
    assert "riscv64" in str(excinfo.value)


def installed_version(prefix: Path) -> str:
    """The version marker inside the installed release folder, or a failing miss."""
    releases = list((prefix / "lib" / "voxa" / "ollama").iterdir())
    assert len(releases) == 1, releases
    return (releases[0] / "lib" / "ollama" / "version").read_text()
