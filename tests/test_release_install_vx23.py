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
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from voxa import installer
from voxa.hardware import GpuDevice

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


_OLLAMA_LICENSES = (
    "CPP_HTTPLIB_LICENSE", "DLPACK_LICENSE", "FMT_LICENSE", "GO_LICENSE",
    "LLAMA_CPP_LICENSE", "LLAMA_CPP_VENDORS_LICENSE", "MLX_C_LICENSE",
    "MLX_LICENSE", "PICOJSON_LICENSE", "XGRAMMAR_LICENSE", "XGRAMMAR_NOTICE",
)


def _ollama_shaped_archive() -> bytes:
    """The real Ollama v0.40.26 archive's shape: 49 regular files and 28 links
    (symlinks between versioned .so names and hardlinks between identical
    builds), tiny payloads, the real entry order. vc132c's per-member
    ``filter="data"`` extraction has to unpack all of it in one pass."""
    archive = io.BytesIO()
    files = 0
    links = 0
    with tarfile.open(fileobj=archive, mode="w") as tar:
        def add_file(name: str, data: bytes, file_mode: int = 0o644) -> None:
            nonlocal files
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = file_mode
            tar.addfile(info, io.BytesIO(data))
            files += 1

        def add_dir(name: str) -> None:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)

        def add_sym(name: str, target: str) -> None:
            nonlocal links
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.mode = 0o777
            info.linkname = target
            tar.addfile(info)
            links += 1

        def add_hard(name: str, target: str) -> None:
            nonlocal links
            info = tarfile.TarInfo(name)
            info.type = tarfile.LNKTYPE
            info.mode = 0o644
            info.linkname = target
            tar.addfile(info)
            links += 1

        add_file("bin/ollama", BINARY, 0o755)
        for license_name in _OLLAMA_LICENSES:
            add_file(f"lib/ollama/{license_name}", b"license\n")
        add_file("lib/ollama/version", b"0.40.26\n")
        add_file("lib/ollama/libggml-base.so.1.3.0", b"ggml-base\n", 0o755)
        add_file("lib/ollama/libggml.so.1.3.0", b"ggml\n", 0o755)
        add_file("lib/ollama/libggml-cpu.so.1.3.0", b"ggml-cpu\n", 0o755)
        add_file("lib/ollama/libllama.so.1.3.0", b"llama\n", 0o755)
        add_file("lib/ollama/libgfortran.so.5", b"gfortran\n")
        add_file("lib/ollama/libquadmath.so.0", b"quadmath\n")
        add_file("lib/ollama/libstdc++.so.6", b"stdc++\n")
        add_file("lib/ollama/libgcc_s.so.1", b"gcc_s\n", 0o755)
        add_file("lib/ollama/libollama.so", b"ollama\n", 0o755)

        add_dir("lib/ollama/cuda_v12/")
        add_file("lib/ollama/cuda_v12/libcudart.so.12.8.90", b"cudart\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcublas.so.12.8.5.5", b"cublas\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcublasLt.so.12.8.5.5", b"cublaslt\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcufft.so.11.2.5.5", b"cufft\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcurand.so.10.3.4.50", b"curand\n", 0o755)
        add_file("lib/ollama/cuda_v12/libcusparse.so.12.5.7.53", b"cusparse\n", 0o755)
        add_file("lib/ollama/cuda_v12/libnvrtc.so.12.8.61", b"nvrtc\n", 0o755)
        add_file("lib/ollama/cuda_v12/libnvJitLink.so.12.8.61", b"jitlink12\n", 0o644)
        add_file("lib/ollama/cuda_v12/libcudnn.so.9", b"cudnn\n", 0o755)
        add_file("lib/ollama/cuda_v12/libnccl.so.2", b"nccl\n", 0o755)
        add_file("lib/ollama/cuda_v12/libnvtx3.so", b"nvtx3\n", 0o755)
        add_file("lib/ollama/cuda_v12/libnvshmem.so", b"nvshmem\n", 0o755)
        add_file("lib/ollama/cuda_v12/libggml-cuda.so", b"ggml-cuda\n", 0o755)

        add_dir("lib/ollama/cuda_v13/")
        add_file("lib/ollama/cuda_v13/libcublasLt.so.13.1.1.3", b"cublaslt13\n", 0o755)
        add_file("lib/ollama/cuda_v13/libcublas.so.13.1.1.3", b"cublas13\n", 0o755)
        add_file("lib/ollama/cuda_v13/libcudart.so.13.0.61", b"cudart13\n", 0o755)
        add_file("lib/ollama/cuda_v13/libcufft.so.12.0.2.61", b"cufft13\n", 0o755)
        add_file("lib/ollama/cuda_v13/libnvJitLink.so.13.0.88", b"jitlink\n", 0o644)

        add_dir("lib/ollama/rocm/")
        add_file("lib/ollama/rocm/libggml-rocblas.so.0", b"rocblas\n", 0o755)
        add_file("lib/ollama/rocm/libhip.so.0", b"hip\n", 0o755)
        add_file("lib/ollama/rocm/librocblas.so.0", b"rocblas-lib\n", 0o755)
        add_file("lib/ollama/rocm/libmiopen.so.0", b"miopen\n", 0o755)
        add_file("lib/ollama/rocm/libamdhip64.so.6", b"amdhip64\n", 0o755)
        add_file("lib/ollama/rocm/libhsa-runtime64.so.1", b"hsa\n", 0o755)
        add_file("lib/ollama/rocm/libamd_comgr.so.2", b"comgr\n", 0o755)
        add_file("lib/ollama/rocm/libhipenv.so.0", b"hipenv\n", 0o755)
        add_file("lib/ollama/rocm/librocminfo.so.1", b"rocminfo\n", 0o755)

        # Symlinks between versioned names, member-dir-relative as Ollama ships.
        add_sym("lib/ollama/libggml-base.so", "libggml-base.so.1")
        add_sym("lib/ollama/libggml-base.so.1", "libggml-base.so.1.3.0")
        add_sym("lib/ollama/libggml.so", "libggml.so.1")
        add_sym("lib/ollama/libggml.so.1", "libggml.so.1.3.0")
        add_sym("lib/ollama/libggml-cpu.so", "libggml-cpu.so.1")
        add_sym("lib/ollama/libggml-cpu.so.1", "libggml-cpu.so.1.3.0")
        add_sym("lib/ollama/libllama.so", "libllama.so.1")
        add_sym("lib/ollama/libllama.so.1", "libllama.so.1.3.0")
        add_sym("lib/ollama/cuda_v12/libcudart.so.12", "libcudart.so.12.8.90")
        add_sym("lib/ollama/cuda_v12/libcublas.so.12", "libcublas.so.12.8.5.5")
        add_sym("lib/ollama/cuda_v12/libcublasLt.so.12", "libcublasLt.so.12.8.5.5")
        add_sym("lib/ollama/cuda_v12/libcufft.so.11", "libcufft.so.11.2.5.5")
        add_sym("lib/ollama/cuda_v12/libcurand.so.10", "libcurand.so.10.3.4.50")
        add_sym("lib/ollama/cuda_v12/libcusparse.so.12", "libcusparse.so.12.5.7.53")
        add_sym("lib/ollama/cuda_v13/libcublasLt.so.13", "./libcublasLt.so.13.1.1.3")
        add_sym("lib/ollama/cuda_v13/libnvJitLink.so", "libnvJitLink.so.13")
        add_sym("lib/ollama/cuda_v13/libnvJitLink.so.13", "libnvJitLink.so.13.0.88")
        add_sym("lib/ollama/rocm/libggml-rocblas.so", "libggml-rocblas.so.0")
        add_sym("lib/ollama/rocm/libhip.so", "libhip.so.0")
        add_sym("lib/ollama/rocm/librocblas.so", "librocblas.so.0")
        add_sym("lib/ollama/rocm/libmiopen.so", "libmiopen.so.0")
        add_sym("lib/ollama/rocm/libamdhip64.so", "libamdhip64.so.6")

        # Hardlinks between identical builds, full-path targets as tar stores.
        add_hard("lib/ollama/cuda_v12/libcudart.so.12.8.90.alt", "lib/ollama/cuda_v12/libcudart.so.12.8.90")
        add_hard("lib/ollama/cuda_v12/libcublas.so.12.8.5.5.alt", "lib/ollama/cuda_v12/libcublas.so.12.8.5.5")
        add_hard("lib/ollama/cuda_v13/libcublasLt.so.13.1.1.3.alt", "lib/ollama/cuda_v13/libcublasLt.so.13.1.1.3")
        add_hard("lib/ollama/libggml-base.so.1.3.0.alt", "lib/ollama/libggml-base.so.1.3.0")
        add_hard("lib/ollama/rocm/librocblas.so.0.alt", "lib/ollama/rocm/librocblas.so.0")
        add_hard("lib/ollama/libllama.so.1.3.0.alt", "lib/ollama/libllama.so.1.3.0")

    assert files == 49, files
    assert links == 28, links
    return archive.getvalue()


def _link_release_files(payload: bytes) -> dict[str, bytes]:
    digest = hashlib.sha256(payload).hexdigest()
    return {
        f"/releases/download/{TAG}/ollama-linux-amd64.tgz": payload,
        f"/releases/download/{TAG}/sha256sum.txt": f"{digest}  ./ollama-linux-amd64.tgz\n".encode(),
    }


class _ReleaseServer:
    """A fake GitHub releases endpoint on 127.0.0.1; every request is recorded.
    ``on_path``, when given, runs on every request before it is served."""

    def __init__(self, latest_tag: str, files: dict[str, bytes], on_path: Callable[[str], None] | None = None) -> None:
        self.latest_tag = latest_tag
        self.files = files
        self.on_path = on_path
        self.paths_seen: list[str] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.paths_seen.append(self.path)
                if outer.on_path is not None:
                    outer.on_path(self.path)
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


def test_ollama_shaped_archive_unpacks_all_28_links(prefix: Path) -> None:
    """The real Ollama archive's 49 files and 28 links (symlinks + hardlinks)
    all unpack through vc132c's per-member data filter, and every link lands
    where it should and resolves."""
    payload = _ollama_shaped_archive()
    with _ReleaseServer(TAG, _link_release_files(payload)) as server:
        assert _install(prefix, server) == 0

    release = prefix / "lib" / "voxa" / "ollama" / TAG
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r") as tar:
        members = tar.getmembers()
    files = [m for m in members if m.isfile()]
    symlinks = [m for m in members if m.issym()]
    hardlinks = [m for m in members if m.islnk()]
    assert len(files) == 49
    assert len(symlinks) + len(hardlinks) == 28

    for member in files:
        assert (release / member.name).is_file(), member.name

    for member in symlinks:
        path = release / member.name
        assert path.is_symlink(), member.name
        assert path.exists(), f"{member.name} does not resolve"

    for member in hardlinks:
        path = release / member.name
        target = release / member.linkname
        assert path.exists(), member.name
        assert os.stat(path).st_ino == os.stat(target).st_ino, member.name

    # A few spot checks on the bytes and the stored target strings.
    assert (release / "bin" / "ollama").read_bytes() == BINARY
    assert (release / "lib" / "ollama" / "version").read_text() == "0.40.26\n"
    cublaslt13 = release / "lib" / "ollama" / "cuda_v13" / "libcublasLt.so.13"
    assert os.readlink(cublaslt13).removeprefix("./") == "libcublasLt.so.13.1.1.3"
    assert cublaslt13.read_bytes() == b"cublaslt13\n"
    ggml_base = release / "lib" / "ollama" / "libggml-base.so"
    assert os.readlink(ggml_base) == "libggml-base.so.1"
    assert ggml_base.read_bytes() == b"ggml-base\n"
    rocblas = release / "lib" / "ollama" / "rocm" / "librocblas.so"
    assert os.readlink(rocblas) == "librocblas.so.0"
    assert rocblas.read_bytes() == b"rocblas-lib\n"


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


# vc132b (crhy/voxa#132): an AMD card gets the release's own ROCm build too,
# downloaded and verified beside the standard one and unpacked over it. The
# fakes copy the real v0.40.26 release: sha256sum.txt lists the linux assets in
# the published order (amd64, arm64, amd64-rocm), the standard amd64 tar holds
# bin/ollama, the licence files, the cuda_v12 runner directory, libggml-base and
# llama-server, and ollama-linux-amd64-rocm.tar.zst holds everything under
# lib/ollama/rocm_v7_2/ (rocblas kernels first, then the hip libraries).


def _amd_card() -> list[GpuDevice]:
    return [GpuDevice(0, "amd", "AMD GPU", 24.0, 1.0, 12.0, "amd:0")]


def _nvidia_card() -> list[GpuDevice]:
    return [GpuDevice(0, "nvidia", "NVIDIA GeForce RTX 4070 Ti SUPER", 16.0, 0.5, 20.0, "nvidia:0", "0000:01:00.0")]


def _entries_to_tar(entries: list[tuple[str, bytes, int]]) -> bytes:
    """A tar of the given entries; a name ending in "/" is a directory entry."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, data, file_mode in entries:
            info = tarfile.TarInfo(name=name)
            info.mode = file_mode
            if name.endswith("/"):
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return archive.getvalue()


def _standard_amd64_archive(binary: bytes = BINARY, version: str = "99.0.0") -> bytes:
    return _entries_to_tar([
        ("bin/ollama", binary, 0o755),
        ("lib/ollama/LLAMA_CPP_LICENSE", b"licence\n", 0o644),
        ("lib/ollama/cuda_v12/", b"", 0o755),
        ("lib/ollama/cuda_v12/libggml-cuda.so", b"cuda runner\n", 0o644),
        ("lib/ollama/libggml-base.so", b"ggml base\n", 0o644),
        ("lib/ollama/llama-server", b"server\n", 0o755),
        ("lib/ollama/version", version.encode(), 0o644),
    ])


def _rocm_archive() -> bytes:
    return _entries_to_tar([
        ("lib/ollama/rocm_v7_2/", b"", 0o755),
        ("lib/ollama/rocm_v7_2/rocblas/library/", b"", 0o755),
        ("lib/ollama/rocm_v7_2/rocblas/library/Kernels.so-000-gfx1100.hsaco", b"kernels\n", 0o644),
        ("lib/ollama/rocm_v7_2/libggml-hip.so", b"hip runner\n", 0o644),
        ("lib/ollama/rocm_v7_2/libhipblas.so.3.2.70201", b"hipblas\n", 0o644),
    ])


def _amd_release_files(
    tag: str = TAG,
    *,
    version: str = "99.0.0",
    binary: bytes = BINARY,
    rocm_digest: str | None = None,
    include_rocm: bool = True,
    arm64: bool = False,
) -> dict[str, bytes]:
    """A miniature release in the real v0.40.26 shape: the standard amd64 build,
    optionally the arm64 build, and optionally the AMD (ROCm) build with a
    published digest that may differ from the bytes served."""
    zstd = pytest.importorskip("compression.zstd")
    lines: list[str] = []
    files: dict[str, bytes] = {}
    standard = zstd.compress(_standard_amd64_archive(binary=binary, version=version))
    lines.append(f"{hashlib.sha256(standard).hexdigest()}  ./ollama-linux-amd64.tar.zst")
    files[f"/releases/download/{tag}/ollama-linux-amd64.tar.zst"] = standard
    if arm64:
        arm = zstd.compress(_standard_amd64_archive(binary=binary, version=version))
        lines.append(f"{hashlib.sha256(arm).hexdigest()}  ./ollama-linux-arm64.tar.zst")
        files[f"/releases/download/{tag}/ollama-linux-arm64.tar.zst"] = arm
    if include_rocm:
        rocm = zstd.compress(_rocm_archive())
        digest = rocm_digest if rocm_digest is not None else hashlib.sha256(rocm).hexdigest()
        lines.append(f"{digest}  ./ollama-linux-amd64-rocm.tar.zst")
        files[f"/releases/download/{tag}/ollama-linux-amd64-rocm.tar.zst"] = rocm
    files[f"/releases/download/{tag}/sha256sum.txt"] = ("\n".join(lines) + "\n").encode()
    return files


def _downloaded_assets(server: _ReleaseServer, tag: str) -> list[str]:
    return [
        path.rsplit("/", 1)[-1]
        for path in server.paths_seen
        if path.startswith(f"/releases/download/{tag}/") and not path.endswith("sha256sum.txt")
    ]


def test_amd_card_on_x86_64_installs_the_rocm_build_over_the_standard_one(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _amd_card)
    outputs: list[str] = []
    with _ReleaseServer(TAG, _amd_release_files()) as server:
        assert _install(prefix, server, outputs=outputs) == 0

    release = prefix / "lib" / "voxa" / "ollama" / TAG
    assert (release / "bin" / "ollama").read_bytes() == BINARY
    assert (release / "lib" / "ollama" / "cuda_v12" / "libggml-cuda.so").read_bytes() == b"cuda runner\n"
    assert (release / "lib" / "ollama" / "rocm_v7_2" / "libggml-hip.so").read_bytes() == b"hip runner\n"
    assert installed_version(prefix) == "99.0.0"
    assert _downloaded_assets(server, TAG) == ["ollama-linux-amd64.tar.zst", "ollama-linux-amd64-rocm.tar.zst"]
    assert "Downloading ollama-linux-amd64-rocm.tar.zst for the AMD card…" in outputs


def test_nvidia_card_gets_only_the_standard_file(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _nvidia_card)
    with _ReleaseServer(TAG, _amd_release_files()) as server:
        assert _install(prefix, server) == 0

    assert _downloaded_assets(server, TAG) == ["ollama-linux-amd64.tar.zst"]
    assert not (prefix / "lib" / "voxa" / "ollama" / TAG / "lib" / "ollama" / "rocm_v7_2").exists()


def test_a_machine_with_no_card_gets_only_the_standard_file(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", lambda: [])
    with _ReleaseServer(TAG, _amd_release_files()) as server:
        assert _install(prefix, server) == 0

    assert _downloaded_assets(server, TAG) == ["ollama-linux-amd64.tar.zst"]
    assert not (prefix / "lib" / "voxa" / "ollama" / TAG / "lib" / "ollama" / "rocm_v7_2").exists()


def test_arm64_gets_only_the_standard_file_even_with_an_amd_card(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _amd_card)
    with _ReleaseServer(TAG, _amd_release_files(arm64=True)) as server:
        assert _install(prefix, server, arch="arm64") == 0

    assert _downloaded_assets(server, TAG) == ["ollama-linux-arm64.tar.zst"]
    assert installed_version(prefix) == "99.0.0"


def test_a_bad_second_file_refuses_and_leaves_the_old_installation(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _amd_card)
    with _ReleaseServer(TAG, _amd_release_files()) as server:
        assert _install(prefix, server) == 0

    # The release publishes one digest for the ROCm file but serves different
    # bytes: the mismatch must refuse before anything is moved into place.
    files = _amd_release_files(TAG2, version="99.0.1", binary=b"ollama-v2\n", rocm_digest="1" * 64)
    with _ReleaseServer(TAG2, files) as server2:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server2)

    assert "SHA-256" in str(excinfo.value)
    assert "1" * 64 in str(excinfo.value)
    assert installed_version(prefix) == "99.0.0"
    assert (prefix / "bin" / "ollama").read_bytes() == BINARY
    assert not (prefix / "lib" / "voxa" / "ollama" / TAG2).exists()
    assert not list((prefix / "lib" / "voxa").glob(".ollama-install-*"))


def test_a_cancel_during_the_second_download_leaves_the_old_installation(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _amd_card)
    with _ReleaseServer(TAG, _amd_release_files()) as server:
        assert _install(prefix, server) == 0

    cancel = threading.Event()
    rocm_path = f"/releases/download/{TAG2}/ollama-linux-amd64-rocm.tar.zst"

    def on_path(path: str) -> None:
        if path == rocm_path:
            cancel.set()  # the user cancels while the ROCm file is being fetched

    files = _amd_release_files(TAG2, version="99.0.1", binary=b"ollama-v2\n")
    with _ReleaseServer(TAG2, files, on_path=on_path) as server2:
        with pytest.raises(installer.InstallerError) as excinfo:
            _install(prefix, server2, cancel_event=cancel)

    assert "cancel" in str(excinfo.value).lower()
    assert installed_version(prefix) == "99.0.0"
    assert (prefix / "bin" / "ollama").read_bytes() == BINARY
    assert not (prefix / "lib" / "voxa" / "ollama" / TAG2).exists()


def test_a_release_without_an_amd_file_installs_the_standard_build_and_says_so(prefix: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "detect_gpu_devices", _amd_card)
    outputs: list[str] = []
    with _ReleaseServer(TAG, _amd_release_files(include_rocm=False)) as server:
        assert _install(prefix, server, outputs=outputs) == 0

    assert installed_version(prefix) == "99.0.0"
    assert _downloaded_assets(server, TAG) == ["ollama-linux-amd64.tar.zst"]
    assert "This Ollama release has no AMD build, so the standard build is installed." in outputs
