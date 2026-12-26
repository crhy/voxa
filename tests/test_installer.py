from __future__ import annotations

import hashlib
import io
import threading
import time
from unittest.mock import patch

import pytest

from voxa import installer


class FakeStdin:
    def __init__(self) -> None:
        self.written = ""
        self.closed = False

    def write(self, data: str) -> None:
        self.written += data

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    def __init__(self, output: str, returncode: int = 0) -> None:
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(output)
        self._returncode = returncode
        self.terminated = False

    def wait(self) -> int:
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True


def _pin(script: str = "echo hi") -> dict[str, str]:
    """install_ollama only runs a script whose digest is pinned, so the fixture's
    own digest is pinned here rather than the gate being loosened."""
    return {installer.script_digest(script): "test fixture script"}


def test_privileged_shell_command_wraps_with_flatpak_spawn_when_sandboxed() -> None:
    with patch.object(installer, "is_flatpak", return_value=True):
        assert installer._privileged_shell_command() == ["flatpak-spawn", "--host", "--directory=/", "pkexec", "sh", "-s"]


def test_privileged_shell_command_runs_directly_outside_flatpak() -> None:
    with patch.object(installer, "is_flatpak", return_value=False):
        assert installer._privileged_shell_command() == ["pkexec", "sh", "-s"]


def test_feed_stdin_writes_script_and_closes() -> None:
    class Process:
        pass

    process = Process()
    process.stdin = FakeStdin()

    installer._feed_stdin(process, "echo hi")

    assert process.stdin.written == "echo hi"
    assert process.stdin.closed is True


def test_install_ollama_streams_output_and_returns_exit_code() -> None:
    fake_process = FakeProcess("Downloading...\nInstalling...\n", returncode=0)
    lines: list[str] = []
    with (
        patch.object(installer, "_fetch_install_script", return_value="echo hi"),
        patch.object(installer, "PINNED_SCRIPT_DIGESTS", _pin()),
        patch("subprocess.Popen", return_value=fake_process),
    ):
        exit_code = installer.install_ollama(on_output=lines.append, cancel_event=threading.Event())
    assert exit_code == 0
    assert lines == ["Downloading...", "Installing..."]


def test_install_ollama_raises_a_clear_error_when_pkexec_is_missing() -> None:
    with (
        patch.object(installer, "_fetch_install_script", return_value="echo hi"),
        patch.object(installer, "PINNED_SCRIPT_DIGESTS", _pin()),
        patch("subprocess.Popen", side_effect=FileNotFoundError),
        pytest.raises(installer.InstallerError),
    ):
        installer.install_ollama(on_output=lambda _line: None, cancel_event=threading.Event())


def test_install_ollama_stops_reading_and_terminates_when_cancelled() -> None:
    fake_process = FakeProcess("line one\nline two\nline three\n", returncode=-15)
    cancel_event = threading.Event()
    lines: list[str] = []

    def capture(line: str) -> None:
        lines.append(line)
        if line == "line one":
            cancel_event.set()

    with (
        patch.object(installer, "_fetch_install_script", return_value="echo hi"),
        patch.object(installer, "PINNED_SCRIPT_DIGESTS", _pin()),
        patch("subprocess.Popen", return_value=fake_process),
    ):
        installer.install_ollama(on_output=capture, cancel_event=cancel_event)

    assert lines == ["line one"]
    assert fake_process.terminated is True


class FakeDownloadResponse:
    """A fake response object for _download_verified: chunks and a Content-Length."""

    def __init__(self, chunks: list[bytes], total: int | None = None, delay: float = 0.12) -> None:
        self.headers = {} if total is None else {"Content-Length": str(total)}
        self._chunks = list(chunks)
        self._delay = delay

    def __enter__(self) -> FakeDownloadResponse:
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def read(self, _size: int) -> bytes:
        if not self._chunks:
            return b""
        time.sleep(self._delay)
        return self._chunks.pop(0)


def _fake_download_url(response: FakeDownloadResponse):
    return lambda _url, _timeout: response


def test_download_progress_reports_bytes_and_percent_and_ends_at_100(tmp_path) -> None:
    chunks = [b"a" * 10, b"b" * 10, b"c" * 10]
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "download"
    progress: list[tuple[int, int | None]] = []

    with patch.object(installer, "_fetch_url", _fake_download_url(
        FakeDownloadResponse(chunks, total=len(payload))
    )):
        installer._download_verified(
            "http://fake",
            dest,
            digest,
            cancel_event=threading.Event(),
            timeout=30.0,
            on_progress=lambda bytes_read, total: progress.append((bytes_read, total)),
        )

    assert dest.read_bytes() == payload
    assert progress
    assert all(total == len(payload) for _bytes_read, total in progress)
    bytes_read = [bytes_read for bytes_read, _total in progress]
    assert bytes_read == [10, 20, 30]
    assert all(a <= b for a, b in zip(bytes_read, bytes_read[1:], strict=False))
    percent = [bytes_read * 100 // total for bytes_read, total in progress]
    assert percent == [33, 66, 100]
    assert all(a <= b for a, b in zip(percent, percent[1:], strict=False))
    assert percent[-1] == 100


def test_download_progress_without_a_total_uses_only_bytes(tmp_path) -> None:
    chunks = [b"a" * 10, b"b" * 10, b"c" * 10]
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "download"
    progress: list[tuple[int, int | None]] = []

    with patch.object(installer, "_fetch_url", _fake_download_url(
        FakeDownloadResponse(chunks, total=None)
    )):
        installer._download_verified(
            "http://fake",
            dest,
            digest,
            cancel_event=threading.Event(),
            timeout=30.0,
            on_progress=lambda bytes_read, total: progress.append((bytes_read, total)),
        )

    assert dest.read_bytes() == payload
    assert progress
    assert all(total is None for _bytes_read, total in progress)
    bytes_read = [bytes_read for bytes_read, _total in progress]
    assert bytes_read == [10, 20, 30]
    assert all(a <= b for a, b in zip(bytes_read, bytes_read[1:], strict=False))
    assert bytes_read[-1] == len(payload)
    # No percent calculation happens here: total is None and never 0.


def test_cancel_still_stops_the_download(tmp_path) -> None:
    payload = b"abc"
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "download"
    cancel_event = threading.Event()
    cancel_event.set()
    progress: list[tuple[int, int | None]] = []

    with patch.object(installer, "_fetch_url", _fake_download_url(
        FakeDownloadResponse([payload], total=len(payload))
    )):
        with pytest.raises(installer.InstallerError, match="cancelled"):
            installer._download_verified(
                "http://fake",
                dest,
                digest,
                cancel_event=cancel_event,
                timeout=30.0,
                on_progress=lambda bytes_read, total: progress.append((bytes_read, total)),
            )

    assert progress == []


def test_a_failed_checksum_still_fails(tmp_path) -> None:
    payload = b"abc"
    dest = tmp_path / "download"
    progress: list[tuple[int, int | None]] = []

    with patch.object(installer, "_fetch_url", _fake_download_url(
        FakeDownloadResponse([payload], total=len(payload))
    )):
        with pytest.raises(installer.InstallerError, match="SHA-256"):
            installer._download_verified(
                "http://fake",
                dest,
                "0" * 64,
                cancel_event=threading.Event(),
                timeout=30.0,
                on_progress=lambda bytes_read, total: progress.append((bytes_read, total)),
            )

    assert dest.read_bytes() == payload
    assert progress[-1] == (len(payload), len(payload))
