"""#132: Voxa must never start a privileged ``pkexec sh`` root shell.

This scans every Python source in ``voxa/`` for a literal command whose
arguments begin ``pkexec`` then ``sh`` (or a string spelling it), because a
downloaded script must not be handed to an elevated shell at all.
"""

from __future__ import annotations

import ast
import hashlib
import re
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from voxa import installer

ROOT = Path(__file__).resolve().parents[1]


def _pkexec_sh_sites() -> list[str]:
    hits: list[str] = []
    for path in (ROOT / "voxa").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.List):
                for first, second in zip(node.elts, node.elts[1:], strict=False):
                    if (
                        isinstance(first, ast.Constant)
                        and isinstance(second, ast.Constant)
                        and first.value == "pkexec"
                        and second.value == "sh"
                    ):
                        hits.append(str(path))
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"\bpkexec\s+sh\b", node.value):
                    hits.append(str(path))
    return hits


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


def test_no_voxa_code_starts_pkexec_sh() -> None:
    assert _pkexec_sh_sites() == []
