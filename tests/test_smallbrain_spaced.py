"""Task vd01: Voxa's default small brain is Spaced 0.8b from the crhy GitHub release.
Task vdict0: the default is the facts build (spaced-0.8b-facts.gguf) of the same release."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from voxa import smallbrain
from voxa.config import Settings
from voxa.smallbrain import (
    BRAINS,
    DEFAULT_BRAIN,
    SUGGESTION_BRAINS,
    DownloadCancelled,
    DownloadError,
    ModelFile,
    download,
    is_old_default_small,
    migrated_default,
    path_for,
)

pytestmark = pytest.mark.slow

SPACED_URL = "https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-12.26-Q4_K_M.gguf"


def test_brains_leads_with_spaced_from_the_github_release() -> None:
    spaced = BRAINS[0]
    assert spaced is smallbrain.SPACED_FACTS_BRAIN
    assert spaced.label == "Spaced 0.8b"
    assert "spaced" in spaced.filename
    assert spaced.url.startswith("https://github.com/crhy/spaced-0.8b/releases/download/")
    assert spaced.filename == "spaced-0.8b-facts.gguf"
    assert spaced.bytes == 684941472
    assert spaced.sha256 == "ee66ef022d45cd685aa962c6b4912651b309526df01f72fcc927dd0c99b36b30"
    # The Q4_K_M asset stays as the Ollama import's ingredient, not a BRAINS rung.
    assert smallbrain.SPACED_BRAIN not in BRAINS


def test_default_is_spaced_and_the_ladder_still_holds_the_big_rungs() -> None:
    assert DEFAULT_BRAIN is smallbrain.SPACED_FACTS_BRAIN
    # The suggestion ladder (crhy/voxa#130) keeps the hardware-ranked GGUF rungs.
    assert smallbrain.SMALL_BRAIN in SUGGESTION_BRAINS
    assert smallbrain.LIGHTEST_BRAIN in SUGGESTION_BRAINS
    assert len(SUGGESTION_BRAINS) == 5


def test_spaced_parameters_are_the_vendored_modelfiles() -> None:
    # Task vdict0: the Ollama create receives these, and the llama.cpp server is
    # started with the same figures, so both backends sample identically.
    assert smallbrain.spaced_parameters() == {
        "num_ctx": 8192,
        "num_predict": 160,
        "temperature": 0.2,
        "top_p": 0.9,
    }


def test_direct_url_wins_over_the_hugging_face_url() -> None:
    hf = ModelFile("x", "o/r", "a" * 40, "x.gguf", 1, "0" * 64)
    assert hf.url == "https://huggingface.co/o/r/resolve/" + "a" * 40 + "/x.gguf"
    direct = ModelFile("x", "o/r", "rev", "x.gguf", 1, "0" * 64, "https://example.test/x.gguf")
    assert direct.url == "https://example.test/x.gguf"


class FakeResponse:
    def __init__(self, data: bytes):
        self._buf = data

    def read(self, n: int) -> bytes:
        chunk, self._buf = self._buf[:n], self._buf[n:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, data: bytes):
        self._data = data

    def __call__(self, request, *, timeout):
        return FakeResponse(self._data)


def test_spaced_download_with_a_bad_hash_is_rejected(tmp_path) -> None:
    data = b"a real-ish gguf body"
    tampered = ModelFile(
        "Spaced 0.8b",
        "crhy/spaced-0.8b",
        "v12.26",
        "spaced-0.8b-12.26-Q4_K_M.gguf",
        len(data),
        "0" * 64,  # pinned digest that the body will not match
        SPACED_URL,
    )
    with pytest.raises(DownloadError):
        download(tampered, lambda *a: None, threading.Event(), tmp_path, FakeOpener(data))
    assert not (tmp_path / tampered.filename).exists()
    assert not (tmp_path / (tampered.filename + ".part")).exists()


def test_spaced_download_ok_when_hash_matches(tmp_path) -> None:
    data = b"a real-ish gguf body"
    model = ModelFile(
        "Spaced 0.8b",
        "crhy/spaced-0.8b",
        "v12.26",
        "spaced-0.8b-12.26-Q4_K_M.gguf",
        len(data),
        hashlib.sha256(data).hexdigest(),
        SPACED_URL,
    )
    path = download(model, lambda *a: None, threading.Event(), tmp_path, FakeOpener(data))
    assert path.read_bytes() == data


def test_migration_rule_old_default_becomes_spaced_explicit_picks_kept() -> None:
    small = str(path_for(smallbrain.SMALL_BRAIN))
    spaced = str(path_for(smallbrain.SPACED_FACTS_BRAIN))
    lightest = str(path_for(smallbrain.LIGHTEST_BRAIN))
    assert is_old_default_small(small) is True
    assert migrated_default(small) == spaced
    for explicit in (lightest, "", spaced):
        assert is_old_default_small(explicit) is False
        assert migrated_default(explicit) == explicit


def test_welcome_falls_back_to_small_when_spaced_download_fails(monkeypatch, tmp_path) -> None:
    """A 404/network failure on the default brain downloads SMALL_BRAIN, no question asked."""
    import voxa.hearing_mixin as hm
    import voxa.window as w

    saved: list[str] = []

    def fake_download(model, *, on_progress, cancel, directory=None):
        if model is smallbrain.DEFAULT_BRAIN:
            raise DownloadError("404 Not Found")
        dest = tmp_path / model.filename
        dest.write_bytes(b"small brain")
        return dest

    monkeypatch.setattr(w.smallbrain, "download", fake_download)
    # The download runs from HearingMixin, which resolves idle in its own
    # namespace: the synchronous stand-in has to replace that binding.
    monkeypatch.setattr(hm, "idle", lambda fn, *a, **k: fn(*a, **k))

    settings = Settings()
    ns = type(
        "NS",
        (),
        {
            "settings": settings,
            "config_store": type("C", (), {"save": lambda _self, s: saved.append(s.llamacpp_model)})(),
            "_welcome_downloading": False,
            "_welcome_cancel": None,
            "_set_status": lambda _self, *a, **k: None,
            "_on_brain_download": lambda _self, *a: None,
            "_setup_done": lambda _self: None,
            "_toast": lambda _self, *a: None,
            "_restart_ai_server_async": lambda _self: None,
            "_refresh_conversation_system_prompt": lambda _self: None,
        },
    )()

    w.MainWindow._download_small_brain(ns)
    for _ in range(200):
        if not ns._welcome_downloading:
            break
        import time

        time.sleep(0.01)

    assert settings.llamacpp_model.endswith(smallbrain.SMALL_BRAIN.filename)
    assert not settings.llamacpp_model.endswith(smallbrain.SPACED_BRAIN.filename)
    assert saved == [settings.llamacpp_model]


def test_welcome_cancel_of_spaced_download_does_not_fall_back(monkeypatch) -> None:
    """A cancel (not a failure) stops the welcome download; it is not a 404."""
    import voxa.hearing_mixin as hm
    import voxa.window as w

    def fake_download(model, *, on_progress, cancel, directory=None):
        raise DownloadCancelled()

    monkeypatch.setattr(w.smallbrain, "download", fake_download)
    # The download runs from HearingMixin, which resolves idle in its own
    # namespace: the synchronous stand-in has to replace that binding.
    monkeypatch.setattr(hm, "idle", lambda fn, *a, **k: fn(*a, **k))

    settings = Settings()
    ns = type(
        "NS",
        (),
        {
            "settings": settings,
            "config_store": type("C", (), {"save": lambda _self, s: None})(),
            "_welcome_downloading": False,
            "_welcome_cancel": None,
            "_set_status": lambda _self, *a, **k: None,
            "_on_brain_download": lambda _self, *a: None,
            "_setup_done": lambda _self: None,
            "_toast": lambda _self, *a: None,
            "_restart_ai_server_async": lambda _self: None,
            "_refresh_conversation_system_prompt": lambda _self: None,
        },
    )()
    w.MainWindow._download_small_brain(ns)
    for _ in range(200):
        if not ns._welcome_downloading:
            break
        import time

        time.sleep(0.01)
    assert settings.llamacpp_model == ""


def test_real_download_and_sha_check_via_tools_script(tmp_path) -> None:
    """One real download of the release asset into .build/, re-verified byte-for-byte,
    then deleted (task vd01 step 5)."""
    checkout = Path(__file__).resolve().parent.parent
    dest = checkout / ".build" / "spaced_dl"
    result = subprocess.run(
        [sys.executable, "tools/fetch_spaced_brain.py", str(dest)],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK spaced-0.8b-12.26-Q4_K_M.gguf" in result.stdout
    # The script removes the big file after checking it.
    assert not (dest / smallbrain.SPACED_BRAIN.filename).exists()
