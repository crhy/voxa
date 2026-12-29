"""The default brain's Ollama install (task vdict0, #186): the pinned GGUF is
imported with the vendored Modelfile's SYSTEM prompt and parameters, an old
Ollama gets the update offer and no broken default, cancellation leaves no
half model, and an impossible GGUF import falls back to the registry copy."""

from __future__ import annotations

import threading
import urllib.error
from pathlib import Path

import pytest
from test_smallbrain import FakeOpener, make_model

from voxa.braininstall import REGISTRY_FALLBACK_MODEL, OllamaTooOldError, install_default_brain
from voxa.ollama import OllamaError
from voxa.smallbrain import (
    DEFAULT_OLLAMA_MODEL,
    DownloadCancelled,
    spaced_parameters,
    spaced_prompt,
)


class FakeOllama:
    """Records what the installer asks Ollama to do; no server involved."""

    def __init__(self, version: str = "0.32.13"):
        self._version = version
        self.created: list[dict] = []
        self.pulled: list[str] = []
        self.copied: list[tuple[str, str]] = []

    def version(self) -> str:
        return self._version

    def create_model(self, model, *, gguf_path, system, parameters, cancel_event, on_progress):
        self.created.append(
            {"model": model, "gguf_path": Path(gguf_path), "system": system, "parameters": parameters}
        )

    def pull_model(self, model, *, cancel_event, on_progress):
        self.pulled.append(model)

    def copy_model(self, source, destination):
        self.copied.append((source, destination))


def tiny_brain(monkeypatch, payload: bytes, sha: str | None = None):
    """Swap the pinned Q4_K_M asset for a tiny one so the real download runs."""
    brain = make_model(payload, sha)
    monkeypatch.setattr("voxa.smallbrain.SPACED_BRAIN", brain)
    return brain


def test_install_creates_the_default_brain_with_the_vendored_system_prompt(tmp_path, monkeypatch):
    payload = b"GGUF" * 512
    tiny_brain(monkeypatch, payload)
    client = FakeOllama()
    events: list[tuple] = []

    name = install_default_brain(
        client,
        directory=tmp_path,
        opener=FakeOpener(payload),
        on_progress=lambda status, completed, total: events.append((status, completed, total)),
    )

    assert name == DEFAULT_OLLAMA_MODEL == "spaced:0.8b-facts"
    assert ("downloading", len(payload), len(payload)) in events
    assert len(client.created) == 1
    call = client.created[0]
    assert call["model"] == "spaced:0.8b-facts"
    # The vendored Modelfile's SYSTEM and parameters are what the create gets.
    assert call["system"] == spaced_prompt()
    assert call["parameters"] == spaced_parameters()
    # The import ran on the sha256-verified download of the pinned asset.
    assert call["gguf_path"].read_bytes() == payload
    assert client.pulled == [] and client.copied == []


def test_old_ollama_gets_the_update_offer_and_no_broken_default(monkeypatch):
    tiny_brain(monkeypatch, b"GGUF" * 8)
    client = FakeOllama(version="0.24.0")

    with pytest.raises(OllamaTooOldError) as excinfo:
        install_default_brain(client, opener=FakeOpener(b"GGUF" * 8))

    message = str(excinfo.value)
    assert "0.32.0" in message and "0.24.0" in message
    assert client.created == [] and client.pulled == [] and client.copied == []


def test_cancel_before_install_leaves_no_half_model():
    client = FakeOllama()
    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(DownloadCancelled):
        install_default_brain(client, cancel_event=cancel_event)

    assert client.created == [] and client.pulled == [] and client.copied == []


def test_unfetchable_gguf_falls_back_to_the_registry_copy(tmp_path, monkeypatch):
    tiny_brain(monkeypatch, b"GGUF" * 8)
    client = FakeOllama()

    def failing_opener(request, *, timeout):
        raise urllib.error.URLError("no route to the release")

    name = install_default_brain(client, directory=tmp_path, opener=failing_opener)

    assert name == DEFAULT_OLLAMA_MODEL
    assert client.pulled == [REGISTRY_FALLBACK_MODEL]
    assert client.copied == [(REGISTRY_FALLBACK_MODEL, DEFAULT_OLLAMA_MODEL)]
    assert client.created == []


def test_ollama_that_refuses_the_import_falls_back_to_the_registry_copy(tmp_path, monkeypatch):
    payload = b"GGUF" * 8
    tiny_brain(monkeypatch, payload)
    client = FakeOllama()

    def refusing_create(model, **kwargs):
        raise OllamaError("qwen3next: layer 24 missing attn_qkv/attn_gate projections")

    client.create_model = refusing_create
    name = install_default_brain(client, directory=tmp_path, opener=FakeOpener(payload))

    assert name == DEFAULT_OLLAMA_MODEL
    assert client.pulled == [REGISTRY_FALLBACK_MODEL]
    assert client.copied == [(REGISTRY_FALLBACK_MODEL, DEFAULT_OLLAMA_MODEL)]


def test_damaged_download_is_rejected_and_falls_back(tmp_path, monkeypatch):
    payload = b"GGUF" * 8
    # The served bytes are fine; the pin says they must hash to something else.
    tiny_brain(monkeypatch, payload, sha="0" * 64)
    client = FakeOllama()

    name = install_default_brain(client, directory=tmp_path, opener=FakeOpener(payload))

    assert name == DEFAULT_OLLAMA_MODEL
    assert client.created == []
    assert client.pulled == [REGISTRY_FALLBACK_MODEL]
    assert not (tmp_path / "tiny.gguf").exists() and not (tmp_path / "tiny.gguf.part").exists()