"""Install Voxa's default brain on the Ollama backend (task vdict0, issue #186).

The owner decision of 2026-12-19 makes Spaced 0.8b-facts THE default for every
new install. On Ollama the model is created locally, not pulled: the pinned
Q4_K_M GGUF of the crhy/spaced-0.8b v12.26 release — sha256-verified by
smallbrain.download — is imported with the vendored Modelfile's SYSTEM prompt
and sampling parameters, so the weights and prompt are identical to the
llama.cpp backend's and no third-party registry is trusted.

The registry is the documented fallback, used only when that GGUF import is
impossible: the release asset can't be fetched, or this Ollama build refuses
the import. Then Voxa pulls the published elated_rhodes/spaced:0.8b-facts
(registry.ollama.ai serves its manifest, verified 2026-12-19; digest
ac4934016d10 — the same weights and the same facts prompt) and copies it to
the canonical name, so the configured default brain exists under
spaced:0.8b-facts whichever source installed it.

An Ollama older than MIN_OLLAMA_VERSION can never load the Qwen3.5 GGUF (the
laptop's 0.24.0 fails with "qwen3next: layer 24 missing attn_qkv/attn_gate
projections"; 0.32.13 is known good), and the registry copy is the same
architecture, so the install stops there with OllamaTooOldError and the caller
offers the Ollama update (#185) rather than leaving a default brain that can
never load.
"""

from __future__ import annotations

import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import smallbrain
from .ollama import MIN_OLLAMA_VERSION, OllamaClient, OllamaError, version_at_least

# The published registry copy of the default brain: the fallback source when
# the pinned GGUF import is impossible (module docstring). Its weights are the
# same Q4_K_M asset and its SYSTEM the same facts prompt.
REGISTRY_FALLBACK_MODEL = "elated_rhodes/spaced:0.8b-facts"


class OllamaTooOldError(Exception):
    """The running Ollama is older than MIN_OLLAMA_VERSION and can never load
    the default brain. The caller offers the Ollama update (#185/#186) and must
    not leave this as the configured default brain."""


def _no_progress(status: str, completed: int, total: int) -> None:
    """The sink for an install with no UI attached."""


def install_default_brain(
    client: OllamaClient,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
    directory: Path | None = None,
    opener=urllib.request.urlopen,
) -> str:
    """Create ``spaced:0.8b-facts`` in Ollama and return its name.

    ``on_progress`` receives ``(status, completed_bytes, total_bytes)``: the
    download phase reports ``"downloading"``, the import and the fallback pull
    forward Ollama's own status lines, so one progress line covers the whole
    install. Cancellation follows the repo's convention — a cancelled download
    raises smallbrain.DownloadCancelled, a cancelled import or pull simply stops
    and the caller tells it from a finished one via ``cancel_event`` — and
    leaves no half-installed model: Ollama writes the manifest last and the
    blobs it already holds are content-addressed and reusable.
    """
    if cancel_event is None:
        cancel_event = threading.Event()
    if on_progress is None:
        on_progress = _no_progress
    if cancel_event.is_set():
        raise smallbrain.DownloadCancelled()

    version = client.version()
    if not version_at_least(version):
        found = version or "no version reported"
        raise OllamaTooOldError(
            f"Voxa's brain needs Ollama {MIN_OLLAMA_VERSION} or newer; found {found}. "
            "Please update Ollama and install the brain again."
        )

    try:
        gguf = smallbrain.download(
            smallbrain.SPACED_BRAIN,
            on_progress=lambda done, total: on_progress("downloading", done, total),
            cancel=cancel_event,
            directory=directory,
            opener=opener,
        )
    except smallbrain.DownloadError:
        # The pinned release asset can't be fetched; the registry holds the
        # same weights, so that is the only remaining source (docstring above).
        return _install_from_registry(client, cancel_event=cancel_event, on_progress=on_progress)

    try:
        client.create_model(
            smallbrain.DEFAULT_OLLAMA_MODEL,
            gguf_path=gguf,
            system=smallbrain.spaced_prompt(),
            parameters=smallbrain.spaced_parameters(),
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
    except OllamaError:
        # This Ollama build refuses the local import; try the published model.
        return _install_from_registry(client, cancel_event=cancel_event, on_progress=on_progress)
    return smallbrain.DEFAULT_OLLAMA_MODEL


def _install_from_registry(
    client: OllamaClient,
    *,
    cancel_event: threading.Event,
    on_progress: Callable[[str, int, int], None],
) -> str:
    """The documented fallback: pull the published model, then give it the
    canonical name so the configured default brain exists under that name."""
    client.pull_model(
        REGISTRY_FALLBACK_MODEL,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )
    client.copy_model(REGISTRY_FALLBACK_MODEL, smallbrain.DEFAULT_OLLAMA_MODEL)
    return smallbrain.DEFAULT_OLLAMA_MODEL