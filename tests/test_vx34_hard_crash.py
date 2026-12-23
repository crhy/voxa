"""Regression test for vx34: a failed whisper CUDA load must not leak the candidate.

The 2026-12-08 crash was an uncaught C++ std::runtime_error from ctranslate2
("CUDA failed with error out of memory") whose destructor threw during a later
GC and aborted the process (std::terminate). The CUDA model is constructed
(already holding CUDA memory), then the inference probe raises OOM; the fix
deletes the failed candidate immediately in the except block, so its destructor
runs at a safe point instead of whenever GC next collects it.

faster_whisper is not installed in the test environment, so a fake module is
injected before voxa.transcription._load does its ``from faster_whisper import
WhisperModel``. The fake records the order of events: with the fix the failed
CUDA model is destroyed (``del candidate``) before the CPU model is constructed;
without it the CPU model is constructed first and the CUDA model is only
collected afterwards.
"""

from __future__ import annotations

import sys
import time
import types
from unittest.mock import MagicMock, patch

from voxa.transcription import WhisperService


def _install_fake_faster_whisper(events: list[str]):
    module = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, model_name, device="cpu", compute_type="default", **kwargs):
            self.device = device
            self.name = model_name
            events.append(f"construct:{device}")

        def __del__(self):
            events.append(f"destroy:{self.device}")

        def transcribe(self, *args, **kwargs):
            return (iter([]), MagicMock())

    module.WhisperModel = WhisperModel
    sys.modules["faster_whisper"] = module
    return module


def _probe_raises(self, model):
    """Stand-in for the inference probe: the CUDA model is built, then this OOMs.

    ``del model`` drops the probe frame's reference before raising, so the only
    thing keeping the failed CUDA model alive is ``candidate`` in the load frame -
    which is exactly what ``del candidate`` in the fix releases.
    """
    exc = RuntimeError("CUDA failed with error out of memory")
    del model
    raise exc


def test_failed_cuda_candidate_is_deleted_before_the_cpu_load():
    """The failed CUDA model is destroyed (del candidate) before the CPU model is built."""
    events: list[str] = []
    _install_fake_faster_whisper(events)

    svc = WhisperService()
    ready: list[tuple[str, str]] = []
    errors: list[str] = []
    card_usage = types.SimpleNamespace(memory_total_gb=16.0, used_vram_gb=0.0)
    with patch("voxa.transcription._cuda_compute_usable", return_value=True), \
         patch("voxa.transcription._gpu_has_room", return_value=True), \
         patch("voxa.transcription._auto_cuda_card", return_value=(1, card_usage)), \
         patch("voxa.transcription._chosen_cuda_card", return_value=((1, card_usage), "")), \
         patch.object(WhisperService, "_probe_inference", new=_probe_raises):
        svc.load_async(
            "turbo",
            lambda name, backend, note="": ready.append((name, backend)),
            lambda err: errors.append(err),
            gpu_device="nvidia:1",
        )

    for _ in range(50):
        if ready or errors:
            break
        time.sleep(0.1)

    assert errors == [], f"should fall back to CPU, not error: {errors}"
    assert len(ready) == 1
    name, backend = ready[0]
    assert name == "turbo"
    assert backend.startswith("cpu"), f"should fall back to CPU, got: {backend}"

    # The CUDA candidate must be destroyed before the CPU model is constructed:
    # with the fix ``del candidate`` runs in the except block, so destroy:cuda
    # precedes construct:cpu. Without the fix the CPU model is constructed
    # first and the CUDA model is only collected afterwards.
    assert "destroy:cuda" in events, f"CUDA candidate was never destroyed: {events}"
    cuda_destroy = events.index("destroy:cuda")
    cpu_construct = events.index("construct:cpu")
    assert cuda_destroy < cpu_construct, (
        f"failed CUDA candidate destroyed too late (GC, not del candidate): {events}"
    )


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])