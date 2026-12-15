"""Issue #144: the small brain is the default suggestion, and the CPU fallback says why."""

from __future__ import annotations

import pytest

from voxa.hardware import (
    CPU_MODEL_CEILING_SHARE,
    DEFAULT_SUGGESTED_MODEL,
    MODEL_CATALOG,
    SMALL_BRAIN_NAMES,
    ModelSuggestion,
    default_brain_first,
    no_gpu_suggestions,
)

pytest.importorskip("gi")
from voxa.ui.model_selector import (  # noqa: E402
    CPU_FALLBACK_EXPLANATION,
    GPU_CPU_FULL_LABEL,
    gpu_status_detail,
)


def test_the_default_brain_is_in_the_catalog_and_named() -> None:
    assert DEFAULT_SUGGESTED_MODEL == "spaced:0.8b"
    names = {model.name for model in MODEL_CATALOG}
    assert DEFAULT_SUGGESTED_MODEL in names
    assert SMALL_BRAIN_NAMES[0] == DEFAULT_SUGGESTED_MODEL


def test_no_gpu_without_ram_returns_the_tiny_ladder_in_order() -> None:
    suggestions = no_gpu_suggestions()
    assert [model.name for model in suggestions] == list(SMALL_BRAIN_NAMES)


def test_no_gpu_with_ram_scales_and_leads_with_the_default() -> None:
    ceiling = 8.0 * CPU_MODEL_CEILING_SHARE
    suggestions = no_gpu_suggestions(ram_gb=8.0)
    assert suggestions[0].name == DEFAULT_SUGGESTED_MODEL
    assert all(model.approx_gb <= ceiling for model in suggestions)
    assert [model.name for model in suggestions].count(DEFAULT_SUGGESTED_MODEL) == 1
    rest = [model.approx_gb for model in suggestions[1:]]
    assert rest == sorted(rest, reverse=True)


def test_default_brain_first_reorders_without_duplicating() -> None:
    other = [MODEL_CATALOG[0], MODEL_CATALOG[4]]
    reordered = default_brain_first(other)
    assert reordered[0].name == DEFAULT_SUGGESTED_MODEL
    assert len(reordered) == len(other) + 1
    assert [m.name for m in reordered].count(DEFAULT_SUGGESTED_MODEL) == 1


def test_default_brain_first_inserts_when_the_list_lacks_it() -> None:
    small = ModelSuggestion("qwen3.5:4b", 3.2, "x")
    big = ModelSuggestion("qwen2.5:7b", 4.7, "x")
    reordered = default_brain_first([small, big])
    assert [m.name for m in reordered] == [DEFAULT_SUGGESTED_MODEL, "qwen3.5:4b", "qwen2.5:7b"]


def test_cpu_full_detail_is_unchanged_and_now_explained() -> None:
    # The display string is pinned; the fix lives in the tooltip, not the label.
    assert gpu_status_detail("auto", (0, 1), gpus_full=True) == GPU_CPU_FULL_LABEL == "CPU (GPUs full)"
    assert "processor" in CPU_FALLBACK_EXPLANATION
    assert "smaller model" in CPU_FALLBACK_EXPLANATION