"""Issue #144: the small brain is the default suggestion, and the CPU fallback says why."""

from __future__ import annotations

from types import SimpleNamespace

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
from voxa.preferences_mixin import PreferencesMixin  # noqa: E402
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


def test_the_default_is_only_added_from_the_ladder_it_was_sized_against() -> None:
    """Issue #152: a filtered catalog stays filtered.

    The global catalog is not the ladder this machine was sized against, so a
    discovery-filtered list that does not offer the default must not gain it.
    """
    ladder = (ModelSuggestion("qwen2.5:0.5b", 0.4, "x"), ModelSuggestion("gemma3:1b", 0.8, "x"))
    reordered = default_brain_first(list(ladder), catalog=ladder, available_gb=64.0)
    assert [m.name for m in reordered] == ["qwen2.5:0.5b", "gemma3:1b"]


def test_the_default_is_not_added_to_a_machine_that_cannot_carry_it() -> None:
    """Issue #152: the sizing already excluded it, so it is not promised anyway."""
    small = ModelSuggestion("qwen2.5:0.5b", 0.4, "x")
    reordered = default_brain_first([small], catalog=MODEL_CATALOG, available_gb=1.0)
    assert [m.name for m in reordered] == ["qwen2.5:0.5b"]


class _Picker(PreferencesMixin):
    """The recommendation call site, with only the backend setting it reads."""

    def __init__(self, backend: str = "ollama") -> None:
        self.settings = SimpleNamespace(ai_backend=backend)


def test_a_roomy_machine_is_still_offered_the_default_first() -> None:
    """Issue #144 preserved: 8 GB of VRAM fits several models, the default still leads."""
    picked = _Picker()._pick_suggestions(8.0, "GPU VRAM", MODEL_CATALOG, 0.0)
    assert picked[0].name == DEFAULT_SUGGESTED_MODEL
    assert [m.name for m in picked].count(DEFAULT_SUGGESTED_MODEL) == 1


def test_a_tiny_machine_is_not_offered_the_default_brain() -> None:
    """Issue #152: a quarter of 1 GB is under even the smallest brain."""
    picked = _Picker()._pick_suggestions(1.0, "system RAM — no GPU detected", MODEL_CATALOG, 0.0)
    assert DEFAULT_SUGGESTED_MODEL not in [m.name for m in picked]
    # The picker is never empty: the smallest rung stands in, and it is not the default.
    assert [m.name for m in picked] == [MODEL_CATALOG[0].name]


def test_a_custom_ladder_is_offered_only_from_that_ladder() -> None:
    """Issue #152: the discovered ladder decides what may be offered, not the global one."""
    ladder = (ModelSuggestion("qwen2.5:0.5b", 0.4, "x"), ModelSuggestion("gemma3:1b", 0.8, "x"))
    for source, roomy in (("GPU VRAM", 64.0), ("system RAM — no GPU detected", 64.0)):
        picked = _Picker()._pick_suggestions(roomy, source, ladder, 0.0)
        assert DEFAULT_SUGGESTED_MODEL not in [m.name for m in picked]


def test_a_gpu_too_small_for_the_default_still_gets_the_smallest_rung() -> None:
    """Issue #152: nothing fits, so the documented smallest rung stands in - not the default."""
    picked = _Picker()._pick_suggestions(0.5, "GPU VRAM", MODEL_CATALOG, 0.0)
    assert DEFAULT_SUGGESTED_MODEL not in [m.name for m in picked]
    assert [m.name for m in picked] == [MODEL_CATALOG[0].name]


def test_cpu_full_detail_is_unchanged_and_now_explained() -> None:
    # The display string is pinned; the fix lives in the tooltip, not the label.
    assert gpu_status_detail("auto", (0, 1), gpus_full=True) == GPU_CPU_FULL_LABEL == "CPU (GPUs full)"
    assert "processor" in CPU_FALLBACK_EXPLANATION
    assert "smaller model" in CPU_FALLBACK_EXPLANATION