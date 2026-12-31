"""Issue #144 (task vrel21): Spaced 0.8b leads the GGUF suggestions, and a
CPU-only machine is sized against its RAM share on both backends.

The Ollama paths already had this shape (vfix11/#152: default_brain_first leads,
no_gpu_suggestions scales with the RAM share); the llama.cpp path is brought to
the same shape here. The pure GGUF layer (smallbrain.brain_recommendations) is
tested without a window, and the picker wiring through
PreferencesMixin._pick_suggestions for both backends.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from voxa import smallbrain
from voxa.hardware import (
    CPU_MODEL_CEILING_SHARE,
    DEFAULT_SUGGESTED_MODEL,
    MODEL_CATALOG,
    ModelSuggestion,
    no_gpu_suggestions,
)

pytest.importorskip("gi")
from voxa.preferences_mixin import PreferencesMixin  # noqa: E402

_CPU_SOURCE = "system RAM — no GPU detected"


class _Picker(PreferencesMixin):
    """The recommendation call site, with only the backend setting it reads."""

    def __init__(self, backend: str = "llamacpp") -> None:
        self.settings = SimpleNamespace(ai_backend=backend)


# --- the pure GGUF layer ------------------------------------------------------


def test_the_default_brain_leads_on_a_machine_with_a_ram_share() -> None:
    picked = smallbrain.brain_recommendations(8.0, ceiling_gb=8.0 * CPU_MODEL_CEILING_SHARE)
    assert picked[0] is smallbrain.DEFAULT_BRAIN
    assert sum(model is smallbrain.DEFAULT_BRAIN for model in picked) == 1


def test_a_machine_with_a_ceiling_is_never_offered_more_than_its_share() -> None:
    ceiling = 4.0 * CPU_MODEL_CEILING_SHARE
    picked = smallbrain.brain_recommendations(4.0, ceiling_gb=ceiling)
    assert all(smallbrain.approx_gb(model) <= ceiling for model in picked)


def test_a_gpu_machine_leads_with_the_default_brain_too() -> None:
    picked = smallbrain.brain_recommendations(16.0)
    assert picked[0] is smallbrain.DEFAULT_BRAIN


def test_the_default_is_sized_against_the_machine_like_every_other_rung() -> None:
    # A quarter of 2.5 GB is under the 0.64 GB default brain: it is not promised,
    # and the smallest rungs that do fit stand in (issue #152's rule on this path).
    picked = smallbrain.brain_recommendations(2.5, ceiling_gb=2.5 * CPU_MODEL_CEILING_SHARE)
    assert smallbrain.SPACED_BRAIN not in picked
    assert picked == [smallbrain.SMALL_BRAIN, smallbrain.LIGHTEST_BRAIN]


def test_a_machine_too_small_for_any_share_still_gets_the_lightest_brain() -> None:
    assert smallbrain.brain_recommendations(1.0, ceiling_gb=0.25) == [smallbrain.LIGHTEST_BRAIN]
    assert smallbrain.brain_recommendations(0.0) == [smallbrain.LIGHTEST_BRAIN]


def test_the_llamacpp_recommendations_are_never_ollama_tags() -> None:
    for ceiling in (None, 0.5, 2.0):
        for model in smallbrain.brain_recommendations(8.0, ceiling_gb=ceiling):
            assert isinstance(model, smallbrain.ModelFile)
            assert model in smallbrain.BRAINS
            assert ":" not in model.label
            assert model.filename.endswith(".gguf")


# --- the picker wiring --------------------------------------------------------


def test_a_cpu_only_machine_is_offered_the_spaced_brain_first() -> None:
    """Issue #144: no card reported, and the default brain still leads."""
    picked = _Picker()._pick_suggestions(8.0, _CPU_SOURCE, MODEL_CATALOG, 0.0)
    assert picked[0] is smallbrain.DEFAULT_BRAIN


def test_a_tiny_ram_machine_is_never_offered_an_oversized_brain() -> None:
    """Issue #144: a CPU-only machine is sized against its RAM share, not all
    of it - the old path offered the 2.55 GB and 5.29 GB brains on 8 GB of RAM."""
    ceiling = 4.0 * CPU_MODEL_CEILING_SHARE
    picked = _Picker()._pick_suggestions(4.0, _CPU_SOURCE, MODEL_CATALOG, 0.0)
    assert all(smallbrain.approx_gb(model) <= ceiling for model in picked)
    assert smallbrain.LARGE_BRAIN not in picked
    assert smallbrain.LARGEST_BRAIN not in picked


def test_a_cpu_only_machine_is_not_offered_the_largest_brains() -> None:
    picked = _Picker()._pick_suggestions(8.0, _CPU_SOURCE, MODEL_CATALOG, 0.0)
    assert smallbrain.LARGEST_BRAIN not in picked
    assert smallbrain.LARGE_BRAIN not in picked


def test_both_backends_lead_with_the_default_brain_on_a_cpu_only_machine() -> None:
    gguf = _Picker("llamacpp")._pick_suggestions(8.0, _CPU_SOURCE, MODEL_CATALOG, 0.0)
    ollama = _Picker("ollama")._pick_suggestions(8.0, _CPU_SOURCE, MODEL_CATALOG, 0.0)
    assert gguf[0] is smallbrain.DEFAULT_BRAIN
    assert ollama[0].name == DEFAULT_SUGGESTED_MODEL


def test_the_gpu_path_still_leads_with_the_default_brain_on_llamacpp() -> None:
    picked = _Picker()._pick_suggestions(16.0, "GPU VRAM", MODEL_CATALOG, 0.0)
    assert picked[0] is smallbrain.DEFAULT_BRAIN
    assert sum(model is smallbrain.DEFAULT_BRAIN for model in picked) == 1


def test_custom_catalog_with_nothing_fitting_is_an_honest_empty_state() -> None:
    """Task vrel21: a custom ladder that holds nothing this machine can carry
    gets no fabricated stand-in - the honest empty state beats promising a
    model the machine can never run. The built-in ladder keeps its smallest-rung
    stand-in (#152), pinned in tests/test_vfix11_models.py."""
    catalog = (
        ModelSuggestion("qwen2.5:32b", 20.0, "big"),
        ModelSuggestion("qwen3.5:35b", 22.3, "bigger"),
    )
    assert no_gpu_suggestions(catalog, ram_gb=1.0) == []
    picked = _Picker("ollama")._pick_suggestions(1.0, _CPU_SOURCE, catalog, 0.0)
    assert picked == []