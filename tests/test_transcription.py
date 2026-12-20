from __future__ import annotations

import sys
import threading
import types

import pytest

from voxa.transcription import (
    TranscriptionError,
    WhisperService,
    _cuda_compute_usable,
    dictation_prompt,
)


class FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeWhisperModel:
    def __init__(self, model_name: str, **_kwargs) -> None:
        if model_name == "broken-model":
            raise RuntimeError("model weights missing")
        self.model_name = model_name

    def transcribe(self, _audio, **_kwargs):
        return [FakeSegment(f"transcribed by {self.model_name}")], None


def install_fake_whisper(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_DEVICE", "cpu")
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel),
    )


def test_failed_load_keeps_previous_model_usable(monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    service = WhisperService()

    ready = threading.Event()
    ready2 = threading.Event()
    errors: list[str] = []

    service.load_async(
        "base",
        on_ready=lambda _name, _backend: ready.set(),
        on_error=errors.append,
    )
    assert ready.wait(5)
    assert service.ready
    assert service.model_name == "base"

    service.load_async(
        "broken-model",
        on_ready=lambda _name, _backend: ready2.set(),
        on_error=errors.append,
    )
    assert not ready2.wait(1)
    assert errors
    assert service.ready
    assert service.model_name == "base"
    assert service.transcribe(b"\x00\x00\x00\x00") == "transcribed by base"


def test_successful_load_swaps_in_new_model(monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    service = WhisperService()

    ready = threading.Event()
    service.load_async(
        "small",
        on_ready=lambda _name, _backend: ready.set(),
        on_error=lambda _error: None,
    )
    assert ready.wait(5)
    assert service.model_name == "small"
    assert service.transcribe(b"\x00\x00\x00\x00") == "transcribed by small"


def test_transcribe_before_any_load_raises(monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    with pytest.raises(TranscriptionError):
        WhisperService().transcribe(b"\x00\x00\x00\x00")


def test_transcribe_stashes_segment_confidence_for_the_barge_guard(monkeypatch) -> None:
    """Issue #72, task v11d (Claude's 18:35 note): the hallucination guard was fed no
    confidence at all. The service keeps the LAST pass's own segment figures - max
    no_speech_prob, mean avg_logprob, max compression_ratio - so the words the barge-in
    judge reads arrive with the bar Whisper gave those very words."""

    class ConfSegment(FakeSegment):
        def __init__(self, text: str, nsp: float, avg: float, ratio: float) -> None:
            super().__init__(text)
            self.no_speech_prob = nsp
            self.avg_logprob = avg
            self.compression_ratio = ratio

    class ConfModel:
        def __init__(self, _model_name: str, **_kwargs) -> None:
            pass

        def transcribe(self, _audio, **_kwargs):
            return [ConfSegment("the link is in the description.", 0.04, -1.7, 2.9),
                    ConfSegment("second bit", 0.02, -0.5, 1.2)], None

    monkeypatch.setenv("VOXA_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=ConfModel))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("base", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    service.transcribe(b"\x00\x00\x00\x00" * 16)
    stats = service.last_stats
    assert stats is not None
    assert stats["no_speech_prob"] == pytest.approx(0.04)
    assert stats["avg_logprob"] == pytest.approx((-1.7 + -0.5) / 2.0)
    assert stats["compression_ratio"] == pytest.approx(2.9)

    # A service (or fake) whose segments report nothing leaves the figures None rather than
    # crashing the pass that produced the words.
    install_fake_whisper(monkeypatch)
    plain = WhisperService()
    ready2 = threading.Event()
    plain.load_async("base", lambda *_a: ready2.set(), lambda _e: None)
    assert ready2.wait(5)
    plain.transcribe(b"\x00\x00\x00\x00" * 16)
    assert plain.last_stats is not None
    assert plain.last_stats["no_speech_prob"] is None


def test_cuda_force_env_var_prefers_new_name_with_legacy_fallback(monkeypatch) -> None:
    monkeypatch.delenv("VOXA_FORCE_CUDA", raising=False)
    monkeypatch.delenv("VOICE2TEXT_FORCE_CUDA", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    assert _cuda_compute_usable()
    monkeypatch.delenv("VOXA_FORCE_CUDA")
    monkeypatch.setenv("VOICE2TEXT_FORCE_CUDA", "1")
    assert _cuda_compute_usable()


def test_whisper_skips_the_gpu_when_it_is_nearly_full() -> None:
    from voxa.hardware import GpuUsage
    from voxa.transcription import MIN_FREE_VRAM_GB, _gpu_has_room

    assert _gpu_has_room(GpuUsage(10.0, 15.3, 16.0)) is False
    # A hair above the minimum, not exactly it: 16.0 - (16.0 - MIN) lands one
    # ulp below MIN in binary floating point (task vx33, measured 2.35 GB).
    assert _gpu_has_room(GpuUsage(10.0, 16.0 - MIN_FREE_VRAM_GB - 0.01, 16.0)) is True
    assert _gpu_has_room(GpuUsage(0.0, 2.0, 16.0)) is True


def test_transcribe_biases_whisper_towards_the_wake_word(monkeypatch) -> None:
    """Issue #72, task v11e: the wake hint carries "Voxa" as initial_prompt, and the
    wake word is also passed as hotwords, so a quiet far mic is heard as "Voxa" rather
    than the model dropping her name and the wake gate abstaining."""

    class PromptModel:
        def __init__(self, _name: str, **_kw) -> None:
            self.kwargs: dict = {}

        def transcribe(self, _audio, **kwargs):
            self.kwargs = kwargs
            return [FakeSegment("Voxa open the map")], None

        def __call__(self, *_a, **_k):  # pragma: no cover - unused
            raise AssertionError

    monkeypatch.setenv("VOXA_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=PromptModel))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("tiny", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    service.transcribe(b"\x00\x00" * 8, "en", "Voxa.", "Voxa")
    kw = service._model.kwargs
    assert kw["initial_prompt"] == "Voxa."
    assert kw["hotwords"] == "Voxa"
    # with no hotword given the token stays None (nothing forced)
    service.transcribe(b"\x00\x00" * 8, "en", "")
    assert service._model.kwargs["hotwords"] is None


def test_a_load_that_tried_cuda_and_landed_on_the_processor_flags_the_fallback(monkeypatch) -> None:
    """vdict1 step 6: the field report was a silent CPU fallback. A load whose
    attempts include a card but whose success lands on the processor says so via
    fell_back_to_cpu, so the window can tell the owner in field words."""

    class CudaFailsModel:
        def __init__(self, model_name: str, **kwargs) -> None:
            if kwargs.get("device") == "cuda":
                raise RuntimeError("CUDA out of memory")
            self.model_name = model_name

        def transcribe(self, _audio, **_kwargs):
            return [], None

    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=CudaFailsModel))
    from voxa.hardware import GpuUsage
    monkeypatch.setattr("voxa.transcription._auto_cuda_card",
                        lambda: (0, GpuUsage(0.0, 0.0, 4.0)))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("base", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    assert service.backend.startswith("cpu")
    assert service.fell_back_to_cpu is True


def test_a_pure_cpu_load_never_flags_the_fallback(monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    service = WhisperService()
    ready = threading.Event()
    service.load_async("base", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    assert service.fell_back_to_cpu is False


def test_a_4gb_card_with_the_field_2_25_gb_free_loads_turbo_on_cuda(monkeypatch) -> None:
    """Field run 3 (issue #188): the field laptop with a capped brain has
    2.25 GB free. The old gate held every card to turbo's float16 peak
    (2.35 GB), so Whisper kept falling back to the processor. A card this
    size loads the int8 weights, whose measured peak (1331 MiB + headroom =
    1.43 GB) the free memory covers - turbo runs on the card."""

    class RecordingModel:
        def __init__(self, model_name: str, **kwargs) -> None:
            self.model_name = model_name
            self.kwargs = kwargs

        def transcribe(self, _audio, **_kwargs):
            return [], None

    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=RecordingModel))
    from voxa.hardware import GpuUsage
    monkeypatch.setattr("voxa.transcription._auto_cuda_card",
                        lambda: (0, GpuUsage(0.0, 1.75, 4.0)))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("turbo", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    assert service.backend == "cuda/int8_float16:0"
    assert service.fell_back_to_cpu is False


def test_a_4gb_card_with_1gb_free_runs_whisper_on_the_processor(monkeypatch) -> None:
    # Field run 3 (issue #188): 1.0 GB free is under the int8 figure (1.43 GB)
    # a 4 GB card is held to, so no CUDA attempt is made and the load runs on
    # the processor - the window's upgrade then lands on base, not turbo.
    monkeypatch.delenv("VOXA_DEVICE", raising=False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)
    monkeypatch.setenv("VOXA_FORCE_CUDA", "1")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    from voxa.hardware import GpuUsage
    monkeypatch.setattr("voxa.transcription._auto_cuda_card",
                        lambda: (0, GpuUsage(0.0, 3.0, 4.0)))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("small", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    assert service.backend == "cpu/int8"


def test_the_gate_decision_is_logged_with_the_free_and_needed_figures(tmp_path, monkeypatch) -> None:
    # Field run 3 (issue #188): the room decision lands in barge.log with its
    # numbers, so a card that sent Whisper to the processor says why in the log.
    monkeypatch.delenv("VOXA_ACTION_LOG", raising=False)
    from voxa.hardware import GpuUsage
    from voxa.transcription import _gpu_has_room

    assert _gpu_has_room(GpuUsage(0.0, 1.75, 4.0)) is True
    line = (tmp_path / "state" / "voxa" / "barge.log").read_text(encoding="utf-8")
    assert "whisper-gate free=2.25 needed=1.43 room=True" in line


def test_the_dictation_final_pass_decodes_with_a_wider_beam_and_no_wake_hotword(monkeypatch) -> None:
    """Task vdict2 (issue #188 cause 2): every dictated segment was decoded cold
    at beam 1, and the field output was garbled ("Ranch up to 13."). The dictation
    profile decodes the final pass at beam 5, never with the wake hotword, and its
    initial_prompt carries the app/people hint plus the text dictated so far."""

    class RecordingModel:
        def __init__(self, _name: str, **_kw) -> None:
            self.kwargs: dict = {}

        def transcribe(self, _audio, **kwargs):
            self.kwargs = kwargs
            return [FakeSegment("the dictation is almost perfect")], None

    monkeypatch.setenv("VOXA_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=RecordingModel))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("turbo", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    hint = dictation_prompt("Voxa. Commands: open, close. Apps: Pluma.",
                            "the last sentence I dictated about Pluma.")
    assert service.transcribe(b"\x00\x00" * 8, "en", hint, "Voxa", mode="dictation") \
        == "the dictation is almost perfect"
    kw = service._model.kwargs
    assert kw["beam_size"] == 5
    assert kw["hotwords"] is None  # a dictation pass never carries the wake word
    assert kw["initial_prompt"] == (
        "Voxa. Commands: open, close. Apps: Pluma. the last sentence I dictated about Pluma."
    )


def test_the_command_decode_profile_is_exactly_the_old_one(monkeypatch) -> None:
    """Task vdict2: the wake/command passes stay exactly as they were - beam 1 and
    the wake hotword when one is given - beside the new dictation profile."""

    class RecordingModel:
        def __init__(self, _name: str, **_kw) -> None:
            self.kwargs: dict = {}

        def transcribe(self, _audio, **kwargs):
            self.kwargs = kwargs
            return [FakeSegment("open the map")], None

    monkeypatch.setenv("VOXA_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=RecordingModel))
    service = WhisperService()
    ready = threading.Event()
    service.load_async("tiny", lambda *_a: ready.set(), lambda _e: None)
    assert ready.wait(5)
    service.transcribe(b"\x00\x00" * 8, "en", "Voxa.", "Voxa")
    kw = service._model.kwargs
    assert kw["beam_size"] == 1
    assert kw["hotwords"] == "Voxa"
    service.transcribe(b"\x00\x00" * 8, "en", "", "", mode="command")
    assert service._model.kwargs["beam_size"] == 1


def test_dictation_prompt_carries_the_session_context_trimmed_to_whole_words() -> None:
    """Task vdict2 step 1: initial_prompt = the app/people hint plus the last ~200
    characters of the text dictated so far in this session, trimmed to whole words -
    never a word cut in half at the front."""
    assert dictation_prompt("Apps: Pluma.", "Dear rhY, ") == "Apps: Pluma. Dear rhY,"
    assert dictation_prompt("", "") == ""
    assert dictation_prompt("Apps: Pluma.", "") == "Apps: Pluma."

    # A context longer than the window: the tail is kept, and the partial word the
    # cut lands on is dropped.
    long_context = ("word " * 100).strip() + " tailword"
    prompt = dictation_prompt("hint", long_context)
    assert prompt.startswith("hint ")
    tail = prompt[len("hint "):]
    assert len(tail) <= 200
    assert tail.split() and all(token in ("word", "tailword") for token in tail.split())
