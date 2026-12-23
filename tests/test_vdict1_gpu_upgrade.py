"""vdict1 (crhy/voxa#188 cause 1): a GPU machine that never chose a Whisper model
gets a GPU-sized model at startup, and the hearing model loads before the big
brain, so the two never fight over one card.

The field profile this task is built on (2026-12-19, RTX 3050 Ti Laptop 4 GB,
desktop on the AMD iGPU): Whisper turbo on CUDA with int8_float16 peaks at
1.2-1.3 GB and is the only model that hears the wake word in the benchmark
clip; two Ollama brains resident at once (2.35 + 0.8 GB) left too little free
VRAM, turbo OOMed and Voxa silently transcribed on the CPU at 20-32 s a turn.
The upgrade ladder therefore reads the card's FREE memory, keeps headroom for
what grows after the measured peak, records a model that failed so a later
launch does not retry it every boot, and gates the brain's warm-up behind the
hearing model's load. No real card is touched: every probe is canned.
"""

from __future__ import annotations

import io
import json
import threading
import time
from unittest.mock import patch

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

import voxa.hardware as hardware  # noqa: E402
import voxa.hearing_mixin as hearing_module  # noqa: E402
import voxa.ollama as ollama  # noqa: E402
import voxa.speechfit as speechfit  # noqa: E402
import voxa.window as window_module  # noqa: E402
from voxa.hardware import (  # noqa: E402
    GpuDevice,
    default_brain_first,
    plan_gpu_work,
    reserved_gpu_gb,
    suggest_models,
    whisper_vram_reserved_gb,
)
from voxa.transcription import _cuda_compute_type  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

# The real startup probe, captured before the window fixture stubs it out: the
# upgrade tests call it explicitly so no worker thread races the test body.
_START_WHISPER_FIT = MainWindow._start_whisper_fit


def _card(total_gb: float, used_gb: float = 0.0) -> GpuDevice:
    return GpuDevice(
        index=0,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        total_vram_gb=total_gb,
        used_vram_gb=used_gb,
        utilization_percent=0.0,
        device_id="nvidia:0",
    )


def _await(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --- the upgrade ladder: measured figures, not hand-rounded ones -----------------


def test_turbo_needs_the_measured_int8_peak_plus_headroom():
    # The field measurement (1.2-1.3 GB) is the base the ladder scales from.
    assert speechfit.gpu_upgrade_need_gb("turbo") == pytest.approx(1.3)
    assert speechfit.GPU_UPGRADE_TURBO_VRAM_GB == pytest.approx(1.3)


def test_a_card_with_room_gets_turbo():
    # 3 GB free: turbo's 1.3 GB peak plus headroom fits with room to spare.
    assert speechfit.gpu_upgrade_whisper(3.0) == "turbo"


def test_the_field_failure_case_gets_small_not_turbo():
    # 0.85 GB free (the OOM case: two brains already resident): turbo's
    # 1.3 GB x headroom does not fit, the scaled small rung does.
    assert speechfit.gpu_upgrade_need_gb("small") < 0.85
    assert speechfit.gpu_upgrade_whisper(0.85) == "small"


def test_base_is_the_floor_and_is_never_upgraded_away_from():
    # A card with almost nothing free stays on the shipped default.
    assert speechfit.gpu_upgrade_whisper(0.05) == "base"


def test_a_model_that_already_failed_is_not_tried_again():
    # Issue #188: recorded, not retried every launch. A failed rung is skipped;
    # the next one that fits is chosen (with room to spare, turbo still leads).
    assert speechfit.gpu_upgrade_whisper(3.0, failed="turbo") == "small"
    assert speechfit.gpu_upgrade_whisper(3.0, failed="small") == "turbo"
    # With nothing left to try but the floor, base is what stays.
    assert speechfit.gpu_upgrade_whisper(0.05, failed="turbo") == "base"


def test_unreadable_free_vram_counts_as_room():
    # The loader's own rule (transcription._gpu_has_room): unknown means try.
    assert speechfit.gpu_upgrade_whisper(None) == "turbo"


@pytest.mark.parametrize(
    ("model", "picked", "expected"),
    [
        ("base", False, True),  # the shipped default, never chosen by hand
        ("base", True, False),  # the user picked "base" on purpose
        ("turbo", False, False),  # a previous upgrade already stuck
        ("small", False, False),  # any other model is a choice
    ],
)
def test_only_the_untouched_default_may_be_upgraded(model: str, picked: bool, expected: bool):
    assert speechfit.whisper_untouched(model, picked) is expected


def test_an_upgrade_landed_on_cuda_is_fine_as_it_is():
    assert speechfit.gpu_upgrade_fallback("turbo", "cuda/int8_float16", "base") is None


def test_an_upgrade_landed_on_the_processor_falls_back_to_the_default():
    # The field failure's end state: turbo on the CPU is 20-32 s a turn.
    assert speechfit.gpu_upgrade_fallback("turbo", "cpu/int8", "base") == "base"
    assert speechfit.gpu_upgrade_fallback("small", "cpu/int8", "base") == "base"


def test_a_light_model_on_the_processor_stays():
    assert speechfit.gpu_upgrade_fallback("tiny", "cpu/int8", "base") is None


def test_a_small_card_gets_int8_weights():
    # Field measurement: int8_float16 is what leaves room for turbo beside a
    # brain on a small card; a card with room to spare keeps the default.
    # Field run 3 (issue #188) widened the line from 4.5 GB to 6 GB: those
    # cards load the int8 weights, and the room gate holds them to that peak.
    assert _cuda_compute_type(4.0) == "int8_float16"
    assert _cuda_compute_type(4.5) == "int8_float16"
    assert _cuda_compute_type(6.0) == "int8_float16"
    assert _cuda_compute_type(6.5) == "default"
    assert _cuda_compute_type(8.0) == "default"
    assert _cuda_compute_type(None) == "default"


# --- the field profile: a 4 GB card with the desktop on the iGPU ------------------


def test_a_small_card_keeps_the_int8_whisper_share_not_the_default_peak():
    small = whisper_vram_reserved_gb(4.0)
    assert small == pytest.approx(hardware.WHISPER_INT8_VRAM_MIB * hardware.MEASURED_HEADROOM / 1024.0)
    assert small < hardware.WHISPER_VRAM_GB  # the vx33 default-compute figure
    # A card with room to spare, and an unreadable card, keep the conservative figure.
    assert whisper_vram_reserved_gb(8.0) == hardware.WHISPER_VRAM_GB
    assert whisper_vram_reserved_gb(None) == hardware.WHISPER_VRAM_GB


def test_reserved_gpu_gb_shrinks_the_whisper_share_on_a_small_card():
    assert reserved_gpu_gb("prerendered", True, total_vram_gb=4.0) < reserved_gpu_gb("prerendered", True)
    # The face share is unaffected by the card size.
    assert reserved_gpu_gb("live", False, total_vram_gb=4.0) == reserved_gpu_gb("live", False)


def test_the_4gb_card_never_offers_qwen3_5_4b_and_leads_with_the_default_brain():
    # Requirement 5's field check: with Whisper's int8 share kept on the card,
    # the only brains that fit are the small ones, and the default leads.
    reserved = reserved_gpu_gb("prerendered", True, total_vram_gb=4.0)
    suggestions = default_brain_first(
        suggest_models(4.0, reserved_gb=reserved),
        catalog=hardware.MODEL_CATALOG,
        available_gb=4.0 - reserved,
    )
    names = [model.name for model in suggestions]
    assert "qwen3.5:4b" not in names
    assert "qwen3.5:2b" not in names
    assert names[0] == hardware.DEFAULT_SUGGESTED_MODEL


def test_the_4gb_card_plan_keeps_speech_and_the_small_brain_on_the_card():
    # The field-desired end state: turbo-class speech (int8 share) AND the
    # small brain resident on the 4 GB card, the High face off (desktop on the
    # iGPU), nothing OOMing because nothing double-books the card.
    plan = plan_gpu_work("auto", [_card(4.0)], face_mode="prerendered")
    assert plan.whisper is not None
    assert plan.brain is not None
    assert plan.face is None


# --- the startup flow on a real window --------------------------------------------


@pytest.fixture(scope="module")
def application():
    return make_test_application("io.github.crhy.voxa.vdict1gpuupgrade")


def _pump(iterations: int = 20) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class FakeAudio:
    @property
    def is_active(self) -> bool:
        return False

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_echo_mode(self, mode, source=None) -> None:
        return None


class FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None) -> None:
        self.spoken.append(text)

    def position(self) -> float:
        return 0.0

    def stop(self) -> None:
        pass


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "state" / "actions.jsonl"))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
        "_warm_up_model",
        # The upgrade tests call the real probe explicitly, so no worker thread
        # runs during construction.
        "_start_whisper_fit",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    # A machine with no card by default: the probe tests re-canned what they need.
    monkeypatch.setattr(speechfit, "detect", lambda: (False, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: None)
    win = MainWindow(application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.devices = []
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump()


def _record_loads(monkeypatch) -> list[str]:
    # The patch replaces a class attribute, so the recorder sees (self, model):
    # the last argument is the model name.
    loaded: list[str] = []
    monkeypatch.setattr(MainWindow, "_load_whisper", lambda *args: loaded.append(args[-1]))
    monkeypatch.setattr(hearing_module, "idle", lambda fn, *args: fn(*args))
    return loaded


def test_startup_gives_an_untouched_gpu_machine_turbo(window, monkeypatch):
    monkeypatch.setattr(speechfit, "detect", lambda: (True, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: 3.0)
    loaded = _record_loads(monkeypatch)
    _START_WHISPER_FIT(window)
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["turbo"]
    assert window._gpu_upgrade == ("base", "turbo")


def test_startup_gives_a_tight_gpu_card_the_small_model(window, monkeypatch):
    # The field OOM case: 0.85 GB free - turbo does not fit, small does.
    monkeypatch.setattr(speechfit, "detect", lambda: (True, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: 0.85)
    loaded = _record_loads(monkeypatch)
    _START_WHISPER_FIT(window)
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["small"]
    assert window._gpu_upgrade == ("base", "small")


def test_startup_never_touches_a_model_the_user_picked(window, monkeypatch):
    monkeypatch.setattr(speechfit, "detect", lambda: (True, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: 3.0)
    window.settings.whisper_user_picked = True
    loaded = _record_loads(monkeypatch)
    _START_WHISPER_FIT(window)
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["base"]
    assert window._gpu_upgrade is None


def test_startup_never_touches_a_model_that_is_not_the_default(window, monkeypatch):
    # A previous upgrade that stuck (or any hand-set model) is left alone.
    monkeypatch.setattr(speechfit, "detect", lambda: (True, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: 3.0)
    window.settings.whisper_model = "small"
    loaded = _record_loads(monkeypatch)
    _START_WHISPER_FIT(window)
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["small"]
    assert window._gpu_upgrade is None


def test_startup_without_a_gpu_loads_the_configured_model(window, monkeypatch):
    loaded = _record_loads(monkeypatch)
    _START_WHISPER_FIT(window)  # the fixture's detect() says no card
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["base"]
    assert window._gpu_upgrade is None


def test_a_failed_upgrade_load_retries_the_default_and_is_recorded(window, monkeypatch):
    # The field failure: turbo could not load at all (CUDA OOM). The default
    # comes up, and the failure is recorded so the next launch skips turbo.
    loaded = _record_loads(monkeypatch)
    toasts: list[str] = []
    window._toast = toasts.append
    window._gpu_upgrade = ("base", "turbo")
    window._on_whisper_error("CUDA failed with error out of memory")
    assert loaded == ["base"]
    assert window.settings.whisper_upgrade_failed == "turbo"
    assert window._gpu_upgrade is None
    assert window._hearing_load_done.is_set()
    assert toasts


def test_an_upgrade_that_landed_on_the_processor_falls_back_to_the_default(window, monkeypatch):
    # turbo loaded, but on the CPU where it is too heavy for comfortable turns.
    loaded = _record_loads(monkeypatch)
    toasts: list[str] = []
    window._toast = toasts.append
    window._gpu_upgrade = ("base", "turbo")
    window._on_whisper_ready("turbo", "cpu/int8")
    assert loaded == ["base"]
    assert window.settings.whisper_upgrade_failed == "turbo"
    # The failed upgrade is never persisted as the setting: the default is.
    assert window.settings.whisper_model == "base"
    assert window._gpu_upgrade is None
    assert window._hearing_load_done.is_set()


def test_the_field_1gb_free_case_ends_on_base_on_the_processor(window, monkeypatch):
    # Field run 3 (issue #188), the full chain on the 4 GB card: 1.0 GB free
    # is under turbo's int8 figure (1.43 GB), so the ladder offers small; the
    # loader's room gate then sends it to the processor (test_transcription's
    # own case), and small on the processor is too heavy for comfortable turns
    # - the end state is base, never turbo.
    monkeypatch.setattr(speechfit, "detect", lambda: (True, 8, 16.0))
    monkeypatch.setattr(hearing_module, "_hearing_card_free_vram_gb", lambda: 1.0)
    loaded = _record_loads(monkeypatch)
    toasts: list[str] = []
    window._toast = toasts.append
    _START_WHISPER_FIT(window)
    assert _await(lambda: loaded), "the hearing load never started"
    assert loaded == ["small"]
    assert window._gpu_upgrade == ("base", "small")
    window._on_whisper_ready("small", "cpu/int8")
    assert loaded == ["small", "base"]
    assert window.settings.whisper_upgrade_failed == "small"
    assert window.settings.whisper_model == "base"
    assert window._gpu_upgrade is None
    assert window._hearing_load_done.is_set()


def test_a_successful_cuda_upgrade_is_announced_once_and_persisted(window, monkeypatch):
    loaded = _record_loads(monkeypatch)
    toasts: list[str] = []
    window._toast = toasts.append
    window._gpu_upgrade = ("base", "turbo")
    window._on_whisper_ready("turbo", "cuda/int8_float16")
    assert loaded == []  # nothing to fall back to
    assert window.settings.whisper_model == "turbo"
    assert window.settings.whisper_upgrade_failed == ""
    assert window._gpu_upgrade is None
    assert any("Turbo" in toast for toast in toasts)
    # Step 2: the toast AND the spoken note (speechfit.spoken_note).
    assert window.speech.spoken and "Turbo" in window.speech.spoken[0]


def test_a_load_that_landed_on_the_processor_says_so_in_the_field_words(window):
    # vdict1 step 6 (issue #188): a CUDA OOM used to end in a silent CPU run;
    # the toast the field report asked for, once the load settles.
    toasts: list[str] = []
    window._toast = toasts.append
    window.whisper._fell_back_to_cpu = True
    window._on_whisper_ready("base", "cpu/int8")
    assert "Speech recognition fell back to the processor; it will be slow." in toasts


def test_the_brain_warms_up_only_after_the_hearing_model_settles(window, monkeypatch):
    # Requirement 5's ordering: the big brain waits for the hearing load, so
    # the two never compete for the same card.
    warmed: list[str] = []
    window._query.warm_up_once = lambda model: warmed.append(model)
    monkeypatch.setattr(hearing_module, "idle", lambda fn, *args: fn(*args))
    window._hearing_load_done.clear()
    window._warm_up_brain_after_hearing()
    assert not _await(lambda: warmed, timeout=0.3), "the brain warmed up before the hearing model settled"
    window._hearing_load_done.set()
    assert _await(lambda: warmed), "the brain never warmed up after the hearing model settled"
    assert warmed == [window._chat_model()]  # the brain she will ask, whichever server it runs on

# --- step 8: the brain sizes itself to the video memory Whisper left -------------


@pytest.fixture(autouse=True)
def _reset_hearing_state():
    ollama.set_hearing_on_gpu(False)
    ollama._HEARING_NUM_GPU.clear()
    yield
    ollama.set_hearing_on_gpu(False)
    ollama._HEARING_NUM_GPU.clear()


def _canned_4gb_field_profile(monkeypatch, blocks: int = 36) -> ollama.OllamaClient:
    # The field machine's numbers: a 4 GB card with Whisper turbo resident
    # leaves ~2.4 GB free, and the brain is the Qwen3-4B-class GGUF (3.64 GB,
    # 36 layers) the field run verified at num_gpu 20 / 1.74 GB VRAM.
    monkeypatch.setattr(hardware, "free_gpu_vram_bytes", lambda devices=None: (int(2.4 * 1024**3),))
    client = ollama.OllamaClient()
    monkeypatch.setattr(client, "_model_block_count", lambda _model: blocks)
    monkeypatch.setattr(client, "_small_brain_size_bytes", lambda _model: int(3.64 * 1024**3))
    return client


def test_a_brain_request_is_sized_to_the_vram_whisper_left(monkeypatch):
    ollama.set_hearing_on_gpu(True)
    client = _canned_4gb_field_profile(monkeypatch)
    layers = client._hearing_aware_num_gpu("qwen3-4b")
    # The field-verified layer count on the 3050 Ti: 2.4 GB free minus the
    # 300 MB margin, over the per-layer share of a 3.64 GB / 36-layer model.
    assert layers == 20
    # Held for the process: a resident brain is never re-fitted smaller on the
    # next turn, because free VRAM already includes the brain by then.
    assert client._hearing_aware_num_gpu("qwen3-4b") == 20


def test_a_card_with_nothing_left_after_whisper_puts_the_brain_on_the_cpu(monkeypatch):
    ollama.set_hearing_on_gpu(True)
    monkeypatch.setattr(hardware, "free_gpu_vram_bytes", lambda devices=None: (int(0.2 * 1024**3),))
    client = ollama.OllamaClient()
    monkeypatch.setattr(client, "_model_block_count", lambda _model: 36)
    monkeypatch.setattr(client, "_small_brain_size_bytes", lambda _model: int(3.64 * 1024**3))
    assert client._hearing_aware_num_gpu("qwen3-4b") == 0


def test_an_unreadable_machine_leaves_the_fit_to_ollama(monkeypatch):
    ollama.set_hearing_on_gpu(True)
    monkeypatch.setattr(hardware, "free_gpu_vram_bytes", lambda devices=None: (None,))
    client = ollama.OllamaClient()
    assert client._hearing_aware_num_gpu("qwen3-4b") is None


def test_a_brain_request_carries_the_sized_num_gpu(monkeypatch):
    # The request-side promise of step 8: with the hearing model on the card,
    # the brain request carries the sized layer count, not Ollama's default fit.
    ollama.set_hearing_on_gpu(True)
    client = _canned_4gb_field_profile(monkeypatch)
    reply = io.BytesIO(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        client.generate_stream(
            model="qwen3-4b",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda _chunk: None,
        )
    body = json.loads(mocked.call_args[0][0].data)
    assert body["options"]["num_gpu"] == 20


def test_without_the_hearing_model_on_the_card_the_brain_fit_is_untouched():
    ollama.set_hearing_on_gpu(False)
    reply = io.BytesIO(b'{"response":"ok","done":true}\n')
    with patch("voxa.ollama.open_url", return_value=reply) as mocked:
        ollama.OllamaClient().generate_stream(
            model="test",
            prompt="hi",
            cancel_event=threading.Event(),
            on_chunk=lambda _chunk: None,
        )
    body = json.loads(mocked.call_args[0][0].data)
    assert "num_gpu" not in body["options"]


def test_a_brain_asked_for_first_still_ends_with_whisper_on_cuda(window, monkeypatch):
    # Step 8's test, brain-first order: the model list answers while the hearing
    # model is still loading. The brain's warm-up waits, and by the time it
    # fires the hearing model is on CUDA - the end state the field run asked for.
    monkeypatch.setattr(hearing_module, "idle", lambda fn, *args: fn(*args))
    fired: list[str] = []
    window._query.warm_up_once = lambda model: fired.append(model)
    window._hearing_load_done.clear()
    window._warm_up_brain_after_hearing()
    assert not _await(lambda: fired, timeout=0.3), "the brain fired before the hearing model settled"
    window.whisper._backend = "cuda/int8_float16"
    window._on_whisper_ready("base", "cuda/int8_float16")
    assert _await(lambda: fired), "the brain never fired after the hearing model settled"
    assert fired == [window._chat_model()]
    assert window.whisper.backend.startswith("cuda")
    assert ollama.hearing_on_gpu()


def test_whisper_first_load_order_ends_with_the_brain_loaded_after(window, monkeypatch):
    # The same end state from the other order: the hearing model settles on CUDA
    # first, and the brain's warm-up - asked for afterwards - rides on the card
    # Whisper left.
    monkeypatch.setattr(hearing_module, "idle", lambda fn, *args: fn(*args))
    fired: list[str] = []
    window._query.warm_up_once = lambda model: fired.append(model)
    window.whisper._backend = "cuda/int8_float16"
    window._on_whisper_ready("base", "cuda/int8_float16")
    assert ollama.hearing_on_gpu()
    assert window._hearing_load_done.is_set()
    window._warm_up_brain_after_hearing()
    assert _await(lambda: fired)
    assert fired == [window._chat_model()]
    assert window.whisper.backend.startswith("cuda")
