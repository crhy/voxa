from __future__ import annotations

import time
import wave
from pathlib import Path

HEAVY_ON_CPU = ("small", "medium", "large-v3", "turbo")

BUDGET_RTF = 0.5  # leave half the CPU for the wake listener, the voice, the face and a local model
COST_VS_TINY = {"tiny": 1.0, "base": 1.9, "small": 6.3, "medium": 19.7, "large-v3": 39.7, "turbo": 20.7}
# PROVISIONAL: parameter-count ratios (39M, 74M, 244M, 769M, 1550M, 809M). Measured values replace them.
ACCURACY_ORDER = ("tiny", "base", "small", "turbo")  # candidates, least to most accurate

BENCHMARK_CLIP = Path(__file__).resolve().parent / "ui" / "assets" / "benchmark-speech.wav"


def _display(model: str) -> str:
    return model[:1].upper() + model[1:]


def recommend_whisper(gpu_usable: bool, cpu_threads: int, ram_gb: float | None) -> str:
    if gpu_usable:
        return "turbo"
    if cpu_threads < 4 or (ram_gb is not None and ram_gb < 4):
        return "tiny"
    return "base"


# vdict1 (issue #188 cause 1), field-measured 2026-12-19 on the laptop the issue
# came from (RTX 3050 Ti Laptop 4 GB): Whisper on CUDA with int8_float16 peaks
# at 1.2-1.3 GB for turbo and is the only model that hears the wake word in the
# benchmark clip. The smaller rungs were not measured separately; they scale
# with the same parameter-count ratios as the RTF cost table above (small 244M,
# base 74M against turbo's 809M).
GPU_UPGRADE_TURBO_VRAM_GB = 1.3
GPU_UPGRADE_LADDER = ("turbo", "small")  # tried biggest first; base is the floor


def gpu_upgrade_need_gb(model: str) -> float:
    """The VRAM a Whisper model peaks at on a graphics card, in GB (vdict1's field measurement)."""
    return GPU_UPGRADE_TURBO_VRAM_GB * COST_VS_TINY[model] / COST_VS_TINY["turbo"]


def gpu_upgrade_fits(model: str, free_vram_gb: float | None) -> bool:
    """True when a card's free VRAM holds the model with headroom for what grows
    after the measured peak. Free VRAM that could not be read counts as room -
    the loader's own rule (transcription._gpu_has_room)."""
    if free_vram_gb is None:
        return True
    from .hardware import MEASURED_HEADROOM

    return free_vram_gb >= gpu_upgrade_need_gb(model) * MEASURED_HEADROOM


def gpu_upgrade_whisper(free_vram_gb: float | None, failed: str = "") -> str:
    """The Whisper model a GPU machine with an untouched default should run: the
    largest of the ladder that fits the card's free VRAM with headroom, minus a
    model a past attempt already failed with (issue #188: recorded, not retried
    every launch). Base is the floor and is never upgraded away from."""
    for model in GPU_UPGRADE_LADDER:
        if model != failed and gpu_upgrade_fits(model, free_vram_gb):
            return model
    return "base"


def whisper_untouched(model: str, user_picked: bool) -> bool:
    """True when the machine still runs the shipped default and the user never
    chose a model by hand: only then may the GPU upgrade replace it (issue #188).
    A config without the user-picked marker that still holds "base" is untouched."""
    return model == "base" and not user_picked


def gpu_upgrade_fallback(model: str, backend: str, previous: str) -> str | None:
    """What to run after a GPU upgrade load landed somewhere it should not have,
    or None when the load is fine as it is. ``backend`` is what the loader
    reported ("cuda/..." or "cpu/..."). A GPU upgrade that ended up on the
    processor with a model too heavy for it falls back to ``previous`` - the
    untouched default - rather than running turbo on the CPU, where the field
    measured 20-32 s turns (issue #188)."""
    if backend.startswith("cuda"):
        return None
    if is_too_heavy(model, gpu_usable=False):
        return previous
    return None


def is_too_heavy(model: str, gpu_usable: bool) -> bool:
    return not gpu_usable and model in HEAVY_ON_CPU


def explain(model: str, gpu_usable: bool, cpu_threads: int) -> str:
    name = _display(model)
    if gpu_usable:
        return f"This computer has a graphics card Voxa can use, so {name} runs comfortably."
    if cpu_threads < 4:
        return (
            f"This computer has no graphics card Voxa can use and few processor threads, "
            f"so {name} is the model that keeps up."
        )
    return f"This computer has no graphics card Voxa can use, so {name} is the model that keeps up."


def spoken_note(old: str, new: str) -> str:
    return f"I switched my hearing to the {_display(new)} model, which this computer runs comfortably."


def detect() -> tuple[bool, int, float | None]:
    import os

    try:
        cpu_threads = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_threads = os.cpu_count() or 4
    from .hardware import detect_system_ram_gb
    from .transcription import _cuda_compute_usable

    try:
        gpu_usable = bool(_cuda_compute_usable())
    except Exception:
        gpu_usable = False
    return gpu_usable, cpu_threads, detect_system_ram_gb()


def clip_pcm() -> tuple[bytes, float]:
    """The bundled benchmark clip as int16 bytes and its length in seconds."""
    with wave.open(str(BENCHMARK_CLIP), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise ValueError("benchmark clip must be mono 16-bit")
        frames = reader.readframes(reader.getnframes())
        return frames, reader.getnframes() / reader.getframerate()


def measure_rtf(transcribe, pcm: bytes, seconds: float, runs: int = 2, clock=time.perf_counter) -> float:
    """Real-time factor of the transcriber on the clip: the FASTEST run's seconds per second of speech."""
    best: float | None = None
    for _ in range(runs):
        start = clock()
        transcribe(pcm)
        elapsed = clock() - start
        if best is None or elapsed < best:
            best = elapsed
    return best / seconds


def predicted_rtf(tiny_rtf: float, measured: dict[str, float]) -> dict[str, float]:
    """Predicted RTF per model: measured values win, others scale tiny's time by the cost table."""
    return {
        model: measured[model] if model in measured else tiny_rtf * cost
        for model, cost in COST_VS_TINY.items()
    }


def choose(tiny_rtf: float, measured: dict[str, float], gpu_usable: bool, budget: float = BUDGET_RTF) -> str:
    """Most accurate candidate whose predicted RTF fits the budget; the benchmark is for CPU-only boxes."""
    if gpu_usable:
        return recommend_whisper(True, 0, None)
    predictions = predicted_rtf(tiny_rtf, measured)
    chosen = "tiny"
    for model in ACCURACY_ORDER:
        if predictions[model] <= budget:
            chosen = model
    return chosen


def summary(model: str, rtf: float) -> str:
    seconds = 10.0 * rtf
    text = f"{seconds:.1f}".rstrip("0").rstrip(".")
    return f"{_display(model)} transcribes 10 seconds of speech in about {text} seconds on this computer."


SLOW_RTF = 0.7

LIGHTER = {"large-v3": "small", "turbo": "small", "medium": "small", "small": "base", "base": "tiny", "tiny": None}


def lighter(model: str) -> str | None:
    """Next lighter model down the ladder: turbo/medium/large-v3 -> small -> base -> tiny -> None."""
    return LIGHTER.get(model)


class RtfGuard:
    """Watches the real-time factor of actual transcriptions and flags a model that cannot keep up."""

    def __init__(self, window: int = 5, slow: float = SLOW_RTF, min_seconds: float = 1.0) -> None:
        self.window = window
        self.slow = slow
        self.min_seconds = min_seconds
        self.samples: dict[str, list[float]] = {}

    def add(self, model: str, audio_seconds: float, processing_seconds: float) -> None:
        """Record one real transcription's RTF; clips shorter than min_seconds are ignored."""
        if audio_seconds < self.min_seconds:
            return
        clips = self.samples.setdefault(model, [])
        clips.append(processing_seconds / audio_seconds)
        if len(clips) > self.window:
            del clips[: -self.window]

    def median(self, model: str) -> float | None:
        """Median RTF of the last `window` clips for that model, None when there are none."""
        clips = self.samples.get(model)
        if not clips:
            return None
        ordered = sorted(clips)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2

    def should_step_down(self, model: str) -> bool:
        """True once `window` clips are in and their median RTF is slower than `slow`."""
        clips = self.samples.get(model, [])
        return len(clips) >= self.window and self.median(model) > self.slow

    def reset(self, model: str) -> None:
        """Forget this model's samples, e.g. after offering to switch away from it."""
        self.samples.pop(model, None)
