from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import io
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .hardware import MEASURED_HEADROOM, SMALL_CARD_VRAM_GB, measured_need_gb

log = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    pass


#: Task vdict2 (crhy/voxa#188 causes 2-3): the dictation final pass decodes with a
#: wider beam than the wake/command passes, because a dictated segment decoded
#: cold at beam 1 came out garbled in the field ("Ranch up to 13.").
DICTATION_BEAM_SIZE = 5

#: How much of the text dictated so far in this session the dictation final pass
#: carries as context, in characters (task vdict2, trimmed to whole words).
DICTATION_CONTEXT_CHARS = 200


def dictation_prompt(hint: str, context: str,
                     max_context_chars: int = DICTATION_CONTEXT_CHARS) -> str:
    """The ``initial_prompt`` of a dictation final pass (task vdict2, issue #188).

    The app/people vocabulary hint plus the last ``max_context_chars`` characters
    of the text dictated so far in this session, trimmed to whole words - the
    tail of the previous sentence, not a word cut in half. Each dictated segment
    used to decode cold, which is why proper nouns and context were lost in
    every field segment.
    """
    context = (context or "").strip()
    if len(context) > max_context_chars:
        context = context[-max_context_chars:]
        # The cut landed mid-word: drop the partial word at the front.
        cut = context.find(" ")
        context = context[cut + 1:] if cut >= 0 else ""
    parts = [part for part in ((hint or "").strip(), context) if part]
    return " ".join(parts)


def _cuda_compute_usable() -> bool:
    """True only when the CUDA *compute* stack (cuBLAS + cuDNN) can be loaded.

    The NVIDIA driver may be present (e.g. GDK/GL runtime) while the compute
    libraries are missing, which lets CTranslate2 report a CUDA device yet fail
    at inference time. Probe the compute libraries directly with dlopen because
    LD_LIBRARY_PATH-based lookups are not reflected in ldconfig's cache.
    """
    if os.getenv("VOXA_FORCE_CUDA", os.getenv("VOICE2TEXT_FORCE_CUDA")) == "1":
        return True
    for name in ("libcublas.so.12", "libcudart.so.12"):
        try:
            ctypes.CDLL(name)
        except OSError:
            return False
    return True


# Free graphics memory Whisper needs on a card running the default compute type before the GPU is worth
# trying. With less than this (another model already fills the card) the CUDA load can stall for minutes
# or fail, leaving ACTIVE unusable; the CPU is the safe choice.
# Task vx33: Whisper turbo's measured peak is 2190 MiB (docs/notes/voxa-3050-budget.md); the gate is that
# peak plus headroom, read from hardware.py's measured table, not a hand-rounded figure. Field run 3
# (issue #188) moved the gate itself to _cuda_need_gb, which reads the int8_float16 entry for small
# cards; this figure stays as the default-compute-type number.
MIN_FREE_VRAM_GB = round(measured_need_gb("whisper", MEASURED_HEADROOM), 2)


def _trace_hearing_gate(free_gb: float | None, needed_gb: float, room: bool) -> None:
    """One ``whisper-gate`` line in barge.log (field run 3, issue #188): the loader's
    room decision with the free and needed figures, so a card that sent Whisper to
    the processor says why in the log and not by inference. A card whose memory
    could not be read traces ``free=unknown`` (task vdict6): the figure is absent,
    not zero. Never raises: tracing is no reason for speech recognition to fail."""
    try:
        from .agent.actionlog import default_path

        path = default_path().with_name("barge.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        free_text = "unknown" if free_gb is None else f"{free_gb:.2f}"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} whisper-gate free={free_text} needed={needed_gb:.2f} room={room}\n")
    except Exception:  # noqa: BLE001 - tracing must never disturb speech recognition
        log.info(
            "whisper-gate: free=%s needed=%.2f room=%s",
            "unknown" if free_gb is None else f"{free_gb:.2f}",
            needed_gb,
            room,
        )


def _gpu_has_room(sample=None) -> bool:
    """False when the GPU is known to have less free VRAM than its compute type's
    measured peak plus headroom (field run 3); True when it has, or is unknown."""
    try:
        if sample is None:
            from .hardware import sample_gpu_usage

            sample = sample_gpu_usage()
        if sample is None:
            return True
        needed = _cuda_need_gb(sample.memory_total_gb)
        total = sample.memory_total_gb
        if total is None or total <= 0.0:
            # Task vdict6 (crhy/voxa#188): a card whose memory could not be read
            # is unknown, not full - the CUDA load is tried and its own failure
            # (now a logged WARNING) is the judge. The 0.0 total
            # _auto_cuda_card returns for an unreadable NVIDIA card lands here.
            _trace_hearing_gate(None, needed, True)
            return True
        free = total - sample.memory_used_gb
        room = free >= needed
        _trace_hearing_gate(free, needed, room)
        return room
    except Exception:  # noqa: BLE001 - a broken probe must never block loading
        return True


def _hearing_card_free_vram_gb() -> float | None:
    """Free VRAM on the card Whisper would load onto, in GB; None when no card's
    memory can be read. The same nvidia-smi/rocm-smi probe the loader's own room
    check uses (task vx06's card pick), so the GPU upgrade's budget (issue #188)
    is measured on the card the model would really run on. A card whose memory
    could not be read reads as None too: speechfit counts unknown as room."""
    card = _auto_cuda_card()
    if card is None:
        return None
    _index, usage = card
    if usage.memory_total_gb <= 0.0:
        return None
    return usage.memory_total_gb - usage.memory_used_gb


def _cuda_compute_type(total_vram_gb: float | None) -> str:
    """The compute type a CUDA Whisper load should use (vdict1, issue #188).

    A card up to SMALL_CARD_VRAM_GB gets int8 weights - about half the memory of
    the float16 default - because the field measurement (RTX 3050 Ti Laptop,
    2026-12-19) is what leaves room for turbo beside an Ollama brain there:
    1.3 GB against the 2190 MiB the vx33 probe measured at compute_type=default.
    Field run 3 widened the line from 4.5 GB to 6 GB: those cards load the int8
    weights, and the room gate (_cuda_need_gb) holds them to that figure's
    measured peak. A card with room to spare keeps the higher-precision default.
    A backend that refuses int8_float16 falls through to the loader's own CPU
    attempt."""
    if total_vram_gb is not None and total_vram_gb <= SMALL_CARD_VRAM_GB:
        return "int8_float16"
    return "default"


def _cuda_need_gb(total_vram_gb: float | None) -> float:
    """The free VRAM a CUDA Whisper load needs on a card of this size, in GB.

    Field run 3 (issue #188, 2026-12-19): the room gate used the float16 peak
    (2190 MiB + headroom) for every card, but a small card loads the int8
    weights whose measured peak is 1331 MiB - the field laptop, 2.25 GB free
    with the brain capped, kept falling back to the processor on the float16
    figure. The gate reads the compute type the loader would use, so a 4 GB
    card is held to the int8 figure it actually loads with."""
    if _cuda_compute_type(total_vram_gb) == "int8_float16":
        return round(measured_need_gb("whisper_int8f16", MEASURED_HEADROOM), 2)
    return MIN_FREE_VRAM_GB


def _auto_cuda_card():
    """The card Whisper should try first in "auto", and how busy it is.

    Task vx06: the busiest card is the wrong thing to ask. With the big coding
    model filling one card and room on another, the old single sample saw the
    full card, said "no room", and pushed Whisper onto the processor where it
    fell behind the microphone. This returns the NVIDIA card with the most free
    VRAM (and its usage, so the room check reads the same _cuda_need_gb rule),
    or None when the machine has no NVIDIA card to try.

    Task vdict6 (crhy/voxa#188): only the NVIDIA cards are candidates - the AMD
    iGPU is not a CUDA device, whatever its memory figures say - and the number
    returned is the card's CUDA ordinal, never its position in the mixed
    listing: on the field laptop the sysfs fallback lists the NVIDIA card at
    index 1 while CTranslate2 knows it only as cuda:0, and handing it the
    mixed index failed the load and dropped Whisper onto the processor in
    silence. A card whose memory could not be read comes back with a 0.0
    total: unknown, but still the card to try.
    """
    from .hardware import GpuUsage, cuda_card_with_most_free_vram

    picked = cuda_card_with_most_free_vram()
    if picked is None:
        return None
    ordinal, card = picked
    usage = GpuUsage(
        utilization_percent=card.utilization_percent or 0.0,
        memory_used_gb=card.used_vram_gb or 0.0,
        memory_total_gb=card.total_vram_gb if card.total_vram_gb is not None else 0.0,
    )
    return ordinal, usage


def _chosen_cuda_card(saved: str) -> tuple[tuple[int, Any] | None, str]:
    """What a saved card choice ("nvidia:1") means for Whisper, and why.

    Task vx32: the Preferences row and the voice command share one setting, so
    the named card is tried only when it has room. Returns ``(card, note)``:
    ``card`` is ``(ordinal, usage)`` when the card exists and has room, ``None``
    when it does not - with ``note`` the plain reason. ``None`` with an empty
    note means the saved card is not in this machine today, and the caller
    falls back to the automatic pick.

    Task vdict6 (crhy/voxa#188): the number Whisper is handed is the card's
    CUDA ordinal, not its position in the mixed listing, and the saved card has
    to be an NVIDIA one - an AMD or Intel card is not a CUDA device, and saying
    so beats a load that fails silently. A card whose memory could not be read
    is still tried (usage total 0.0, "unknown").
    """
    from .hardware import GpuUsage, backend_ordinals, detect_gpu_devices, parse_device_id

    parsed = parse_device_id(saved)
    found = None
    devices = detect_gpu_devices()
    if parsed is not None:
        wanted = f"{parsed[0]}:{parsed[1]}"
        found = next((device for device in devices if device.device_id == wanted), None)
    if found is None:
        return None, ""
    if found.vendor != "nvidia":
        return None, (
            f"GPU {found.index} is not an NVIDIA card, which is the only kind speech recognition "
            "can load onto a graphics card, so it runs on the processor"
        )
    ordinal = backend_ordinals(devices, "nvidia")[found.index]
    usage = GpuUsage(
        utilization_percent=found.utilization_percent or 0.0,
        memory_used_gb=found.used_vram_gb or 0.0,
        memory_total_gb=found.total_vram_gb if found.total_vram_gb is not None else 0.0,
    )
    if found.total_vram_gb is None:
        # Unknown, but the user named this card: try it (task vdict6).
        return (ordinal, usage), ""
    free = found.total_vram_gb - (found.used_vram_gb or 0.0)
    needed = _cuda_need_gb(found.total_vram_gb)
    if free < needed:
        return None, (
            f"GPU {found.index} has only {free:.1f} GB free, "
            f"under the {needed:.2f} GB speech recognition needs"
        )
    return (ordinal, usage), ""


_CUDA_THREAD = threading.local()
_CUDART: Any = None


def _bind_cuda_device(index: int) -> None:
    """Make ``index`` this thread's current CUDA card before CTranslate2 runs on it.

    CTranslate2 places its working buffers on the calling thread's *current*
    CUDA device. A thread that never chose one gets card 0, so a model loaded
    on card 1 but used from another thread allocated on card 0 - on rhY's
    machine the full 4070, where Strata leaves ~0.3 GB - and the process
    aborted ("CUDA failed with error out of memory", 2026-12-09). Done once
    per thread and card; a missing CUDA runtime changes nothing.
    """
    global _CUDART
    if getattr(_CUDA_THREAD, "index", None) == index:
        return
    try:
        if _CUDART is None:
            _CUDART = ctypes.CDLL("libcudart.so.12")
        if _CUDART.cudaSetDevice(int(index)) == 0:
            _CUDA_THREAD.index = index
    except OSError:
        pass


_WHISPER_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def fetch_whisper(model_name: str, on_progress: Callable[[int, int], None]) -> None:
    """Download a Whisper model that is not on this computer yet, reporting (done, total) bytes.

    WhisperModel downloads by itself too, but without a word: on a first start that
    was a silent minute and 1.6 GB. A model already here costs no network call and
    reports nothing.
    """
    import huggingface_hub
    from faster_whisper.utils import _MODELS
    from tqdm.auto import tqdm

    repo = model_name if "/" in model_name else _MODELS.get(model_name)
    if repo is None or os.path.isdir(model_name):
        return
    with contextlib.suppress(Exception):
        folder = huggingface_hub.snapshot_download(repo, local_files_only=True, allow_patterns=_WHISPER_FILES)
        if os.path.isfile(os.path.join(folder, "model.bin")):
            return
    on_progress(0, 0)

    class Progress(tqdm):
        """The library's own byte counter, read instead of printed."""

        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            self._bytes = kwargs.get("unit") == "B"
            kwargs.update(disable=False, file=io.StringIO())
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            shown = super().update(n)
            # One counter follows the network, one the finished pieces: only the first moves
            # steadily, but a library without it still has the other.
            # Its total starts with the small files, so it says nothing until the model is in it.
            if self._bytes and (self.total or 0) > 1_000_000:
                seen[0] = max(seen[0], int(self.n))
                percent = int(100 * seen[0] / self.total)
                if percent != seen[1]:
                    seen[1] = percent
                    on_progress(seen[0], int(self.total))
            return shown

    seen = [0, -1]
    huggingface_hub.snapshot_download(repo, allow_patterns=_WHISPER_FILES, tqdm_class=Progress)


class WhisperService:
    """Thread-safe, lazily loaded Faster Whisper service."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Any | None = None
        self._cuda_index: int | None = None  # the card the loaded model is on (None: CPU or default)
        self._model_name = ""
        # What the last successful load actually reported ("cuda/..." or "cpu/..."):
        # issue #188 wants the device IN USE in the logs and the turn's meta, not the
        # machine's detected hardware. "" before any load has finished.
        self._backend = ""
        # vdict1 (issue #188 step 6): True when the last load tried a CUDA card
        # and landed on the processor anyway - a CUDA OOM used to end in a
        # silent CPU run, and the field report needs it said out loud, once.
        self._fell_back_to_cpu = False
        self._load_generation = 0
        # Issue #72, task v11d: the LAST transcription's own confidence figures (per-segment
        # no_speech_prob / avg_logprob / compression_ratio), so the caller's hallucination guard
        # can require a transcript to clear Whisper's confidence bar. None = not measured.
        self.last_stats: dict | None = None

    @property
    def model_name(self) -> str:
        with self._lock:
            return self._model_name

    @property
    def backend(self) -> str:
        """Where the loaded model ACTUALLY runs, as the loader reported it
        ("cuda/..." or "cpu/..."); "" while no load has finished (issue #188)."""
        with self._lock:
            return self._backend

    @property
    def fell_back_to_cpu(self) -> bool:
        """True when the last load tried a CUDA card and still landed on the
        processor (issue #188 step 6) - the caller says so out loud, once."""
        with self._lock:
            return self._fell_back_to_cpu

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._model is not None

    def release(self) -> None:
        """Issue #188: the window close drops the loaded model - and with it the
        CTranslate2 state and the CUDA context - BEFORE the interpreter starts
        finalizing, so no native code runs after Python begins tearing down.
        The load generation is bumped first: a load still in flight lands
        nowhere."""
        with self._lock:
            self._load_generation += 1
            self._model = None
            self._cuda_index = None
            self._model_name = ""
            self._backend = ""

    def load_async(
        self,
        model_name: str,
        on_ready: Callable[..., None],
        on_error: Callable[[str], None],
        gpu_device: str = "auto",
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Load the model, steering onto the saved card when one is chosen.

        ``gpu_device`` is the config key the Preferences row and the voice
        command share ("auto", "cpu", "nvidia:1"; task vx32). "auto" keeps the
        card-with-most-room pick; a named card is tried only when it has room,
        and the fallback reason reaches ``on_ready`` as a third argument.
        ``on_progress`` hears (done, total) bytes while a missing model downloads.
        """
        with self._lock:
            self._load_generation += 1
            generation = self._load_generation

        thread = threading.Thread(
            target=self._load,
            args=(model_name, generation, on_ready, on_error, gpu_device, on_progress),
            name=f"whisper-load-{model_name}",
            daemon=True,
        )
        thread.start()

    def _load(
        self,
        model_name: str,
        generation: int,
        on_ready: Callable[..., None],
        on_error: Callable[[str], None],
        gpu_device: str = "auto",
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        try:
            from faster_whisper import WhisperModel

            if on_progress is not None:
                try:
                    fetch_whisper(model_name, on_progress)
                except Exception as exc:  # noqa: BLE001 - WhisperModel tries once more and reports what is wrong
                    log.warning("whisper: download of %s failed (%s: %s)", model_name, type(exc).__name__, exc)

            available = 0
            with contextlib.suppress(OSError):
                available = len(os.sched_getaffinity(0))
            cpu_threads = max(1, min(8, available or os.cpu_count() or 4))
            requested = os.environ.get("VOXA_DEVICE") or os.environ.get("VOICE2TEXT_DEVICE", "auto")
            note = ""
            if requested == "auto":
                saved = str(gpu_device or "auto").strip().casefold()
                if saved in ("", "auto"):
                    card = _auto_cuda_card()
                    if _cuda_compute_usable() and card is not None and _gpu_has_room(card[1]):
                        attempts = [("cuda", card[0], _cuda_compute_type(card[1].memory_total_gb))]
                        log.info("whisper: cuda:%d (most free VRAM)", card[0])
                    else:
                        attempts = []
                    attempts.append(("cpu", None, "int8"))
                elif saved == "cpu":
                    attempts = [("cpu", None, "int8")]
                else:
                    card, note = _chosen_cuda_card(saved)
                    if card is None and not note:
                        # The saved card is not in this machine today: the
                        # automatic pick decides, and the note says why.
                        note = (
                            f"the saved card {saved} is not in this machine today, "
                            "so the card with the most room is tried"
                        )
                        card = _auto_cuda_card()
                        if _cuda_compute_usable() and card is not None and _gpu_has_room(card[1]):
                            attempts = [("cuda", card[0], _cuda_compute_type(card[1].memory_total_gb))]
                            log.info("whisper: cuda:%d (saved card missing)", card[0])
                        else:
                            attempts = []
                            note = f"{note}; no card has room, so speech recognition runs on the processor"
                        attempts.append(("cpu", None, "int8"))
                    elif card is not None and _cuda_compute_usable() and _gpu_has_room(card[1]):
                        attempts = [("cuda", card[0], _cuda_compute_type(card[1].memory_total_gb)), ("cpu", None, "int8")]
                        log.info("whisper: cuda:%d (chosen card)", card[0])
                    else:
                        attempts = [("cpu", None, "int8")]
                        log.info("whisper: cpu (%s)", note or "chosen card has no room")
            else:
                attempts = [(requested, None, "default"), ("cpu", None, "int8")]
            last_error: Exception | None = None
            model = None
            backend = ""
            for device, index, compute_type in attempts:
                candidate = None
                try:
                    candidate = WhisperModel(
                        model_name,
                        device=device,
                        compute_type=compute_type,
                        cpu_threads=cpu_threads,
                        **({"device_index": index} if index is not None else {}),
                    )
                    if device.startswith("cuda"):
                        self._probe_inference(candidate)
                    model = candidate
                    loaded_index = index if device.startswith("cuda") else None
                    backend = f"{device}/{compute_type}" + (f":{index}" if index is not None else "")
                    break
                except Exception as exc:  # noqa: BLE001 - backend fallback is intentional
                    last_error = exc
                    if device.startswith("cuda") and candidate is not None:
                        # Clean up failed CUDA model immediately: leaving it for GC
                        # can trigger a destructor throw (vx34: std::terminate on OOM).
                        del candidate
                    if device.startswith("cuda"):
                        # Issue #188: a CUDA load that fails used to end in a
                        # silent CPU run. The log now names the card tried and
                        # the exception, so the field report has a cause and
                        # the device in the meta is the one that really ran.
                        card = f"cuda:{index}" if index is not None else "cuda"
                        log.warning("whisper: %s failed to load (%s: %s)", card, type(exc).__name__, exc)
            if model is None:
                raise TranscriptionError(str(last_error or "Unable to load Whisper model"))

            with self._lock:
                if generation != self._load_generation:
                    return
                self._model = model
                self._cuda_index = loaded_index
                self._model_name = model_name
                self._backend = backend
                # vdict1 step 6: a load that tried a card and still landed on
                # the processor is the field report's silent-fallback case.
                self._fell_back_to_cpu = backend.startswith("cpu") and any(
                    device.startswith("cuda") for device, _index, _compute in attempts
                )
            if note:
                on_ready(model_name, backend, note)
            else:
                on_ready(model_name, backend)
        except Exception as exc:  # noqa: BLE001 - worker boundary
            with self._lock:
                if generation != self._load_generation:
                    return
            on_error(str(exc))

    def _probe_inference(self, model: Any) -> None:
        """Run a tiny inference to confirm the device actually works.

        CTranslate2 can report a CUDA device during load and only fail once a
        compute kernel runs (e.g. missing cuBLAS), so verify before committing.
        """
        audio = np.zeros(2560, dtype=np.float32)
        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        for _segment in segments:
            pass

    def transcribe(self, pcm_s16le: bytes, language: str = "en", hint: str = "",
                   hotwords: str = "", mode: str = "command") -> str:
        """One transcription pass. ``mode`` is the decode profile (task vdict2):

        - ``"command"`` (the default, unchanged): the wake/command passes -
          beam 1, and the wake word's hotword weight when one is given.
        - ``"dictation"``: the final pass over a dictated segment - beam
          :data:`DICTATION_BEAM_SIZE` and never a wake hotword; ``hint`` is
          the :func:`dictation_prompt` the caller built (vocabulary hint plus
          the text dictated so far), so the segment no longer decodes cold.
        """
        if not pcm_s16le:
            return ""
        with self._lock:
            model = self._model
            cuda_index = self._cuda_index
        if model is None:
            raise TranscriptionError("The Whisper model has not finished loading.")
        if cuda_index is not None:
            _bind_cuda_device(cuda_index)

        audio = np.frombuffer(pcm_s16le, dtype="<i2").astype(np.float32)
        audio /= 32768.0
        dictation = mode == "dictation"
        segments, _info = model.transcribe(
            audio,
            language=language or None,
            beam_size=DICTATION_BEAM_SIZE if dictation else 1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            condition_on_previous_text=False,
            word_timestamps=False,
            initial_prompt=hint or None,
            # Issue #72, task v11e: bias the tiny wake model towards her own name. The wake
            # hint already carries it as initial_prompt; hotwords weights the token itself, so
            # a quiet far mic ("Boxa", "Vox") is heard as "Voxa" more often and the wake gate
            # stops dropping the name. A dictation final pass never carries the wake word
            # (task vdict2): its bias is the dictated context in ``initial_prompt``.
            hotwords=None if dictation else (hotwords or None),
        )
        # The generator consumes the model's work: materialize it so the confidence figures of
        # the segments we actually used can feed the barge-in hallucination guard (issue #72,
        # task v11d). A segment that does not report a figure (older fakes, a backend that
        # omits it) leaves that figure None instead of poisoning the whole read.
        heard = [segment for segment in segments if segment.text.strip()]

        def _figure(name: str) -> float | None:
            values = [float(getattr(segment, name)) for segment in heard
                      if getattr(segment, name, None) is not None]
            if not values:
                return None
            return sum(values) / len(values) if name == "avg_logprob" else max(values)

        with self._lock:
            self.last_stats = ({name: _figure(name) for name in
                                ("no_speech_prob", "avg_logprob", "compression_ratio")}
                               if heard else None)
        return " ".join(segment.text.strip() for segment in heard).strip()
