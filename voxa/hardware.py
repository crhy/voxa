from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True, frozen=True)
class ModelSuggestion:
    name: str
    approx_gb: float
    description: str
    # Curated entries are the deliberately chosen ladder in MODEL_CATALOG;
    # catalog.discover_catalog() marks anything it finds in the library as
    # False so a discovered model cannot quietly displace a chosen one.
    curated: bool = True


# Approximate default-quantization weight size for each tag, in GB, smallest
# first. Used only to rank suggestions, not as an exact figure, and kept at or
# just above the real size so the headroom rule below stays conservative.
# catalog.refresh_catalog() re-measures these against Ollama's registry.
MODEL_CATALOG: tuple[ModelSuggestion, ...] = (
    ModelSuggestion("qwen2.5:0.5b", 0.4, "Fastest, runs on almost anything"),
    ModelSuggestion("spaced:0.8b", 0.8, "Voxa's own small brain, the default suggestion"),
    ModelSuggestion("gemma3:1b", 0.8, "Very small, still writes coherently"),
    ModelSuggestion("qwen2.5:1.5b", 1.0, "Very fast, good for low-memory devices"),
    ModelSuggestion("llama3.2:3b", 2.0, "Good balance for laptops without a GPU"),
    ModelSuggestion("qwen3.5:2b", 2.6, "Newer generation, small enough for a laptop"),
    ModelSuggestion("qwen3.5:4b", 3.2, "Newer generation, good on modest hardware"),
    ModelSuggestion("qwen2.5:7b", 4.7, "Strong general-purpose model"),
    ModelSuggestion("llama3.1:8b", 4.9, "Strong general-purpose model"),
    ModelSuggestion("qwen3.5:9b", 6.2, "Newer generation, strong for its size"),
    ModelSuggestion("qwen2.5:14b", 9.0, "Noticeably smarter, wants a mid-range GPU"),
    ModelSuggestion("qwen3.8:27b", 15.7, "Latest generation, wants a 24GB GPU"),
    ModelSuggestion("qwen2.5:32b", 20.0, "High quality, wants a 24GB+ GPU"),
    ModelSuggestion("qwen3.5:35b", 22.3, "Newer generation at the top end, wants 30GB+"),
    ModelSuggestion("llama3.1:70b", 40.0, "Top quality, wants multiple GPUs or a lot of unified memory"),
)

# Extra headroom beyond raw model weights for KV cache, activations, and the
# rest of the OS/desktop, so a suggestion isn't a model that merely fits on
# disk but chokes the moment inference starts.
# How far below the largest model that fits a curated one may be and still
# be preferred to it.
CURATED_PREFERENCE_BAND = 0.10

_HEADROOM_FACTOR = 1.3
_HEADROOM_FLOOR_GB = 1.0

# Task vx33: the measured GPU peaks of each component, in MiB, from
# tools/gpu_budget_probe.py (docs/notes/voxa-3050-budget.md, 2026-12-07, RTX
# 3050): High face 3844, Whisper turbo 2190, Maggie's voice 628, the default
# small brain 737. Every reservation and "min free" gate reads this table -
# the stale hand-rounded shares (face 4.8, Whisper 2.4, voice 2.0 GB) put the
# voice and the brain on the processor although all four fit on the 8 GB card.
# Field run 3 (issue #188, 2026-12-19) added the int8_float16 entry: the peak
# Whisper turbo reaches at the compute type a small card gives it, the figure
# the loader's room gate reads for those cards.
MEASURED_VRAM_MIB = {"face": 3844, "whisper": 2190, "whisper_int8f16": 1331, "voice": 628, "brain_0.8b": 737}

# Headroom for what grows after the measured peak (the brain's KV cache with a
# longer conversation) and for the install-time gates.
MEASURED_HEADROOM = 1.1

# vdict1 (issue #188), field-measured 2026-12-19 on the laptop the issue came
# from (RTX 3050 Ti Laptop 4 GB, desktop on the AMD iGPU): Whisper turbo on
# CUDA with int8_float16 - the compute type a card this size is given
# (transcription._cuda_compute_type) - peaks at 1.2-1.3 GB, against the 2190
# MiB the vx33 probe measured at compute_type=default. The reservation a card
# keeps for Whisper is this figure when the card is small, the table's figure
# when it has room to spare. Field run 3 widened the small-card line to 6 GB:
# the int8 weights and their measured peak are what those cards load with.
WHISPER_INT8_VRAM_MIB = MEASURED_VRAM_MIB["whisper_int8f16"]
SMALL_CARD_VRAM_GB = 6.0

# One margin kept free on the card for the desktop and driver context, once per
# card, not per model: the measured peaks already include each process's own
# overhead. 100 MiB is what the task's two card scenarios need - a 300 MiB
# margin would push Whisper off a 6 GB-free card and the voice and brain back
# onto it, the opposite of the measured budget.
CARD_MARGIN_MIB = 100


def measured_need_gb(component: str, headroom: float = 1.0) -> float:
    """One component's measured peak in GB, with optional headroom."""
    return MEASURED_VRAM_MIB[component] * headroom / 1024.0


# The shares the planner hands out, read from the table above.
FACE_SERVER_VRAM_GB = measured_need_gb("face")
WHISPER_VRAM_GB = measured_need_gb("whisper")


def whisper_vram_reserved_gb(total_vram_gb: float | None = None) -> float:
    """What Whisper keeps on the card, with headroom (vdict1, issue #188).

    A card of 6 GB or less (SMALL_CARD_VRAM_GB) runs Whisper at int8_float16
    and keeps the field-measured int8 peak for it; a card with room to spare
    keeps the vx33 default-compute peak. ``total_vram_gb`` None (the card is
    unknown) keeps the default figure, the conservative one.
    """
    if total_vram_gb is not None and total_vram_gb <= SMALL_CARD_VRAM_GB:
        return WHISPER_INT8_VRAM_MIB * MEASURED_HEADROOM / 1024.0
    return WHISPER_VRAM_GB


def reserved_gpu_gb(face_mode: str, whisper_on_gpu: bool, total_vram_gb: float | None = None) -> float:
    """VRAM the face server and the speech model keep for themselves on the GPU.

    ``total_vram_gb`` is the card's size when it is known: a small card
    (6 GB or less) keeps Whisper's field-measured int8_float16 share (vdict1,
    issue #188) rather than the default-compute peak, so the brain sizing
    beside it is the one this machine can really carry."""
    face = FACE_SERVER_VRAM_GB if face_mode == "live" else 0.0
    whisper = whisper_vram_reserved_gb(total_vram_gb) if whisper_on_gpu else 0.0
    return face + whisper


def _fits(available_gb: float, model: ModelSuggestion) -> bool:
    return available_gb >= model.approx_gb * _HEADROOM_FACTOR + _HEADROOM_FLOOR_GB


# The only Ollama brains a machine without a graphics card is offered. Keep
# these names in the Ollama catalog; bundled GGUF brains are managed separately.
# Issue #144: the default brain (spaced:0.8b, crhy/spaced-0.8b v12.26) leads.
DEFAULT_SUGGESTED_MODEL = "spaced:0.8b"
SMALL_BRAIN_NAMES = (DEFAULT_SUGGESTED_MODEL, "qwen2.5:0.5b", "gemma3:1b", "qwen2.5:1.5b")

# Task vfix11br (issue #144): spaced:0.8b is rhY's own build and is NOT on
# ollama.com - registry.ollama.ai answered 404 for library/spaced, crhy/spaced
# and elated_rhodes/spaced:0.8b on 2026-12-19 - so on the Ollama backend the
# default brain can never be pulled. The recommendation must not promise that
# download: it says the tag is unavailable and names the two ways the brain
# actually arrives (the llama.cpp backend's pinned GGUF release, and the public
# facts tag on Ollama).
DEFAULT_BRAIN_UNAVAILABLE_NOTE = (
    "Not on ollama.com - Voxa's own brain. It ships with the llama.cpp "
    "backend; on Ollama, pull elated_rhodes/spaced:0.8b-facts."
)


def recommended_ollama_entries(suggested: list[str]) -> list[tuple[str, str | None]]:
    """The Ollama model manager's "Recommended Models" rows: (tag, note).

    ``note`` is None for a tag Ollama can pull; the default brain's note is the
    explicit unavailable result (task vfix11br): a chip for it would be an
    impossible download, so the section says what it is and how it arrives.
    """
    return [
        (name, DEFAULT_BRAIN_UNAVAILABLE_NOTE if name == DEFAULT_SUGGESTED_MODEL else None)
        for name in suggested
    ]

# Issue #144: the most a CPU carries comfortably beside the desktop, as a share
# of the machine's RAM. A roomy machine is offered a sensible set, not only the
# tiny brains.
CPU_MODEL_CEILING_SHARE = 0.25


def no_gpu_suggestions(
    catalog: tuple[ModelSuggestion, ...] | None = None,
    ram_gb: float | None = None,
) -> list[ModelSuggestion]:
    """The small brains to offer a machine with no GPU.

    Without a RAM figure: the chosen tiny ladder, in SMALL_BRAIN_NAMES order,
    falling back to the smallest catalog entry when the catalog holds none of
    them, so the summary is never empty. With one (issue #144) the list scales
    with the machine: the default brain leads, then every curated model the
    processor can carry - at most a quarter of the RAM - biggest first.

    Task vrel21 (issue #144): a catalog that holds nothing the processor can
    carry is left honestly empty. Only the built-in ladder's smallest rung
    stands in (the picker is never empty on the machine Voxa ships for, #152);
    a custom catalog's first entry is not necessarily a rung that runs
    anywhere, so it is never promised as a stand-in.
    """
    entries = catalog or MODEL_CATALOG
    by_name = {model.name: model for model in entries}
    if ram_gb is None:
        found = [by_name[name] for name in SMALL_BRAIN_NAMES if name in by_name]
        return found or [entries[0]]
    ceiling = ram_gb * CPU_MODEL_CEILING_SHARE
    fitting = [model for model in entries if model.curated and model.approx_gb <= ceiling]
    default = next((model for model in fitting if model.name == DEFAULT_SUGGESTED_MODEL), None)
    rest = sorted(
        (model for model in fitting if model is not default),
        key=lambda model: model.approx_gb,
        reverse=True,
    )
    result = ([default] if default is not None else []) + rest
    if result:
        return result
    return [entries[0]] if entries is MODEL_CATALOG else []


def default_brain_first(
    suggestions: list[ModelSuggestion],
    *,
    catalog: tuple[ModelSuggestion, ...] | None = None,
    available_gb: float | None = None,
) -> list[ModelSuggestion]:
    """Lead a suggestion list with the default small brain (issue #144).

    spaced:0.8b is what Voxa thinks with by default, so it is the first model
    offered on any machine and the size-ranked ladder follows behind it. A list
    already holding it is reordered, not duplicated.

    Issue #152: it is only ever ADDED from the ladder this list was built from,
    and only when the machine can carry it. Reading the default out of the global
    catalog put a model in front of a filtered custom ladder, and in front of a
    machine whose own sizing had already excluded it, so the picker offered a
    brain this machine could not run. A list the sizing left without the default
    stays exactly as it is; the default is never promised twice over.
    """
    head = [model for model in suggestions if model.name == DEFAULT_SUGGESTED_MODEL]
    if head:
        return head + [model for model in suggestions if model.name != DEFAULT_SUGGESTED_MODEL]
    entries = MODEL_CATALOG if catalog is None else catalog
    entry = next((model for model in entries if model.name == DEFAULT_SUGGESTED_MODEL), None)
    if entry is None or (available_gb is not None and not _fits(available_gb, entry)):
        return list(suggestions)
    return [entry, *suggestions]


def suggest_models(
    available_gb: float,
    *,
    limit: int = 3,
    catalog: tuple[ModelSuggestion, ...] | None = None,
    reserved_gb: float = 0.0,
) -> list[ModelSuggestion]:
    """Return up to ``limit`` catalog models that fit in ``available_gb`` minus
    ``reserved_gb`` (VRAM other components keep), best first."""
    entries = catalog or MODEL_CATALOG
    usable_gb = max(available_gb - reserved_gb, 0.0)
    fitting = [model for model in entries if _fits(usable_gb, model)]
    if not fitting:
        return [entries[0]]
    ranked = sorted(fitting, key=lambda model: model.approx_gb, reverse=True)
    best = ranked[0]
    if not best.curated:
        # Size stands in for quality, which is fine for a handful of chosen
        # models and poor once discovery fills the list with near-identical
        # ones: a tenth of a gigabyte should not decide that an automatically
        # found model beats a deliberately chosen one. A curated model within
        # a short reach of the largest that fits takes the top slot instead.
        reach = best.approx_gb * (1 - CURATED_PREFERENCE_BAND)
        preferred = next(
            (model for model in ranked if model.curated and model.approx_gb >= reach), None
        )
        if preferred is not None:
            ranked.remove(preferred)
            ranked.insert(0, preferred)
    return ranked[:limit]


def detect_gpu_vram_gb(sysfs_base: Path = Path("/sys/class/drm")) -> float | None:
    """Best-effort total VRAM in GB for the most capable GPU, or None if undetectable.

    Reads the per-card listing below and takes the largest card, which is what
    this figure always meant: the most VRAM a single model can be sized against.
    """
    totals = [
        device.total_vram_gb
        for device in detect_gpu_devices(sysfs_base)
        if device.total_vram_gb is not None
    ]
    return max(totals) if totals else None


# Inside the Flatpak the host does not expose nvidia-smi, so hardware.py
# prefers the copy bundled at /app/lib/nvml when present and falls back to
# whatever ``nvidia-smi`` is on the PATH (the non-Flatpak dev case).
_BUNDLED_NVIDIA_SMI = Path("/app/lib/nvml/nvidia-smi")

# The Flatpak marker every Voxa build runs under; the repo uses the same check
# (mail.py, apps.py) to know when a host program has to be reached through
# ``flatpak-spawn``.
IN_FLATPAK = os.path.exists("/.flatpak-info")


def _nvidia_smi_command() -> str:
    return str(_BUNDLED_NVIDIA_SMI) if _BUNDLED_NVIDIA_SMI.exists() else "nvidia-smi"


def _run_nvidia_smi(query_args: tuple[str, ...]) -> subprocess.CompletedProcess | None:
    """One nvidia-smi query: the bundled copy first, the host's copy second.

    Task vdict6 (crhy/voxa#188): the bundle's NVML (610.57.04, Spaced Linux)
    does not match every host driver - on the field laptop it failed and the
    NVIDIA card came back with no memory figures at all, which is how an AMD
    iGPU ended up the only readable card. Inside the Flatpak the host's own
    nvidia-smi always matches the host driver, so it is the second try; on a
    machine without the Flatpak there is no host to reach and the single try
    stands. None when nothing could be run, which keeps the caller's
    "card unreadable" path rather than inventing a card.
    """
    commands: list[list[str]] = [[_nvidia_smi_command(), *query_args]]
    if IN_FLATPAK:
        commands.append(["flatpak-spawn", "--host", "--directory=/", "nvidia-smi", *query_args])
    for command in commands:
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=5.0, check=True)
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _nvidia_vram_gb() -> float | None:
    result = _run_nvidia_smi(("--query-gpu=memory.total", "--format=csv,noheader,nounits"))
    if result is None:
        return None
    try:
        values = [float(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except ValueError:
        return None
    if not values:
        return None
    return max(values) / 1024.0


def _rocm_vram_gb() -> float | None:
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    totals = [int(value) for value in re.findall(r'"VRAM Total Memory \(B\)":\s*"?(\d+)"?', result.stdout)]
    if not totals:
        return None
    return max(totals) / (1024.0**3)


def _sysfs_amdgpu_vram_gb(base: Path = Path("/sys/class/drm")) -> float | None:
    """Largest card readable straight from sysfs, for a machine with no GPU tool."""
    totals = [device.total_vram_gb for device in _sysfs_amdgpu_devices(base) if device.total_vram_gb is not None]
    return max(totals) if totals else None


# --- Which card to put Voxa's brain on (crhy/voxa#113) --------------------
#
# Everything above collapses the machine's cards into one number, which is
# enough to size a model but useless for choosing a card: with two cards
# "the GPU" is ambiguous, and #113 is precisely about Voxa taking a card the
# other workload is not holding. ``detect_gpu_devices`` keeps them apart, one
# entry per card, with the index each backend addresses it by. The single-value
# probes above stay in place (now reading the same listing) so the model
# suggestions, the window's gauge and their tests behave as they always did.


@dataclass(slots=True, frozen=True)
class GpuDevice:
    """One graphics card: how the backends name it, how big it is, how busy."""

    index: int
    # "nvidia", "amd", "intel", or "gpu" when the vendor cannot be read.
    vendor: str
    name: str
    total_vram_gb: float | None
    used_vram_gb: float | None
    utilization_percent: float | None
    # What ``Settings.gpu_device`` stores and what the status line says out loud.
    # The vendor is part of it because GPU 0 on the Nvidia side and GPU 0 on the
    # AMD side are different cards, and a saved choice has to survive a reboot
    # into the other tool's listing.
    device_id: str
    # The card's PCI address when sysfs knows it (``0000:01:00.0``), None
    # otherwise. Task vdict6 (crhy/voxa#188): the backends number the NVIDIA
    # cards by PCI bus order, and the mixed listing's position is not that
    # number, so the bus id is what orders one vendor's cards for the ordinal
    # ``backend_ordinals`` computes. The sysfs probe fills it; the tool probes
    # leave it None because their own listing order already is PCI order.
    pci_bus_id: str | None = None


def _gpu_device(
    vendor: str,
    index: int,
    name: str,
    total_gb: float | None = None,
    used_gb: float | None = None,
    utilization: float | None = None,
    bus_id: str | None = None,
) -> GpuDevice:
    """Build one card entry; the id is always derived, never typed by hand."""
    return GpuDevice(
        index=index,
        vendor=vendor,
        name=name,
        total_vram_gb=total_gb,
        used_vram_gb=used_gb,
        utilization_percent=utilization,
        device_id=f"{vendor}:{index}",
        pci_bus_id=bus_id,
    )


def _number_or_none(text: object) -> float | None:
    """Parse one figure out of a GPU tool's output.

    ``nvidia-smi`` writes "[N/A]" for memory on cards it cannot read, and
    ``rocm-smi`` quotes its byte counts, so anything that is not a number
    becomes None rather than a zero: a card of unknown size must not look
    empty, it must look unknown.
    """
    try:
        return float(str(text).strip().strip("[]"))
    except (TypeError, ValueError):
        return None


# sysfs vendor ids, mapped to the vendor token ``device_id`` uses.
_DRM_VENDORS = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}
# Vendor token to the words the app shows (and ``detect_graphics_adapter`` returns).
_GPU_VENDOR_NAMES = {"amd": "AMD GPU", "nvidia": "NVIDIA GPU", "intel": "Intel integrated GPU"}


def _vendor_words(vendor: str) -> str:
    return _GPU_VENDOR_NAMES.get(vendor, "GPU")


def _nvidia_devices() -> list[GpuDevice]:
    """One line per card from nvidia-smi: index, name, memory total/used, use %."""
    result = _run_nvidia_smi(
        ("--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    )
    if result is None:
        return []
    devices: list[GpuDevice] = []
    for position, line in enumerate(result.stdout.splitlines()):
        parts = [part.strip() for part in line.split(",")]
        if not parts or not parts[0]:
            continue
        if len(parts) >= 5:
            # The three figures are read from the end of the line because a
            # card name containing a comma shifts everything after it.
            index_text, name = parts[0], ", ".join(parts[1:-3]) or "GPU"
            total_mib, used_mib, utilization = parts[-3:]
        elif len(parts) == 1:
            # A one-figure answer is this module's older memory.total reading
            # (``_nvidia_vram_gb`` asks for that field alone), so the figure is
            # the card's total and its position in the listing is its index.
            index_text, name, total_mib, used_mib, utilization = str(position), "GPU", parts[0], "", ""
        else:
            continue
        try:
            index = int(index_text)
        except ValueError:
            continue
        total_gb = _number_or_none(total_mib)
        used_gb = _number_or_none(used_mib)
        utilization_percent = _number_or_none(utilization)
        devices.append(
            _gpu_device(
                "nvidia",
                index,
                name,
                total_gb / 1024.0 if total_gb is not None else None,
                used_gb / 1024.0 if used_gb is not None else None,
                utilization_percent,
            )
        )
    return devices


def _rocm_devices() -> list[GpuDevice]:
    """One entry per card from rocm-smi's VRAM JSON, in the order it lists them."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []
    devices: list[GpuDevice] = []
    for entry in payload.values():
        if not isinstance(entry, dict):
            continue
        total_b = _number_or_none(entry.get("VRAM Total Memory (B)"))
        used_b = _number_or_none(entry.get("VRAM Total Used Memory (B)"))
        devices.append(
            _gpu_device(
                "amd",
                len(devices),
                "AMD GPU",
                total_b / (1024.0**3) if total_b is not None else None,
                used_b / (1024.0**3) if used_b is not None else None,
            )
        )
    return devices


def _drm_card_number(path: Path) -> int | None:
    """The card number of a sysfs entry, or None for the display links.

    ``/sys/class/drm`` holds ``card0`` next to ``card0-HDMI-1`` entries that
    point at the same card; counting those twice would invent a card.
    """
    match = re.fullmatch(r"card(\d+)", path.name)
    return int(match.group(1)) if match else None


# A PCI address as sysfs spells it: domain, bus, device, function.
_PCI_BUS_ID = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d")


def _pci_bus_id(device_dir: Path) -> str | None:
    """The card's PCI address from its sysfs device link, or None.

    ``/sys/class/drm/cardN/device`` is a symlink to the card's PCI address
    (``.../0000:01:00.0``). Task vdict6 (crhy/voxa#188) needs it because the
    mixed listing is ordered by card number while the backends number one
    vendor's cards by PCI bus order, and the two orders are not the same on a
    machine whose cards are not laid out in card-number order. A throwaway
    directory (the tests' sysfs fixture) is not a symlink and reads as None.
    """
    name = Path(os.path.realpath(device_dir)).name.lower()
    return name if _PCI_BUS_ID.fullmatch(name) else None


def _sysfs_amdgpu_devices(base: Path = Path("/sys/class/drm")) -> list[GpuDevice]:
    """Cards read straight from sysfs when no GPU tool is installed.

    The index is the card's position in this listing, which is the order the
    backends number their own cards in; the card number in the path only keeps
    the listing stable.
    """
    numbered = [(number, card) for card in base.glob("card*") if (number := _drm_card_number(card)) is not None]
    devices: list[GpuDevice] = []
    for _, card in sorted(numbered, key=lambda pair: pair[0]):
        device_dir = card / "device"
        vendor = _DRM_VENDORS.get(_read_sysfs(device_dir / "vendor").strip().lower(), "gpu")
        name = _read_sysfs(device_dir / "name").strip() or _vendor_words(vendor)
        total_b = _number_or_none(_read_sysfs(device_dir / "mem_info_vram_total"))
        used_b = _number_or_none(_read_sysfs(device_dir / "mem_info_vram_used"))
        devices.append(
            _gpu_device(
                vendor,
                len(devices),
                name,
                total_b / (1024.0**3) if total_b is not None else None,
                used_b / (1024.0**3) if used_b is not None else None,
                bus_id=_pci_bus_id(device_dir),
            )
        )
    return devices


def _read_sysfs(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


def detect_gpu_devices(sysfs_base: Path = Path("/sys/class/drm")) -> list[GpuDevice]:
    """Every graphics card this machine has, best effort, never raising.

    Returns ``[]`` when nothing is found, so the caller can say honestly that
    the machine has no card rather than guessing one. Each probe is a single
    subprocess call (or a directory walk), cheap enough to re-run when the
    choice has to be made again.
    """
    for probe in (_nvidia_devices, _rocm_devices):
        devices = probe()
        if devices:
            return devices
    return _sysfs_amdgpu_devices(sysfs_base)


def compute_app_gpu_index(pid: int) -> int | None:
    """Which card a running process is really using, best effort, never raising.

    ``nvidia-smi --query-compute-apps`` lists the processes holding a card by
    their PCI bus id and ``--query-gpu`` lists the cards by the same id, so the
    two listings are joined on the bus. None when there is no card tool, no such
    process, or the answer cannot be read: a caller that cannot place a process
    must leave it alone rather than guess at a card.
    """
    if pid <= 0:
        return None
    try:
        apps = subprocess.run(
            [_nvidia_smi_command(), "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        cards = subprocess.run(
            [_nvidia_smi_command(), "--query-gpu=index,gpu_bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    by_bus: dict[str, int] = {}
    for line in cards.stdout.splitlines():
        index_text, _, bus = line.partition(",")
        key = _bus_key(bus)
        if index_text.strip().isdigit() and key:
            by_bus[key] = int(index_text.strip())
    for line in apps.stdout.splitlines():
        pid_text, _, bus = line.partition(",")
        if pid_text.strip() != str(pid):
            continue
        index = by_bus.get(_bus_key(bus))
        if index is not None:
            return index
    return None


def _bus_key(value: str) -> str:
    """A PCI bus id reduced to the part both queries agree on.

    The same card is spelled "00000000:01:00.0" in one listing and "01:00.0" in
    the other, so the PCI domain is dropped and bus, device and function are
    what is compared.
    """
    parts = [part.strip() for part in value.strip().split(":") if part.strip()]
    return ":".join(parts[-2:])


def _free_vram_gb(device: GpuDevice, reserved_gb: float) -> float | None:
    """VRAM left on a card once what is loaded on it and ``reserved_gb`` are
    subtracted; None when the card's size cannot be read at all."""
    if device.total_vram_gb is None:
        return None
    return device.total_vram_gb - (device.used_vram_gb or 0.0) - reserved_gb


def pick_brain_device(
    devices: list[GpuDevice],
    *,
    reserved_gb: float,
    busy: set[str] | None = None,
) -> tuple[GpuDevice | None, str]:
    """Choose the card Voxa's brain runs on, and say why in plain words.

    ``reserved_gb`` comes from ``reserved_gpu_gb``: what the High face server
    and Whisper keep for themselves. ``busy`` names the cards another workload
    is holding - the big coding model rhY leaves running while Voxa works - and
    those are skipped so Voxa's small brain lands on a card of its own.

    The reason is returned because it is spoken out loud and because a wrong
    guess has to stay visible: a machine with one card cannot be split, and
    saying so is better than pretending the split happened.
    """
    devices = list(devices)
    busy = busy or set()
    if not devices:
        return None, "this machine has no graphics card, so Voxa's brain runs on the processor"

    if len(devices) == 1:
        return devices[0], "this machine has one GPU, Voxa will share it"

    free = {device.device_id: _free_vram_gb(device, reserved_gb) for device in devices}
    free_cards = [device for device in devices if device.device_id not in busy]
    if not free_cards:
        return None, "every graphics card here is already held by another workload, so Voxa has none to take"

    measured = [device for device in free_cards if free[device.device_id] is not None]
    if not measured:
        # Nothing about the cards' memory is readable: take the first free one
        # and say the choice is a guess instead of implying it was measured.
        chosen = free_cards[0]
        return chosen, f"GPU {chosen.index} is nobody else's card, but this machine's memory figures could not be read"

    fitting = [device for device in measured if free[device.device_id] > 0]
    if not fitting:
        return None, (
            "no card has room left once the face and the speech model keep their share, "
            "so Voxa's brain stays off the graphics cards"
        )

    chosen = max(fitting, key=lambda device: (free[device.device_id], -device.index))
    parts = [f"GPU {chosen.index} is the card nobody is using with the most room left"]
    held = [device for device in devices if device.device_id in busy]
    if held:
        parts.append(f"GPU {held[0].index} is left to the other workload")
    room = free[chosen.device_id]
    parts.append(f"{room:.1f} of {chosen.total_vram_gb:.0f} GB free on it")
    return chosen, "; ".join(parts)


# A card holding more than this much memory belongs to another workload - the
# big coding model rhY leaves running while Voxa works. It is a reading, not
# a certainty: the same figure covers Voxa's own model once she has started,
# which is why moving her off a card treats the card she is on as free.
BUSY_VRAM_GB = 1.0


def busy_devices(devices: list[GpuDevice]) -> set[str]:
    """The ids of cards that already hold a workload, for ``pick_brain_device``.

    Only cards with a memory reading can be judged: a machine whose tools
    report no usage has nothing to skip, which beats inventing a busy card.
    """
    return {device.device_id for device in devices if (device.used_vram_gb or 0.0) >= BUSY_VRAM_GB}


# Task vx04: with Strata loaded the cards here hold only a few hundred MiB each
# (measured: 287 and 261 MiB), and a small brain whose layers Ollama cannot fit
# spends its loads thrashing and aborting. The decision is made before loading:
# the model rides on the GPU only when some card holds it with headroom, and
# the headroom is 1.3x the weights (hardware.py's own fit rule) plus a fixed
# margin for the KV cache and whatever else starts beside it.
SMALL_BRAIN_GPU_HEADROOM = 1.3
SMALL_BRAIN_GPU_MARGIN_BYTES = 768 * 1024 * 1024

# Task vx06: a server deciding which card to hand to Ollama has not loaded the
# model and cannot ask Ollama's own list yet, so the default small brain's own
# size (spaced:0.8b-facts, measured 777 MiB in task vx04) is the stand-in for
# "can this machine hold a small brain at all". A larger brain is corrected by
# the per-request vx04 decision once the model is running.
SMALL_BRAIN_DEFAULT_BYTES = 777 * 1024 * 1024


def small_brain_on_gpu(
    model_bytes: int,
    free_vram_bytes_per_card: tuple[int | None, ...],
    margin_bytes: int = SMALL_BRAIN_GPU_MARGIN_BYTES,
) -> bool:
    """True only when some card has ``model_bytes`` * 1.3 + ``margin_bytes`` free.

    A card whose free VRAM cannot be read (None) is not a card with room; an
    empty listing means no card at all, which is CPU too.
    """
    needed = model_bytes * SMALL_BRAIN_GPU_HEADROOM + margin_bytes
    return any(free is not None and free >= needed for free in free_vram_bytes_per_card)


def small_brain_need_bytes(model_bytes: int | None = None) -> int:
    """The video memory the small brain wants, in bytes (task vx33).

    The default brain is sized from its measured peak (737 MiB, the table
    above) with headroom for the KV cache a longer conversation adds; a chosen
    brain larger than that is sized from its own file size, never from the
    0.8b number. ``None`` means the default brain.
    """
    measured = MEASURED_VRAM_MIB["brain_0.8b"] * 1024 * 1024
    size = measured if model_bytes is None else max(model_bytes, measured)
    return int(size * MEASURED_HEADROOM)


def small_brain_need_gb(model_bytes: int | None = None) -> float:
    """The video memory the small brain wants, in GB (task vx32's chosen-card
    check and the plan's brain share, in the unit the card figures are read in).
    """
    return small_brain_need_bytes(model_bytes) / (1024.0**3)


def free_gpu_vram_bytes(devices: list[GpuDevice] | None = None) -> tuple[int | None, ...]:
    """The VRAM free on each card right now, in bytes; None for a card that
    reports no memory figures at all. Cheap enough to re-read per request:
    other workloads (Strata) come and go between turns."""
    cards = detect_gpu_devices() if devices is None else devices
    free: list[int | None] = []
    for device in cards:
        gb = _free_vram_gb(device, 0.0)
        free.append(None if gb is None else int(gb * (1024.0**3)))
    return tuple(free)


def card_with_most_free_vram(devices: list[GpuDevice] | None = None) -> int | None:
    """The ``nvidia-smi`` index of the card with the most VRAM free right now.

    Task vx06: with Strata on one card and the brain wanted on another, the
    busiest card is the wrong thing to look at - the card with room is. Returns
    None when the choice cannot be known: no card at all, or a machine whose
    tools report no memory figures for any card. A card reporting nothing is
    skipped rather than guessed at; ties fall to the lower index.
    """
    cards = detect_gpu_devices() if devices is None else devices
    chosen_index: int | None = None
    chosen_free: int | None = None
    for device in cards:
        gb = _free_vram_gb(device, 0.0)
        if gb is None:
            continue
        free = int(gb * (1024.0**3))
        if chosen_free is None or free > chosen_free:
            chosen_free = free
            chosen_index = device.index
    return chosen_index


# Task vdict6 (crhy/voxa#188): the mixed listing ``detect_gpu_devices`` returns
# is ordered by card number, but CTranslate2, ``CUDA_VISIBLE_DEVICES`` and
# llama.cpp's ``--main-gpu`` address an NVIDIA card by its position among the
# NVIDIA cards in PCI bus order. On the field laptop (AMD iGPU + RTX 3050 Ti)
# the sysfs fallback puts the NVIDIA card at listing index 1 while CUDA knows
# it only as cuda:0 - and the old code handed the mixed index to CTranslate2,
# which failed to load and dropped Whisper onto the processor in silence.


def backend_ordinals(devices: list[GpuDevice], vendor: str) -> dict[int, int]:
    """Map one vendor's listing positions to the ordinals its backend uses.

    The result says "the card at listing index N is backend ordinal M for
    this vendor": NVIDIA's is the CUDA device number, AMD's the HIP one. The
    cards of a vendor are ordered by PCI bus id where sysfs read one and by
    listing position otherwise (the tool probes already list in PCI order);
    an empty dict means the vendor has no card on this machine.
    """
    same_vendor = [device for device in devices if device.vendor == vendor]
    ordered = sorted(same_vendor, key=lambda device: (device.pci_bus_id or "", device.index))
    return {device.index: ordinal for ordinal, device in enumerate(ordered)}


def cuda_card_with_most_free_vram(devices: list[GpuDevice] | None = None) -> tuple[int, GpuDevice] | None:
    """The CUDA ordinal of the NVIDIA card with the most free VRAM, and the card.

    Task vdict6 (crhy/voxa#188): only the NVIDIA cards are considered - an
    AMD or Intel card is not a CUDA device, whatever its memory figures say -
    and the answer is the card's CUDA ordinal, never its position in the
    mixed listing. Measured cards compete on free VRAM, ties to the lower
    ordinal; when no NVIDIA card's memory can be read the first one is
    returned as "unknown, try it" rather than losing the machine to a card
    that reads nothing. None when the machine has no NVIDIA card at all.
    """
    cards = list(detect_gpu_devices() if devices is None else devices)
    ordinals = backend_ordinals(cards, "nvidia")
    if not ordinals:
        return None
    chosen: tuple[int, GpuDevice] | None = None
    chosen_free: float | None = None
    for device in cards:
        if device.vendor != "nvidia":
            continue
        ordinal = ordinals[device.index]
        free = None if device.total_vram_gb is None else device.total_vram_gb - (device.used_vram_gb or 0.0)
        if free is None:
            if chosen is None:
                chosen = (ordinal, device)
            continue
        if chosen_free is None or free > chosen_free:
            chosen_free = free
            chosen = (ordinal, device)
    return chosen


def find_card(devices: list[GpuDevice], device_id: str) -> GpuDevice | None:
    """The card a launch-facing id names, or None.

    ``resolve_brain_device`` answers in "<vendor>:<backend ordinal>" (task
    vdict6), which on a mixed listing is not the card's ``device_id``: the
    vendor scopes the search and the ordinal picks that vendor's card in
    backend order. A bare ordinal (what ``CUDA_VISIBLE_DEVICES`` and
    ``--main-gpu`` carry, no vendor attached) is read as an NVIDIA one first,
    because every card Voxa numbers that way is a CUDA card, and falls back
    to the listing position on a machine without one.
    """
    text = str(device_id).strip()
    parsed = parse_device_id(text)
    if parsed is not None:
        vendor, ordinal = parsed
    else:
        if not text.isdigit():
            return None
        return find_card(devices, f"nvidia:{text}") or next(
            (device for device in devices if device.index == int(text)), None
        )
    ordinals = backend_ordinals(devices, vendor)
    return next(
        (device for device in devices if device.vendor == vendor and ordinals.get(device.index) == ordinal),
        None,
    )


def parse_device_id(value: str) -> tuple[str, int] | None:
    """Split a saved card id ("nvidia:1") into vendor token and index.

    None for "auto", "cpu" and for anything malformed, which is how a stale
    or hand-edited setting is recognised without a second table of rules.
    """
    vendor, separator, index_text = str(value).strip().casefold().partition(":")
    if not separator or not vendor.isalnum() or not index_text.isdigit() or vendor in {"cpu", "auto"}:
        return None
    return vendor, int(index_text)


def resolve_brain_device(
    saved: str,
    devices: list[GpuDevice],
    *,
    reserved_gb: float,
    busy: set[str] | None = None,
) -> tuple[str, str]:
    """Turn the saved choice into what to launch with, plus the reason said aloud.

    This is the one place that knows what Voxa will really do, so both the
    launch (``server.py``) and the spoken status ask it. A saved card that is
    not in this machine today becomes "auto" rather than failing to start, and
    the reason says the saved card was not found: hardware changes between
    launches, so the choice is re-read every time instead of being repaired
    in the settings.

    "auto" launches with no card named at all - the backend keeps its own
    pick - but the reason still says which card ``pick_brain_device`` would
    take, because that is the card Voxa moves to when the user says to put
    her on the other one.

    The card id returned for a chosen card is the backend-facing one
    (task vdict6, crhy/voxa#188): "<vendor>:<backend ordinal>", the number
    ``CUDA_VISIBLE_DEVICES``, ``--main-gpu`` and CTranslate2 address the card
    by. On a single-vendor machine that is the saved id unchanged; on a mixed
    listing it is renumbered into the vendor's own order, because the saved
    id names a position in the mixed listing the backends do not share.
    """
    choice = str(saved or "").strip().casefold()
    if choice == "cpu":
        if not devices:
            return "cpu", "you asked for the processor, and this machine has no graphics card anyway"
        return "cpu", "you asked Voxa to keep her brain on the processor"

    parsed = parse_device_id(choice)
    if parsed is not None:
        wanted = f"{parsed[0]}:{parsed[1]}"
        found = next((device for device in devices if device.device_id == wanted), None)
        if found is not None:
            # Task vx32: a chosen card that cannot hold the small brain with
            # room to spare is not a card to move her onto - the brain stays on
            # the processor and the reason says so. A card whose memory cannot
            # be read is still taken: the user named it.
            free_gb = None if found.total_vram_gb is None else found.total_vram_gb - (found.used_vram_gb or 0.0)
            if free_gb is not None and free_gb < small_brain_need_gb():
                return "cpu", (
                    f"GPU {found.index} has only {free_gb:.1f} GB free, so the small brain "
                    "cannot fit with room to spare and stays on the processor"
                )
            ordinals = backend_ordinals(devices, found.vendor)
            ordinal = ordinals.get(found.index)
            backend_id = f"{found.vendor}:{ordinal}" if ordinal is not None else found.device_id
            return backend_id, f"you chose GPU {found.index}, a {_vendor_words(found.vendor)} card"
        return "auto", f"the saved card {wanted} is not in this machine today, so the backend picks the card"

    chosen, reason = pick_brain_device(devices, reserved_gb=reserved_gb, busy=busy)
    return "auto", reason


def describe_device(device: GpuDevice | None) -> str:
    """One card, in the words used in the status line and the logs."""
    if device is None:
        return "no graphics card"
    parts = [f"GPU {device.index}", device.name or _vendor_words(device.vendor)]
    if device.total_vram_gb is None:
        parts.append("memory unknown")
    else:
        parts.append(f"{device.total_vram_gb:.0f} GB")
        used = device.used_vram_gb
        parts.append(f"{used:.1f} GB in use" if used else "nothing on it")
    return ", ".join(parts)


# Task vx33: the voice's share is its measured peak (628 MiB), read from the
# table above. The voice server's own runtime floor (voice_server.py's
# MIN_CUDA_FREE_GB, 2.0 GB, pinned by vx19) stays where it is: a card the plan
# gives the voice but the server will not take simply runs it on the processor,
# as before.
VOICE_SERVER_VRAM_GB = measured_need_gb("voice")


@dataclass(frozen=True, slots=True)
class VoxaGpuPlan:
    """Where each piece of Voxa's GPU work runs, from one card choice.

    ``card`` is the one card everything follows - None when nothing can: the
    processor was asked for, no card exists, or no card's memory can be read.
    Each component is that card when its share still fits in what is left, and
    None when it falls back to the processor. ``reason`` says why the card was
    chosen; ``notes`` say, in plain words, why each piece fell back.
    """

    card: GpuDevice | None
    face: GpuDevice | None
    whisper: GpuDevice | None
    voice: GpuDevice | None
    brain: GpuDevice | None
    reason: str
    notes: tuple[str, ...] = ()


def resolve_voxa_card(saved: str, devices: list[GpuDevice]) -> tuple[GpuDevice | None, str]:
    """The one card all of Voxa's GPU work follows, and the reason said aloud.

    "cpu" names the processor; anything that parses as a card id names one card.
    "auto" takes the card with the most VRAM free right now, so with the big
    coding model filling one card, Voxa lands on the other (task vx32: the
    3050 while Strata holds the 4070). A saved card that is not in this machine
    today falls back to auto and says so: hardware changes between launches.
    """
    devices = list(devices)
    if not devices:
        return None, "this machine has no graphics card, so Voxa's GPU work runs on the processor"
    choice = str(saved or "").strip().casefold()
    if choice == "cpu":
        return None, "you asked Voxa to keep her graphics work on the processor"
    prefix = ""
    parsed = parse_device_id(choice)
    if parsed is not None:
        wanted = f"{parsed[0]}:{parsed[1]}"
        found = next((device for device in devices if device.device_id == wanted), None)
        if found is not None:
            return found, f"you chose GPU {found.index}, a {_vendor_words(found.vendor)} card"
        prefix = f"the saved card {wanted} is not in this machine today, so "
    measured = [device for device in devices if _free_vram_gb(device, 0.0) is not None]
    if not measured:
        return None, "this machine's graphics memory could not be read, so Voxa keeps her GPU work on the processor"
    chosen = max(measured, key=lambda device: (_free_vram_gb(device, 0.0) or 0.0, -device.index))
    free = _free_vram_gb(chosen, 0.0) or 0.0
    return chosen, f"{prefix}GPU {chosen.index} has the most room free ({free:.1f} of {chosen.total_vram_gb:.0f} GB)"


def plan_gpu_work(
    saved: str,
    devices: list[GpuDevice],
    *,
    face_mode: str = "prerendered",
    brain_bytes: int | None = None,
) -> VoxaGpuPlan:
    """One card choice, split into what each piece of Voxa's GPU work gets.

    The shares are handed out in the order that keeps the conversation alive -
    the High face and speech recognition first (rhY 2026-12-07: "with the local
    speech model AND High faces"), then the voice, then the small brain. Each
    share is the component's measured peak from ``MEASURED_VRAM_MIB`` (task
    vx33), and the card keeps ``CARD_MARGIN_MIB`` free for the desktop. A piece
    whose share does not fit in what is left of the card runs on the processor,
    and the note says why (task vx32: never move a model to a card that lacks
    the room).
    """
    card, reason = resolve_voxa_card(saved, devices)
    if card is None:
        return VoxaGpuPlan(None, None, None, None, None, reason)
    if card.total_vram_gb is None:
        return VoxaGpuPlan(
            None,
            None,
            None,
            None,
            None,
            f"GPU {card.index}'s memory could not be read, so Voxa keeps her GPU work on the processor",
        )
    free = card.total_vram_gb - (card.used_vram_gb or 0.0) - CARD_MARGIN_MIB / 1024.0
    notes: list[str] = []

    def take(needed_gb: float) -> bool:
        nonlocal free
        if free >= needed_gb:
            free -= needed_gb
            return True
        return False

    face = card if face_mode == "live" and take(FACE_SERVER_VRAM_GB) else None
    if face_mode == "live" and face is None:
        notes.append(
            f"the High face needs about {FACE_SERVER_VRAM_GB:.1f} GB of video memory and "
            f"GPU {card.index} has {free:.1f} GB free, so the face stays off the card"
        )
    whisper = card if take(WHISPER_VRAM_GB) else None
    if whisper is None:
        notes.append(
            f"speech recognition needs about {WHISPER_VRAM_GB:.1f} GB of video memory and "
            f"GPU {card.index} has {free:.1f} GB free, so it runs on the processor"
        )
    voice = card if take(VOICE_SERVER_VRAM_GB) else None
    if voice is None:
        notes.append(
            f"the local voice needs about {VOICE_SERVER_VRAM_GB:.1f} GB of video memory and "
            f"GPU {card.index} has {free:.1f} GB free, so it runs on the processor"
        )
    need_gb = small_brain_need_gb(brain_bytes)
    brain = card if take(need_gb) else None
    if brain is None:
        # Issue #144: the note says why the brain fell back and offers the fix.
        notes.append(
            f"the small brain needs about {need_gb:.1f} GB of video memory and "
            f"GPU {card.index} has {free:.1f} GB free, so it runs on the processor - "
            "free a card or pick a smaller model"
        )
    return VoxaGpuPlan(card, face, whisper, voice, brain, reason, tuple(notes))


# The words the status line uses for each piece, in the order they are listed.
_PLAN_COMPONENTS = (
    ("face", "High face"),
    ("whisper", "speech recognition"),
    ("voice", "voice"),
    ("brain", "the small brain"),
)


def card_label(device: GpuDevice | None) -> str:
    """A card's name without the vendor marketing prefix, for the status line
    and the spoken notes; ``None`` is the processor, named the same way."""
    if device is None:
        return "the processor"
    name = (device.name or _vendor_words(device.vendor)).strip()
    for prefix in ("NVIDIA GeForce ", "AMD Radeon ", "Intel "):
        if name.casefold().startswith(prefix.casefold()):
            name = name[len(prefix):].strip()
            break
    return name or f"GPU {device.index}"


def _join_words(items: list[str]) -> str:
    """List items the way a sentence does: "a and b", "a, b and c"."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def gpu_plan_status(plan: VoxaGpuPlan, *, face_running: bool, voice_running: bool) -> str:
    """One plain line: what runs where now, and why anything fell back.

    ``face_running`` is whether the High face server is being started at all
    (the "live" face mode); ``voice_running`` is whether a local voice is
    chosen. A piece that is not running is not listed. The face server has no
    processor path: when its share does not fit, the note says it stays off the
    card (Medium stands in) instead of listing it under the processor.
    """
    on_card: list[str] = []
    on_cpu: list[str] = []
    if face_running and plan.face is not None:
        on_card.append("High face")
    if plan.whisper is not None:
        on_card.append("speech recognition")
    else:
        on_cpu.append("speech recognition")
    if voice_running:
        if plan.voice is not None:
            on_card.append("voice")
        else:
            on_cpu.append("voice")
    if plan.brain is not None:
        on_card.append("the small brain")
    else:
        on_cpu.append("the small brain")
    line = ""
    if on_card:
        line = f"{_join_words(on_card)} on {card_label(plan.card)}"
    if on_cpu:
        part = f"{_join_words(on_cpu)} on the processor"
        line = f"{line}; {part}" if line else part
    if plan.notes:
        line = f"{line} — {'; '.join(plan.notes)}"
    return line


def detect_system_ram_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    try:
        with meminfo_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return kib / (1024.0**2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def detect_graphics_adapter(sysfs_base: Path = Path("/sys/class/drm")) -> str | None:
    """Describe a graphics adapter even when it has no dedicated VRAM counter.

    Read from sysfs only, exactly as before: this answer names the machine's
    adapter, it does not pick one, and it must not depend on a GPU tool being
    installed.
    """
    devices = _sysfs_amdgpu_devices(sysfs_base)
    return _vendor_words(devices[0].vendor) if devices else None


# --- Picking a card (crhy/voxa#9) -------------------------------------------
#
# Everything above collapses the machine's cards into one number, which is
# enough to size a model but useless for choosing a card: two cards with
# different VRAM look identical. ``detect_gpus`` keeps them apart instead, one
# entry per card, with the index the backends address them by. The single-value
# probes stay untouched so their byte-compatible behaviour is unchanged.
#
# The index is the card's position in the tool's own listing, which is what
# Ollama's ``CUDA_VISIBLE_DEVICES`` and llama.cpp's ``--device cuda:N`` expect
# for Nvidia cards. Cards found through rocm-smi or sysfs are listed so the
# choice can be saved and shown, but the CUDA-based hand-off only steers
# Nvidia cards; the AMD-specific plumbing stays open (docs/notes/voxa-gpu-choice.md).


@dataclass(slots=True, frozen=True)
class Gpu:
    """One graphics card, as the Preferences list shows it."""

    index: int
    label: str
    vram_gb: float | None


def detect_gpus(sysfs_base: Path = Path("/sys/class/drm")) -> tuple[Gpu, ...]:
    """List every graphics card this machine has, best effort, never raising.

    Returns ``()`` when nothing is found, so the Preferences row offers only
    "Automatic" and "Processor only" rather than a card that cannot be picked.
    """
    for probe in (_nvidia_gpus, _rocm_gpus):
        cards = probe()
        if cards:
            return cards
    return _sysfs_amdgpus(sysfs_base)


def _nvidia_gpus() -> tuple[Gpu, ...]:
    """One line per card from nvidia-smi: index, name, memory in MiB."""
    try:
        result = subprocess.run(
            [
                _nvidia_smi_command(),
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    cards: list[Gpu] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        name = ", ".join(parts[1:-1]) or "GPU"
        vram_gb: float | None = None
        try:
            vram_gb = float(parts[-1]) / 1024.0
        except ValueError:
            pass
        cards.append(Gpu(index=index, label=f"GPU {index}: {name}", vram_gb=vram_gb))
    return tuple(cards)


def _rocm_gpus() -> tuple[Gpu, ...]:
    """One entry per card from rocm-smi's VRAM JSON (gpu0, gpu1, ... in order)."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return ()
    if not isinstance(payload, dict):
        return ()
    cards: list[Gpu] = []
    for entry in payload.values():
        if not isinstance(entry, dict):
            continue
        raw = entry.get("VRAM Total Memory (B)")
        vram_gb: float | None = None
        try:
            vram_gb = float(raw) / (1024.0**3)
        except (TypeError, ValueError):
            pass
        cards.append(Gpu(index=len(cards), label=f"GPU {len(cards)}: AMD GPU", vram_gb=vram_gb))
    return tuple(cards)


def _drm_card_sort_key(path: Path) -> int:
    match = re.match(r"card(\d+)", path.name)
    return int(match.group(1)) if match else 0


def _sysfs_amdgpus(base: Path = Path("/sys/class/drm")) -> tuple[Gpu, ...]:
    """Cards readable from sysfs, named with the vendor ``detect_graphics_adapter`` gives."""
    vendor = detect_graphics_adapter(base)
    if vendor is None:
        return ()
    cards: list[Gpu] = []
    for card in sorted(base.glob("card*"), key=_drm_card_sort_key):
        try:
            vram_bytes = int((card / "device" / "mem_info_vram_total").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        cards.append(
            Gpu(
                index=len(cards),
                label=f"GPU {len(cards)}: {vendor}",
                vram_gb=vram_bytes / (1024.0**3),
            )
        )
    return tuple(cards)


@dataclass(slots=True, frozen=True)
class GpuUsage:
    utilization_percent: float
    memory_used_gb: float
    memory_total_gb: float


# How the status-bar card gauge keeps itself current (crhy/voxa#134).
GPU_POLL_INTERVAL_SECONDS = 2.0
GPU_POLL_IDLE_SECONDS = 10.0
# Consecutive idle reads before the gauge backs off: one live reading snaps back fast.
GPU_POLL_IDLE_AFTER = 3


class GpuPollPolicy:
    """How long to wait before the next ``sample_gpu_usage`` (crhy/voxa#134).

    The gauge samples with ``nvidia-smi`` / ``rocm-smi``, which fork a process and
    touch the card. A single-GPU machine that is *not* running a model reads idle
    forever, so probing it every 2 s is a constant cost doing nothing. Stay at the
    fast cadence while the card is busy or a probe fails (so the gauge recovers), and
    back off to a slow cadence once it has read idle several times running; the next
    busy reading returns to the fast cadence at once.
    """

    def __init__(
        self,
        *,
        fast: float = GPU_POLL_INTERVAL_SECONDS,
        slow: float = GPU_POLL_IDLE_SECONDS,
        idle_after: int = GPU_POLL_IDLE_AFTER,
    ) -> None:
        self.fast = fast
        self.slow = slow
        self.idle_after = idle_after
        self._idle = 0

    def next_delay(self, usage: GpuUsage | None) -> float:
        """Seconds until the next sample, given the reading just taken (None = no tool yet)."""
        busy = usage is None or (usage.utilization_percent or 0.0) > 0.0
        if busy:
            self._idle = 0
            return self.fast
        self._idle += 1
        return self.slow if self._idle >= self.idle_after else self.fast


def sample_gpu_usage() -> GpuUsage | None:
    """One-shot GPU utilization + VRAM sample, or None if no GPU tool is available.

    Cheap enough to poll every second or so from a background thread — each
    call is a single subprocess invocation, not a persistent connection.
    With more than one card the busiest one is reported, which is the card the
    gauge is warning about; the single-card answer is unchanged.
    """
    usage = _busiest_device_usage(_tool_devices())
    if usage is not None:
        return usage
    for probe in (_nvidia_gpu_usage, _rocm_gpu_usage):
        usage = probe()
        if usage is not None:
            return usage
    return None


def _tool_devices() -> list[GpuDevice]:
    """The cards as a GPU tool reports them, never the sysfs fallback.

    sysfs carries no utilization, and a card read from sysfs is not a sample
    of a running workload, so the gauge keeps using the tool probes.
    """
    for probe in (_nvidia_devices, _rocm_devices):
        devices = probe()
        if devices:
            return devices
    return []


def _busiest_device_usage(devices: list[GpuDevice]) -> GpuUsage | None:
    """The card doing the most work, as the single-sample shape the gauge wants."""
    readable = [
        device
        for device in devices
        if device.utilization_percent is not None or device.used_vram_gb is not None
    ]
    if not readable:
        return None
    busiest = max(readable, key=lambda device: (device.utilization_percent or 0.0, device.used_vram_gb or 0.0))
    return GpuUsage(
        utilization_percent=busiest.utilization_percent or 0.0,
        memory_used_gb=busiest.used_vram_gb or 0.0,
        memory_total_gb=busiest.total_vram_gb or 0.0,
    )


def _nvidia_gpu_usage() -> GpuUsage | None:
    try:
        result = subprocess.run(
            [
                _nvidia_smi_command(),
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = next((line for line in result.stdout.splitlines() if line.strip()), "")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 3:
        return None
    try:
        util, used_mib, total_mib = (float(part) for part in parts)
    except ValueError:
        return None
    return GpuUsage(utilization_percent=util, memory_used_gb=used_mib / 1024.0, memory_total_gb=total_mib / 1024.0)


def _rocm_gpu_usage() -> GpuUsage | None:
    try:
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    card = next(iter(payload.values()), None) if isinstance(payload, dict) else None
    if not isinstance(card, dict):
        return None
    try:
        util = float(card["GPU use (%)"])
        used_bytes = float(card["VRAM Total Used Memory (B)"])
        total_bytes = float(card["VRAM Total Memory (B)"])
    except (KeyError, TypeError, ValueError):
        return None
    return GpuUsage(
        utilization_percent=util,
        memory_used_gb=used_bytes / (1024.0**3),
        memory_total_gb=total_bytes / (1024.0**3),
    )


def detect_available_model_memory_gb() -> tuple[float, str]:
    """The best figure available to size a model against, and where it came from."""
    vram = detect_gpu_vram_gb()
    if vram is not None:
        return vram, "GPU VRAM"
    ram = detect_system_ram_gb()
    if ram is not None:
        adapter = detect_graphics_adapter()
        if adapter is not None:
            return ram, f"system RAM shared with {adapter}"
        return ram, "system RAM — no GPU detected"
    return 4.0, "an undetected machine (conservative default)"
