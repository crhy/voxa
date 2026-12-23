"""NVIDIA card readings, asked of the installed driver itself (crhy/voxa#225).

NVML is the documented library behind ``nvidia-smi``. It is part of every NVIDIA driver, and Flatpak's driver
add-on puts the matching copy in the sandbox, so its version always fits the running driver. Asking it directly
takes a few milliseconds and starts no program.

Every function answers None when the library cannot be used; the caller then asks ``nvidia-smi``.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

log = logging.getLogger("voxa.nvml")
_T = TypeVar("_T")

# "Not supported", "no permission" and "function not found" leave one figure unknown.
# Every other error means the answers cannot be trusted at all.
_UNKNOWN_FIGURE = frozenset({3, 4, 13})
_LIST_TOO_SHORT = 7


@dataclass(slots=True, frozen=True)
class Card:
    """One card, numbered as ``nvidia-smi`` numbers it. None is a figure the card does not give."""

    index: int
    name: str
    total_bytes: int | None
    used_bytes: int | None
    utilization_percent: float | None
    temperature_c: int | None


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Process(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("gpu_instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


class _OldProcess(ctypes.Structure):
    """What drivers without the _v2 and _v3 calls fill in."""

    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong)]


class _Failed(Exception):
    """The library answered with an error that makes the whole reading useless."""


_lock = threading.Lock()
_library: Any = None  # open and initialised, or None


def _load() -> Any:
    return ctypes.CDLL("libnvidia-ml.so.1")


def _check(code: int) -> bool:
    """True when the call answered, False when only this figure is unknown."""
    if code == 0:
        return True
    if code in _UNKNOWN_FIGURE:
        return False
    raise _Failed(f"NVML error {code}")


def _close() -> None:
    global _library
    library, _library = _library, None
    if library is not None:
        library.nvmlShutdown()


def _ask(question: Callable[[Any], _T]) -> _T | None:
    """Run ``question`` with the library open; None when the driver cannot be asked."""
    global _library
    with _lock:
        try:
            if _library is None:
                library = _load()
                code = library.nvmlInit_v2()
                if code != 0:
                    raise _Failed(f"NVML did not start: error {code}")
                _library = library
            return question(_library)
        except (OSError, AttributeError, _Failed) as exc:
            # No NVIDIA driver, one too old for these calls, or one that was updated or lost while Voxa ran.
            log.debug("asking nvidia-smi instead: %s", exc)
            _close()
            return None


def _handles(library: Any) -> list[ctypes.c_void_p]:
    count = ctypes.c_uint()
    _check(library.nvmlDeviceGetCount_v2(ctypes.byref(count)))
    handles = []
    for index in range(count.value):
        handle = ctypes.c_void_p()
        if not _check(library.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))):
            # Skipping it would hand its number to nobody and hide a card nvidia-smi may still show.
            raise _Failed(f"card {index} cannot be opened")
        handles.append(handle)
    return handles


def _card(library: Any, index: int, handle: ctypes.c_void_p) -> Card:
    name = ctypes.create_string_buffer(96)
    memory, load, heat = _Memory(), _Utilization(), ctypes.c_uint()
    named = _check(library.nvmlDeviceGetName(handle, name, len(name)))
    sized = _check(library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
    busy = _check(library.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(load)))
    warm = _check(library.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(heat)))
    return Card(
        index=index,
        name=(name.value.decode("utf-8", "replace") if named else "") or "GPU",
        total_bytes=memory.total if sized else None,
        used_bytes=memory.used if sized else None,
        utilization_percent=float(load.gpu) if busy else None,
        temperature_c=heat.value if warm else None,
    )


def cards() -> list[Card] | None:
    """Every NVIDIA card with its current figures."""
    return _ask(lambda library: [_card(library, *item) for item in enumerate(_handles(library))])


def _process_call(library: Any) -> tuple[Any, type[ctypes.Structure]]:
    for version, kind in (("_v3", _Process), ("_v2", _Process), ("", _OldProcess)):
        call = getattr(library, "nvmlDeviceGetComputeRunningProcesses" + version, None)
        if call is not None:
            return call, kind
    raise _Failed("this driver lists no processes")


def _pids(library: Any, handle: ctypes.c_void_p) -> list[int]:
    call, kind = _process_call(library)
    room = 32
    for _ in range(4):
        found, count = (kind * room)(), ctypes.c_uint(room)
        code = call(handle, ctypes.byref(count), found)
        if code != _LIST_TOO_SHORT:
            return [found[i].pid for i in range(count.value)] if _check(code) else []
        room = count.value + 16  # more may start before the next try
    raise _Failed("the process list keeps growing")


def compute_processes() -> dict[int, int] | None:
    """The computer's own process ids (not the sandbox's) that compute on a card, each with its card's index."""

    def question(library: Any) -> dict[int, int]:
        found: dict[int, int] = {}
        for index, handle in enumerate(_handles(library)):
            for pid in _pids(library, handle):
                found.setdefault(pid, index)
        return found

    return _ask(question)
