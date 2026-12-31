"""WebRTC AEC3 with its configuration reachable: the double-talk-transparent echo canceller (crhy/voxa#72).

The ``pywebrtc-audio`` wheel bakes AEC3's configuration in, and its suppressor turns a user who
talks over Voxa down by ~28 dB (docs/hearing/frontier.md). WebRTC's own answer to that is the
suppressor's dominant-near-end detection and near-end tuning (``EchoCanceller3Config``; the
upstream "transparent mode" work), which the wheel cannot reach. ``native/aec3full`` builds the
SAME AEC3 from the system's webrtc-audio-processing-1 (BSD-3) behind a three-function C ABI that
takes the config as ``name=value;...`` pairs; this module loads it over ctypes and gives it the
canceller interface every other echo stage has (``process(mic, ref)`` on any chunk size, exactly
len(mic) samples back).

Where the shim is looked for: ``VOXA_AEC3FULL_SHIM``, then ``/app/lib`` (the Flatpak), next to this
package, the repo's ``native/aec3full`` build, then the bench's build tree.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .anc import claim_aec_owner, erle_db, release_aec_owner

__all__ = ["DEFAULT_CONFIG", "Aec3FullCanceller", "aec3full_available", "live_aec3", "shim_path"]

RATE = 16000
BLOCK = RATE // 100  # AEC3 works in 10 ms frames

# The tuning the bench chose (docs/hearing/frontier.md, "aec3full", 2026-12-31): WebRTC's own
# dominant-near-end detection made easier to trigger, so its suppressor backs off sooner when the
# user talks over her. Full suite (480 clips): double-talk penalty 79.6 (the wheel's AEC3 84.2,
# DTLN 98.6), echo-leak word rate 0.035 (0.050, 0.079), user recall 0.946 (0.927, 0.934), echo CPU
# 0.066 cores (0.154, 0.232). docs/hearing/frontier.md.
DEFAULT_CONFIG = "dne.enr_threshold=0.1;dne.snr_threshold=10;dne.trigger_threshold=6"


def shim_path() -> Path | None:
    env = os.environ.get("VOXA_AEC3FULL_SHIM")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    here = Path(__file__).resolve().parent
    for p in (
        Path("/app/lib/libvoxa_aec3full.so"),  # the Flatpak (io.github.crhy.voxa.yml: voxa-aec3full)
        here / "native" / "libvoxa_aec3full.so",
        here.parent / "native" / "aec3full" / "libvoxa_aec3full.so",
        Path(os.environ.get("VOXA_BENCH_THIRDPARTY", "/home/rhy/voxa-bench-data/third_party"))
        / "webrtc-audio-processing"
        / "libvoxa_aec3full.so",
    ):
        if p.is_file():
            return p
    return None


_LIB: ctypes.CDLL | None = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        path = shim_path()
        if path is None:
            raise OSError("libvoxa_aec3full.so not found (build native/aec3full or set VOXA_AEC3FULL_SHIM)")
        lib = ctypes.CDLL(str(path))
        lib.vx_aec3_create.restype = ctypes.c_void_p
        lib.vx_aec3_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        flt = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        lib.vx_aec3_process.restype = ctypes.c_int
        lib.vx_aec3_process.argtypes = [ctypes.c_void_p, flt, flt, flt]
        lib.vx_aec3_destroy.restype = None
        lib.vx_aec3_destroy.argtypes = [ctypes.c_void_p]
        _LIB = lib
    return _LIB


def aec3full_available() -> tuple[bool, str]:
    try:
        _lib()
    except OSError as exc:
        return False, str(exc)
    return True, f"AEC3 with its config, {shim_path()}"


class Aec3FullCanceller:
    """AEC3 (full config) as a streaming canceller: any chunk size in, the same size out."""

    BLOCK = BLOCK

    def __init__(self, sample_rate: int = RATE, config: str | None = None, *, claim: bool = True) -> None:
        if int(sample_rate) != RATE:
            raise ValueError(f"aec3full runs at {RATE} Hz here, not {sample_rate}")
        self.config = DEFAULT_CONFIG if config is None else config
        if os.environ.get("VOXA_AEC3FULL_CONFIG") is not None and config is None:
            self.config = os.environ["VOXA_AEC3FULL_CONFIG"]
        unknown = ctypes.c_int(0)
        self._handle = _lib().vx_aec3_create(RATE, self.config.encode(), ctypes.byref(unknown))
        if not self._handle:
            raise OSError("vx_aec3_create failed")
        if unknown.value:
            self.close()
            raise ValueError(f"aec3full: {unknown.value} unknown config key(s) in {self.config!r}")
        if claim:
            claim_aec_owner(self, "aec3full")
        self._claimed = claim
        self._mic_rem = np.zeros(0, np.float32)
        self._ref_rem = np.zeros(0, np.float32)
        self._pending = np.zeros(0, np.float32)
        self._frame_out = np.zeros(BLOCK, np.float32)
        self._converged = 0.0
        self._frames = 0
        self._guard_frames = 0
        self._clock_drift = False
        self._p_mic = self._p_res = 0.0

    def process(self, mic, ref) -> np.ndarray:
        mic = np.asarray(mic, dtype=np.float32)
        ref = np.asarray(ref, dtype=np.float32)
        n = min(mic.size, ref.size)
        if n == 0:
            return np.zeros(0, np.float32)
        self._mic_rem = np.concatenate([self._mic_rem, mic[:n]])
        self._ref_rem = np.concatenate([self._ref_rem, ref[:n]])
        lib = _lib()
        frames = []
        i = 0
        while i + BLOCK <= self._mic_rem.size:
            m = np.ascontiguousarray(self._mic_rem[i : i + BLOCK])
            r = np.ascontiguousarray(self._ref_rem[i : i + BLOCK])
            p_mic = float(np.mean(m.astype(np.float64) ** 2))
            if lib.vx_aec3_process(self._handle, m, r, self._frame_out) == 0 and np.all(np.isfinite(self._frame_out)):
                frames.append(self._frame_out.copy())
                self._converged = 0.9 * self._converged + 0.1 * erle_db(m, self._frame_out)
                self._p_res = float(np.mean(self._frame_out.astype(np.float64) ** 2))
                self._frames += 1
            else:
                frames.append(m.copy())  # a frame AEC3 cannot take passes as the mic delivered it
                self._guard_frames += 1
                self._p_res = p_mic
            self._p_mic = p_mic
            i += BLOCK
        self._mic_rem = self._mic_rem[i:]
        self._ref_rem = self._ref_rem[i:]
        if frames:
            self._pending = np.concatenate([self._pending, *frames])
        if self._pending.size < n:
            self._pending = np.concatenate([np.zeros(n - self._pending.size, np.float32), self._pending])
        out, self._pending = self._pending[:n], self._pending[n:]
        return out

    @property
    def converged_db(self) -> float:
        return self._converged

    # The interface the capture path and the bench read from every echo stage (as Aec3Canceller).
    @property
    def delay_samples(self) -> int:
        """Always 0: AEC3's own estimator owns the delay and does not report it."""
        return 0

    def set_delay(self, _delay: int) -> None:
        """AEC3 aligns itself; a locked delay from outside is not needed."""

    def note_double_talk(self, _hold_ms: float) -> None:
        """Double talk is AEC3's own suppressor's job here (its dominant near-end detection)."""

    def set_clock_drift(self, detected: bool) -> None:
        self._clock_drift = bool(detected)

    @property
    def has_clock_drift(self) -> bool:
        return self._clock_drift

    def load_state(self, _state: dict) -> None:
        return None

    def export_state(self) -> dict:
        """AEC3 keeps no readable filter; the config is what is worth recording."""
        return {"backend": "aec3full", "sample_rate": RATE, "config": self.config, "saved_filter": False}

    @property
    def frames_processed(self) -> int:
        return self._frames

    @property
    def guard_frames(self) -> int:
        return self._guard_frames

    @property
    def double_talk_frames(self) -> int:
        return 0

    @staticmethod
    def _to_db(power: float) -> float:
        return 10.0 * float(np.log10(power)) if power > 1e-20 else -120.0

    @property
    def mic_power_db(self) -> float:
        return self._to_db(self._p_mic)

    @property
    def residual_power_db(self) -> float:
        return self._to_db(self._p_res)

    @property
    def echo_explained_db(self) -> float:
        explained = max(self._p_mic - self._p_res, 0.0)
        if self._p_mic <= 1e-20 or explained <= 0.0:
            return -120.0
        return 10.0 * float(np.log10(explained / self._p_mic))

    def reset(self) -> None:
        lib = _lib()
        lib.vx_aec3_destroy(self._handle)
        self._handle = lib.vx_aec3_create(RATE, self.config.encode(), None)
        self._mic_rem = self._ref_rem = self._pending = np.zeros(0, np.float32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            _lib().vx_aec3_destroy(self._handle)
            self._handle = None
        if getattr(self, "_claimed", False):
            release_aec_owner(self)
            self._claimed = False

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def live_aec3():
    """The AEC3 stage for the live microphone (#72, 2026-12-31): this full-config build with
    WebRTC's double-talk tuning when the shim is installed, else the wheel's AEC3 without the
    raw-frame guard (on the bench that guard handed Whisper her whole echo)."""
    if aec3full_available()[0]:
        return Aec3FullCanceller()
    from .anc import Aec3Canceller

    return Aec3Canceller(double_talk_guard=False)
