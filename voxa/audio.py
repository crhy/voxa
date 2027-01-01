from __future__ import annotations

import contextlib
import logging
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import anccal
from .align import ExactDelayLock
from .anc import (
    MIN_REFERENCE_POWER,
    Aec3Canceller,
    EchoCanceller,
    aec3_available,
    claim_aec_owner,
    erle_db,
    release_aec_owner,
)
from .dtln import DtlnCanceller, dtln_available
from .echo import OUTPUT_SPEAKERS, DeviceWatcher, OutputSnapshot, output_tuning
from .refmask import LockedResidualMask
from .timeline import CaptureClock, RenderTimeline

Gst: Any = None  # Initialized lazily so importing this module needs no GStreamer or PyGObject.

log = logging.getLogger("voxa.audio")

# Task vdict8 (issue #188): how much raw microphone audio is kept while the echo chain sleeps
# (idle listening: no reply of hers is being rendered and no pilot chirp is resolving), so the
# waking chain gets the reply's first syllable - and the user's audio right before it - with the
# wake. Half a second of 16 kHz mono is ~16 kB, and it is flushed once per wake.
PREROLL_SECONDS = 0.5

# Issue #165: a blank reference window is a diagnostic, not news - log it at most this often,
# never per chunk at INFO.
BLANK_WINDOW_LOG_SECONDS = 5.0

# Task vrel11 (issue #166): "no caller handed a window" is distinct from "this chunk has no
# reference". The stages below default to recomputing the window themselves (their pre-vrel11
# behaviour, which direct callers and tests still rely on); the capture path hands them the one
# window it already built for the chunk. An explicit ``None`` means "no reference for this chunk".
_WINDOW_UNSET: Any = object()


def _ensure_gstreamer() -> Any:
    """The GStreamer module, or None when PyGObject is not installed here (never raises, so a
    machine without GStreamer can still import and run every non-webrtc path in this module)."""
    global Gst
    if Gst is None:
        try:
            import gi

            gi.require_version("Gst", "1.0")
            from gi.repository import Gst as _Gst

            _Gst.init(None)
            Gst = _Gst
        except ImportError:
            log.info("GStreamer (PyGObject) is not importable: webrtc echo cancellation is off")
    return Gst

# Reference samples we keep: the last 3 seconds at 16 kHz.
REFERENCE_SECONDS = 3
REFERENCE_RATE = 16000
# Roadmap task 5 (f173): the barge-in joint gate reads the cleaned stream the capture produced.
# The capture thread only STORES the frames (the canceller/mask already ran); the model (Silero)
# and the coherence run on the hearing worker, which drains this bounded ring. 100 x 20 ms = 2 s.
JOINT_FRAMES = 100
# vfix4: consecutive failed chunks before the canceller is given up for the session. rc6 disabled
# echo cancelling for the WHOLE session on the first failure; a bad chunk now retries on later ones.
CANCELLER_FAILURE_LIMIT = 50


def webrtc_available() -> bool:
    """True when both WebRTC echo cancellation elements exist in this GStreamer runtime."""
    try:
        gst = _ensure_gstreamer()
        factory = gst.ElementFactory
        return all(factory.find(name) is not None for name in ("webrtcdsp", "webrtcechoprobe"))
    except Exception:
        return False


class ReferenceRing:
    """Thread-safe ring buffer of the most recent reference samples with a running counter.

    ``total`` is the number of samples ever appended, so a sample's global position in the
    reference stream is ``total - len(buffer) + index``. ``window`` returns the samples covering a
    span of global positions, zero-padding any position the buffer no longer holds (or has not
    produced yet).
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = max(1, capacity)
        self._buf = np.zeros(0, dtype=np.float32)
        self._total = 0
        self._lock = threading.Lock()

    def append(self, samples) -> None:
        samples = np.asarray(samples, dtype=np.float32)
        if samples.size == 0:
            return
        with self._lock:
            self._total += samples.size
            merged = np.concatenate([self._buf, samples])
            self._buf = merged[-self._capacity :]

    def window(self, start: int, length: int) -> np.ndarray:
        """Reference samples for global positions ``[start, start + length)``, zero-padded when absent."""
        out = np.zeros(length, dtype=np.float32)
        if length <= 0:
            return out
        with self._lock:
            oldest = self._total - self._buf.size
            lo = max(start, oldest, 0)
            hi = min(start + length, self._total)
            if hi > lo:
                out[lo - start : hi - start] = self._buf[lo - oldest : hi - oldest]
        return out

    @property
    def total(self) -> int:
        return self._total


def clean_chunk(mic_bytes: bytes, ref: np.ndarray, canceller) -> bytes:
    """Clean one microphone chunk against an ALREADY ALIGNED reference window.

    A chunk whose reference span is silence is passed through untouched (bypass): nothing of Voxa's was
    playing over that span, so there is no echo to fit and the adaptive filter is not fed a lie. Returns
    the cleaned chunk as int16 bytes. Raises if the canceller raises.

    A canceller that declares ``continuous`` (AEC3, :class:`voxa.anc.Aec3Canceller`) is NOT bypassed:
    its delay estimator, filter and suppressor keep state across frames, so it must see every frame of
    the stream, silence and echo tail included (handoff 6.2: the canceller runs continuously).
    """
    ref = np.asarray(ref, dtype=np.float32)
    if ref.size == 0:
        return mic_bytes
    if (not getattr(canceller, "continuous", False)
            and float(np.mean(ref * ref)) < 1e-9):
        return mic_bytes
    mic = np.frombuffer(mic_bytes, dtype="<i2").astype(np.float32) / 32768.0
    cleaned = canceller.process(mic, ref)
    cleaned = np.clip(np.rint(np.asarray(cleaned, dtype=np.float32) * 32767.0), -32768, 32767)
    return cleaned.astype("<i2").tobytes()


def mix_chunk(mic_bytes: bytes, ref_ring: ReferenceRing, counter: int, canceller,
              ref_offset: int = 0) -> bytes:
    """Clean one microphone chunk against the reference samples covering the same span.

    ``counter`` is the global sample position where this microphone chunk begins; ``ref_offset``
    is the microphone position that corresponds to the reference stream's position 0, so the
    reference samples for the same wall-clock span start at ``counter - ref_offset`` (zero-padded
    when the reference has not produced enough yet). Returns the cleaned chunk as int16 bytes.
    """
    mic_samples = len(mic_bytes) // 2
    ref = ref_ring.window(counter - ref_offset, mic_samples)
    return clean_chunk(mic_bytes, ref, canceller)


@dataclass(slots=True)
class AudioDevice:
    identifier: str
    name: str
    device: Any
    properties: Any = None


def _stable_field(properties, key: str) -> str:
    """Read one property in a backend-agnostic way; never raises."""
    if properties is None:
        return ""
    with contextlib.suppress(Exception):
        if properties.has_field(key):
            value = properties.get_value(key)
            return value if value is not None else ""
    return ""


def is_monitor_source(properties, display_name: str = "") -> bool:
    """Return True when a source device is a loopback monitor, not a real microphone.

    Pipewire and PulseAudio expose "Monitor of …" nodes through the same
    Audio/Source device class as real microphones. Opening one captures the
    machine's own playback instead of the user's voice, so monitors are
    excluded from the microphone picker and refused at capture start.
    """
    stable = _stable_field(properties, "object.stable-id").casefold()
    if "monitor" in stable:
        return True
    name = (display_name or "").casefold()
    # Voxa's own echo-cancelling device is plumbing, not a microphone to choose: Voxa routes the chosen
    # microphone through it by itself.
    if "voxa-echo-cancel" in name or "voxa_echo_cancel" in name or "voxa_echo_cancel" in stable:
        return True
    return "monitor of" in name


def _device_base(identifier: str) -> str:
    """The device a source or sink name belongs to, with profile and monitor parts removed.

    ``alsa_output.pci-0000_00_1b.0.analog-stereo.monitor`` and ``alsa_input.pci-0000_00_1b.0
    .analog-stereo`` both answer ``pci-0000_00_1b``: one sound card, one clock.
    """
    text = str(identifier).strip()
    for prefix in ("alsa_output.", "alsa_input.", "auto_output.", "auto_input.", "of_output."):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if text.endswith(".monitor"):
        text = text[:-len(".monitor")]
    for suffix in (".analog-stereo", ".analog-mono", ".digital-stereo", ".digital-surround51",
                   ".digital-surround71", ".iec958-stereo", ".mono", ".stereo"):
        if text.endswith(suffix):
            text = text[:-len(suffix)]
            break
    if ":" in text:
        text = text.split(":", 1)[1]
    return (text.split(".")[0] or text).strip().lower()


class AudioCapture:
    """Native GStreamer microphone capture producing 16 kHz mono signed PCM.

    When :attr:`reference_source` is set, a second pipeline records the computer's own playback
    (the loopback monitor of the default sink) into a ring buffer. When :attr:`canceller` is set,
    each microphone chunk is cleaned against the reference samples covering the same span before it
    reaches the wake word, Whisper and barge-in.
    """

    def __init__(self) -> None:
        self.pipeline: Any | None = None
        self._ref_pipeline: Any | None = None
        self._devices: list[AudioDevice] = []
        # Name of a PulseAudio source to record from instead of the selected device, or None.
        self.pulse_source: str | None = None
        # Loopback monitor to record the computer's own playback from, or None.
        self.reference_source: str | None = None
        # The reference policy that chose it (voxa/reference.ReferenceDecision), or None when unjudged.
        self.reference_decision: Any | None = None
        # True when the reference is Voxa's own rendered samples: no stream on the speakers is in it.
        self.own_reference: bool = False
        # Roadmap task 1: the render timeline (voxa/timeline.py) that owns the own-render reference.
        self.timeline: RenderTimeline | None = None
        # Stamps a capture buffer with the moment its samples left the microphone.
        self.capture_clock = CaptureClock(rate=REFERENCE_RATE)
        # Monotonic time the last capture buffer was delivered, or None before the first one.
        self._last_arrival: float | None = None
        # The canceller in voxa/anc.py that cleans the microphone, or None when inactive.
        self.canceller: EchoCanceller | None = None
        self._on_audio = None
        self._on_error = None
        self._last_level_emit = 0.0
        self._ref_ring: ReferenceRing | None = None
        self._ref_level = 0.0
        self._mic_counter = 0
        # How far the reference stream's position 0 sits ahead of the microphone stream's,
        # or None until the monitor has produced its first sample. The monitor delivers
        # nothing while the sink is idle, so the two streams do not start together.
        self._ref_anchor: int | None = None
        self._canceller_enabled = True
        self._canceller_logged = False
        self._canceller_failures = 0
        self._delay_done = True
        self._delay_mic: list = []
        self._delay_ref: list = []
        self._delay_lock: ExactDelayLock | None = None
        # Task v11c step 4 (issue #72): the wide anchor. One wide-window cross-correlation of the
        # microphone against the aligned reference per reply, searching +-1500 ms - wide enough to
        # catch the +-480 ms clock disagreement v11b measured, and its number is logged live so a
        # healthy alignment is readable instead of inferred.
        self._anchor = {"mic": [], "ref": [], "gap": 0, "done": False}
        self._pilot = None
        self._pilot_prominence: float | None = None  # the last resolved chirp peak/median
        self._anchor_ms: float | None = None
        # Task v11d (rhY's 21:48 note): the pilot chirp's travel, SIGNED seconds, once the
        # path has been SEEN by a chirp above the bar. The exact lock seeds from it (and
        # from the saved copy for this device pair, so later conversations lock instantly);
        # an epoch clears it - the app re-chirps instead of re-searching speech.
        self._echo_seed: float | None = None
        # Issue #183: writing the seed's profile is I/O the capture thread must not pay for, so it
        # runs on this named daemon thread (same reasoning as the DTLN build); stop() joins it so
        # the seed always lands before the session ends.
        self._echo_seed_worker: threading.Thread | None = None
        # Issue #72, task v11c step 3: the fitted travel from the loudspeaker to the microphone.
        # DTLN owns its internal delay but still needs the reference READ at the right place;
        # the exact lock feeds this number and _reference_window applies it.
        self._echo_travel = 0.0
        self._echo_travel_logged = False
        # Roadmap task 4 on the exact-delay output (f171): the residual stage ON the shipping
        # canceller's own output, read at the delay the lock drives the canceller at. None =
        # the mode has no residual stage (echo off, the webrtc route, or AEC3, whose delay is
        # its own and was never handed to a lock).
        self._residual_mask: LockedResidualMask | None = None
        # Issue #154: the residual stage's alignment carry. The mask holds back its last
        # frame-1 samples (their WOLA frame is not complete until more audio arrives) and
        # emits them on a later call, so its raw output is never chunk-aligned; the stage
        # carries that boundary here and returns EXACTLY len(chunk) samples. The carry belongs
        # to the mask instance it was built against: a fresh mask (capture start, epoch change,
        # mode change) starts with an empty carry. _residual_gap_samples counts the samples the
        # mask's own warm-up could not cover yet (padded with the canceller's output, never
        # deleted) - the honest number of unmasked samples this session.
        self._residual_carry: np.ndarray = np.zeros(0, dtype=np.float64)
        self._residual_carry_mask: LockedResidualMask | None = None
        self._residual_gap_samples = 0
        # Issue #170: True while a failed mask waits for the next turn of hers to be rebuilt -
        # a mask failure degrades THAT turn's stage, never the whole session (see _residual_stage).
        # _residual_retry_turn names the turn that failed: the rebuild waits for a DIFFERENT live
        # turn, so a deterministic failure can not rebuild, raise and warn every frame.
        self._residual_retry = False
        self._residual_retry_turn: str | None = None
        self._delay_lock_logged = False   # the exact lock's first success: logged once
        self._delay_degraded_logged = False  # the fallback estimate taking over: logged once
        # Roadmap task 5 (f173): the joint double-talk gate's inputs, staged by the CAPTURE thread
        # and consumed by the HEARING WORKER. The capture never runs a model here: it stores the
        # cleaned/mic/reference bytes plus the delay, band margin and ERLE the canceller and the
        # residual mask already measured. The hearing worker drains this bounded ring, runs the
        # cleaned-stream Silero and the DoubleTalkGate coherence, and returns the joint verdicts to
        # window._hearing_evidence (handoff 6.8: no inference in the audio callback, none on GTK).
        self._joint_frames: deque[tuple] = deque(maxlen=JOINT_FRAMES)
        self._joint_lock = threading.Lock()
        self._joint_dropped = 0
        # Issue #170: the joint-evidence tap's failure warn fires once per episode (the echo-path
        # epoch that owns these frames), never per frame - a tap that can not run means the joint
        # double-talk gate gets no evidence at all, and debug hid that at normal log levels.
        self._joint_tap_logged = False
        self._start_args: tuple | None = None
        # Roadmap task 2: the device the microphone is on and the device the sound goes out on.
        # Different devices mean different clocks, which is what AEC3's drift handling wants to know.
        self._mic_identifier: str | None = None
        self._sink_identifier: str | None = None
        # The GStreamer route: the name of the webrtcechoprobe the playback tap registers (task 2).
        self.echo_probe_name: str | None = None
        # Roadmap task 10: what the sound goes out on, and the epoch it was learned under.
        # A device, headphone or Bluetooth-profile change is an EXPLICIT epoch: the reference
        # history, the canceller and the latency measurement all restart together, because the
        # acoustic path (and its codec buffering) is a different one. Never per sentence.
        self._echo_mode = "off"
        self.output_class: str = OUTPUT_SPEAKERS
        self.tuning = output_tuning(self.output_class)
        self.epoch = 0
        self._recovery_until = 0.0
        # Issue #157: ONE lock for the epoch swap. The watcher thread rebuilds the canceller and
        # flushes the reference while the capture thread processes chunks; the lock makes the swap
        # atomic with respect to a chunk: a chunk is processed entirely under the epoch it started
        # with, and the replacement canceller is published (and the old one closed) in one hold.
        self._epoch_lock = threading.RLock()
        self._device_watcher: DeviceWatcher | None = None
        # Issue #158: the app ASKED for a watcher; stop() halts it but start() re-arms it, so a
        # transient bus error + restart does not silently end device epochs for the session.
        self._device_watch_wanted = False
        self._device_watch_args: tuple[float, Any] | None = None
        # Task v11d (rhY's 21:48 note): the app wires a callback so EVERY epoch/device
        # change re-plays the pilot chirp instead of re-searching speech for the delay.
        self.on_epoch: Any = None
        # The live capture source, kept so an epoch can re-read the driver's own latency.
        self._capture_src: Any = None
        # The speaker/microphone pair Voxa is hearing through (see voxa/anccal.py): the saved profile
        # for that pair is her starting filter, and what she learns during use is saved back under it.
        self.hearing_sink: str | None = None
        self.hearing_microphone: str | None = None
        self.hearing_profile_applied = False
        self.hearing_profile_stale = False
        self.hearing_needs_calibration = False
        self.hearing_level = 0.0
        # Task vdict8 (issue #188 step 2): the echo chain (canceller + alignment + reference
        # window) runs only while there is something to cancel - her reply being rendered (the
        # timeline's turn, live through the echo tail) or a pilot chirp still resolving. Idle,
        # the capture path keeps the mic counter moving and buffers raw chunks in _preroll for
        # the waking chain; _echo_chain_live marks whether the chain is awake now, so a wake
        # flushes the pre-roll exactly once.
        self._preroll: deque[tuple[bytes, float]] = deque()
        self._preroll_samples = 0
        self._echo_chain_live = False
        # Issue #165: the blank reference window log is rate-limited, never per chunk.
        self._last_blank_log = 0.0
        self._blank_log_suppressed = 0

    def list_devices(self) -> list[AudioDevice]:
        gst = _ensure_gstreamer()
        monitor = gst.DeviceMonitor.new()
        monitor.add_filter("Audio/Source", None)
        if not monitor.start():
            return []
        try:
            found: list[AudioDevice] = []
            seen: set[str] = set()
            for index, device in enumerate(monitor.get_devices()):
                name = device.get_display_name() or f"Microphone {index + 1}"
                props = device.get_properties()
                if is_monitor_source(props, name):
                    continue
                stable = self._device_identifier(props, name)
                if stable in seen:
                    continue
                seen.add(stable)
                found.append(AudioDevice(identifier=stable, name=name, device=device, properties=props))
            self._devices = found
            return list(found)
        finally:
            monitor.stop()

    @staticmethod
    def _device_identifier(properties, fallback: str) -> str:
        if properties is None:
            return fallback
        for key in (
            "device.serial",
            "device.path",
            "node.name",
            "object.path",
            "alsa.card_name",
        ):
            value = _stable_field(properties, key)
            if value:
                return f"{key}:{value}"
        with contextlib.suppress(Exception):
            return properties.to_string()
        return fallback

    def start(self, device_id: str, on_audio, on_level, on_error) -> None:
        self.stop()
        # Issue #157 (vrel4b): stop() gave the session's canceller up; the session that is
        # starting re-takes the echo path it is about to run with (a canceller built for this
        # session by _prepare_microphone already carries its claim kind).
        kind = getattr(self.canceller, "_aec_kind", None)
        if kind is not None:
            claim_aec_owner(self.canceller, kind)
        self._start_args = (device_id, on_audio, on_level, on_error)
        self._on_audio = on_audio
        self._on_error = on_error
        self._mic_identifier = device_id
        self.apply_clock_drift()

        selected = next((item for item in self._devices if item.identifier == device_id), None)
        # A profile saved by an older build could still point at a monitor
        # node; refuse to open it rather than capture the machine's own audio.
        if selected is not None and is_monitor_source(selected.properties, selected.name):
            raise RuntimeError("The selected source is a monitor stream and cannot capture your voice.")
        gst = _ensure_gstreamer()
        if self.reference_source and self.canceller is None and webrtc_available():
            # "webrtc" mode: one pipeline with both branches, no numpy canceller.
            if self._start_webrtc(gst, device_id, on_audio, on_level):
                self._restore_device_watch()
                return
        source = None
        if self.pulse_source:
            # The echo-cancelled microphone (see voxa/echo.py): the computer's own sound is already removed.
            source = gst.ElementFactory.make("pulsesrc")
            if source is not None:
                source.set_property("device", self.pulse_source)
        if source is None:
            if selected is not None:
                source = selected.device.create_element(None)
            else:
                source = gst.ElementFactory.make("autoaudiosrc")
        self._capture_src = source  # an epoch re-reads this driver's latency (task 10)
        convert = gst.ElementFactory.make("audioconvert")
        resample = gst.ElementFactory.make("audioresample")
        capsfilter = gst.ElementFactory.make("capsfilter")
        sink = gst.ElementFactory.make("appsink")
        if not all((source, convert, resample, capsfilter, sink)):
            raise RuntimeError("Required GStreamer audio elements are unavailable.")

        capsfilter.set_property("caps", gst.Caps.from_string("audio/x-raw,format=S16LE,channels=1,rate=16000"))
        sink.set_property("emit-signals", True)
        sink.set_property("sync", False)
        sink.set_property("max-buffers", 12)
        if sink.find_property("drop") is not None:
            sink.set_property("drop", True)
        sink.connect("new-sample", self._on_sample, on_level)

        pipeline = gst.Pipeline.new("voxa-capture")
        for element in (source, convert, resample, capsfilter, sink):
            pipeline.add(element)
        if not source.link(convert) or not convert.link(resample) or not resample.link(capsfilter) or not capsfilter.link(sink):
            pipeline.set_state(gst.State.NULL)
            raise RuntimeError("Could not connect the GStreamer audio pipeline.")

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_bus_error)
        bus.connect("message::eos", self._on_bus_eos)  # issue #158: starvation reaches the app too
        self.pipeline = pipeline
        result = pipeline.set_state(gst.State.PLAYING)
        if result == gst.StateChangeReturn.FAILURE:
            self.stop()
            raise RuntimeError("The selected microphone could not be opened.")

        # Both counters start together now that the microphone is actually playing.
        self._mic_counter = 0
        self._ref_anchor = None
        # Task vdict8 (issue #188): a fresh session starts with an empty pre-roll and a sleeping
        # chain - the old session's buffered audio belongs to its own epoch, not this one.
        self._preroll.clear()
        self._preroll_samples = 0
        self._echo_chain_live = False
        self._canceller_enabled = True
        self._canceller_logged = False
        self._canceller_failures = 0
        # Start from the hearing profile saved for this speaker and microphone, when there is one.
        self.apply_hearing_profile(self.reference_source, device_id)
        self._delay_done = self.canceller is None
        self._delay_mic = []
        self._delay_ref = []
        self._delay_lock = None  # a fresh capture or mode change is an explicit epoch
        self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
        self._echo_travel = 0.0
        self._echo_travel_logged = False
        self._anchor = {"mic": [], "ref": [], "gap": 0, "done": False}
        self._pilot = None
        self._anchor_ms = None
        self._residual_mask = (LockedResidualMask(rate=REFERENCE_RATE)
                               if isinstance(self.canceller, EchoCanceller)
                               else None)  # the residual stage re-learns the path with the capture
        self._residual_retry = False  # issue #170: a fresh capture is a fresh start, no retry pending
        self._ref_ring = (ReferenceRing(REFERENCE_SECONDS * REFERENCE_RATE)
                           if (self.reference_source or self.own_reference) else None)
        if self.reference_source:
            self._start_reference(gst)
        elif self.own_reference:
            log.info("echo reference: Voxa's own rendered samples; the test voice cannot enter it")
        # Task v11c: only begin_epoch ever re-measured the capture latency, so a fresh capture
        # stamped every window with the CaptureClock default of 0.0 - the whole reference window
        # sat the capture latency late. Read the driver's answer now, while the pipeline plays.
        self._remeasure_latency()
        # Issue #158: this restart may have followed a bus-error stop(), which halted the device
        # watcher; re-arm the epochs the app asked for (no-op when it never did).
        self._restore_device_watch()

    def use_own_reference(self, timeline: RenderTimeline | None = None) -> None:
        """Take the reference from Voxa's own render instead of from any monitor (roadmap task 1).

        Nothing that reaches the speakers can enter this reference, so the test voice VoxaTest plays is
        excluded by construction: her canceller can never cancel the test user (handoff 8.2). The
        timeline is the single authoritative map of what her sinks played and when (voxa/timeline.py);
        the playback paths submit to it, the capture path reads windows out of it.
        """
        self.own_reference = True
        self.reference_source = None
        if self.timeline is None:
            self.timeline = timeline or RenderTimeline(sample_rate=REFERENCE_RATE)

    def set_sink_identifier(self, identifier: str | None) -> None:
        """Record the output device the sound goes to, so clock drift can be judged (task 2)."""
        self._sink_identifier = identifier
        self.apply_clock_drift()

    def devices_differ(self) -> bool:
        """True when the microphone and the output are known to be different physical devices.

        Unknown on either side answers False: claiming drift without evidence would be a guess. A
        monitor source names the sink it belongs to, so ``alsa_output.pci-0000_00_1b.0.analog-stereo
        .monitor`` and that same sink count as ONE device, while a USB headset microphone and the
        built-in output count as two.
        """
        mic, sink = self._mic_identifier, self._sink_identifier
        if not mic or not sink:
            return False
        return _device_base(mic) != _device_base(sink)

    def apply_clock_drift(self) -> None:
        """Hand the drift state to the canceller when it can use one (AEC3, roadmap task 2)."""
        canceller = self.canceller
        if canceller is None or not hasattr(canceller, "set_clock_drift"):
            return
        canceller.set_clock_drift(self.devices_differ())

    def set_capture_latency(self, seconds: float | Any) -> None:
        """How long the microphone driver sits on a sample before the callback sees it.

        A capture buffer is delivered late; without subtracting that, the reference window is served
        for the wrong span by exactly the capture latency. ``seconds`` may be a number or a callable
        that asks the live source (a driver whose latency changes with a Bluetooth profile must not
        freeze the alignment). Unknown or unanswered means 0: no correction, the old behaviour.
        """
        self.capture_clock.latency = seconds

    # --- roadmap task 10: device, headphone and Bluetooth changes as explicit epochs -------

    def start_device_watch(self, *, poll_seconds: float = 2.0, runner: Any = None) -> None:
        """Watch the user's output device and react to changes with an epoch (roadmap task 10).

        Read-only: the watcher only asks PulseAudio/PipeWire what the default sink, source and
        Bluetooth profile ARE; Voxa never switches a profile, a port or the default device itself
        (WirePlumber's autoswitch to the headset profile is an event to REACT to). Safe to call
        twice, never raises: no daemon, no watcher, and the pipeline keeps its current epoch.
        """
        if self._device_watcher is not None:
            return None
        try:
            watcher = DeviceWatcher(self._on_device_change, runner=runner or subprocess.run,
                                    poll_seconds=poll_seconds, log=log)
        except Exception:  # noqa: BLE001 - a machine with no audio at all must still run
            log.info("device watcher unavailable: audio stays on its current epoch")
            return None
        self._device_watcher = watcher
        # Issue #158: remember that the app wants a watcher (and how), so stop() + start() re-arms
        # it after a transient bus error without the app having to ask again.
        self._device_watch_wanted = True
        self._device_watch_args = (poll_seconds, runner)
        # One read first, off the GTK thread (#134): the very first output is not an epoch, it
        # is what this capture is, so the tuning (and AEC3's delay seed) is right from the
        # first sentence. A loaded PulseAudio answered pactl in 0.2 s in barge.log and the
        # read's ceiling is its 6 s timeout, so the main loop must not wait for it.
        threading.Thread(target=self._first_output_read, name="voxa-device-first-read", daemon=True).start()
        watcher.start()
        return None

    def _first_output_read(self) -> None:
        """The watcher's first read and what it tells the capture, beside the main loop (#134)."""
        watcher = self._device_watcher
        if watcher is None:
            return
        watcher.poll_once()
        if watcher.snapshot is not None:
            self.note_output(watcher.snapshot.output_class)

    def stop_device_watch(self) -> None:
        """Stop watching for good: the next :meth:`start` will NOT re-arm (the app said stop)."""
        self._device_watch_wanted = False
        self._halt_device_watch()

    def _halt_device_watch(self) -> None:
        """Stop the watcher's thread but remember the app wanted one (issue #158: start re-arms)."""
        watcher, self._device_watcher = self._device_watcher, None
        if watcher is not None:
            watcher.stop()

    def _restore_device_watch(self) -> None:
        """Issue #158: a transient bus error halts the watcher inside :meth:`stop`; a restart
        re-arms it with the args the app last asked for, so Bluetooth/device epochs do not
        silently stop firing for the rest of the session."""
        if self._device_watch_wanted and self._device_watcher is None and self._device_watch_args is not None:
            poll_seconds, runner = self._device_watch_args
            self.start_device_watch(poll_seconds=poll_seconds, runner=runner)

    def _on_device_change(self, change: dict) -> None:
        """The watcher's callback: one device change, one explicit epoch."""
        snap: OutputSnapshot | None = change.get("to")
        reason = str(change.get("reason") or "device-change")
        self.begin_epoch(getattr(snap, "output_class", None), reason=reason)

    def note_output(self, output_class: str | None, *, reason: str = "startup") -> str:
        """Learn WHICH output this is without an epoch (the watcher's first read).

        The very first read has nothing to recover from, and opening a recovery window there would
        hold the user's first request for no reason. The tuning still applies, because the AEC3
        delay seed below is chosen when the canceller is created.
        """
        if not output_class or output_class == self.output_class:
            return self.output_class
        self.output_class = output_class
        self.tuning = output_tuning(output_class)
        log.info("audio output %s (%s): delay search %.0f ms, residual margin %.1f dB",
                 output_class, reason, self.tuning.delay_search_ms, self.tuning.residual_margin_db)
        return output_class

    def echo_path_qualified(self) -> bool:
        """True when the echo path can say what the microphone's sound is made of RIGHT NOW.

        False is "unqualified audio": no delay estimate yet, or no canceller at all. Task 10's
        recovery rule holds automatic commands off exactly that, and keeps the audio."""
        canceller = self.canceller
        if canceller is None or not self._canceller_enabled:
            return False
        if getattr(canceller, "delay_managed_internally", False):
            return True  # AEC3 owns the alignment: it reports nothing because it is always searching
        return self.delay_samples > 0

    @property
    def recovering(self) -> bool:
        """True inside an epoch's recovery window (handoff 6.2's recovery process).

        During recovery the pipeline keeps every sample of audio - nothing is thrown away - but
        unqualified audio may not raise an automatic command: the canceller has not converged on the
        new path yet, and a decision made from audio it cannot explain is how a device change turns
        into a self-interruption.
        """
        return time.monotonic() < self._recovery_until

    def begin_epoch(self, output_class: str | None = None, *, reason: str = "device-change") -> int:
        """One explicit epoch: flush the reference, recreate the canceller, re-measure latency.

        Roadmap task 10 and handoff 6.2: a route, device or Bluetooth-profile change is the ONLY
        thing that reaches here (the canceller is never rebuilt per sentence, and the delay tracker
        re-estimates the delay without ever touching the filter). Everything acoustic restarts
        together: the reference history, the canceller instance, the latency measurement and the
        task-5 thresholds that belong to this output (``self.tuning``). The recovery window that
        opens holds automatic commands off unqualified audio while it converges.
        """
        self.epoch += 1
        if output_class and output_class != self.output_class:
            self.output_class = output_class
        self.tuning = output_tuning(self.output_class)
        log.info("audio epoch %d (%s): output %s, echo path %s, delay search %.0f ms, "
                 "residual margin %.1f dB", self.epoch, reason, self.output_class,
                 "present" if self.tuning.echo_path_present else "absent",
                 self.tuning.delay_search_ms, self.tuning.residual_margin_db)
        # Issue #157: the whole state transition happens in ONE hold of the epoch lock. The
        # capture thread processes each chunk under the same lock (_on_sample), so a chunk sees
        # either the old epoch's coherent state or the new one's - never a None or closed
        # canceller, never the old canceller with the new epoch's flushed reference.
        with self._epoch_lock:
            # 1. Flush the reference history: samples rendered into the OLD device's clock say nothing
            #    about this one. Both reference kinds flush together (task 1's timeline and the ring).
            if self.timeline is not None:
                self.timeline.new_epoch(reason)
            if self._ref_ring is not None:
                self._ref_ring = ReferenceRing(REFERENCE_SECONDS * REFERENCE_RATE)
            self._ref_anchor = None
            # 2. Re-measure the latency before the first chunk of the new path is aligned.
            self._remeasure_latency()
            # 3. Recreate the canceller for the new path (one owner: the old one gives the path up
            #    first), and restart the delay estimate - the delay itself is what changed.
            self._recreate_canceller()
            # The chain's delay machinery: an epoch is the only reset the learned delay ever gets
            # (task 3 re-estimates, never rebuilds). ExactDelayLock holds the lock AND the fallback
            # estimate, so dropping the lock drops both; ``_delay_tracker`` is the f137-era name of
            # that estimate, cleared with it. The residual stage starts ungifted too: no delay of
            # the old path may be handed to it.
            self._delay_lock = None
            self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
            self._delay_tracker = None
            self._residual_mask = (LockedResidualMask(rate=REFERENCE_RATE)
                                   if self._echo_mode == "voxa" else None)
            self._residual_retry = False  # issue #170: the epoch rebuilds the stage, no retry pending
            self._delay_mic, self._delay_ref = [], []
            self._delay_done = self.canceller is None
            # Task v11c step 3: the old route's fitted travel says nothing about this one.
            self._echo_travel = 0.0
            self._echo_travel_logged = False
            self._anchor = {"mic": [], "ref": [], "gap": 0, "done": False}
            self._pilot = None
            self._pilot_prominence = None
            self._anchor_ms = None
            # Task vdict8 (issue #188): the epoch is a new acoustic path - the pre-roll buffered
            # under the old one says nothing about this one, and the chain sleeps until the new
            # path's pilot chirp or reply wakes it.
            self._preroll.clear()
            self._preroll_samples = 0
            self._echo_chain_live = False
            # 4. The recovery window (handoff 6.2): no automatic commands from unqualified audio.
            self._recovery_until = time.monotonic() + self.tuning.recovery_s
        # Task v11d (rhY's 21:48 note): on EVERY epoch/device change the app should re-play
        # the pilot chirp instead of letting speech re-search +-400 ms of reflections over
        # the new path. The app wires this (voxa/window.py); the capture side never renders.
        # Outside the lock: the replay renders audio and must not hold the capture thread out.
        if self.on_epoch is not None:
            try:
                self.on_epoch()
            except Exception:  # noqa: BLE001 - a failing replay must not break the epoch
                log.info("the pilot replay on epoch %d failed: the lock searches speech",
                         self.epoch)
        return self.epoch

    def note_echo_mode(self, mode: str) -> None:
        """Record which echo backend the app applied directly, changing nothing else.

        :meth:`_prepare_microphone` builds the canceller itself before the microphone starts;
        without this the mode stayed ``"off"`` and every epoch (task 10) rebuilt the WRONG
        stage: the DTLN neural echo path died at the first device change (issue #72, v11c).
        """
        self._echo_mode = mode

    def _recreate_canceller(self) -> None:
        """Build a fresh canceller of the mode the capture path asked for, with this output's delay.

        Issue #157: the replacement is built BEFORE the live one is touched, and the swap itself
        happens under ``_epoch_lock`` (:meth:`_publish_canceller`): a chunk that arrives mid-swap
        is still processed by the old canceller - never a None window, never a closed instance.
        DTLN's two ONNX sessions are built on a builder thread, so neither the watcher thread nor
        the capture thread pays for the load.
        """
        mode = self._echo_mode
        old = self.canceller
        generation = self.epoch
        if mode == "webrtc":
            # The GStreamer DSP owns this pipeline's echo path: an epoch restarts the pipeline
            # (``start`` re-runs it), which is also what re-opens its probe.
            self._publish_canceller(None, old, mode=mode)
            return
        if mode == "dtln":
            # Issue #72, task v11c: the epoch used to DROP the DTLN stage - every live route
            # change quietly lost the echo path ("alignment unhealthy: audio unqualified"
            # on every decision, delay_samples 0, no echo delay line). The neural stage is
            # rebuilt like any other canceller; it owns its delay, so nothing is seeded. Two
            # ONNX sessions take long enough that the watcher thread must not pay for them:
            # build off-thread, publish under the lock when ready, old canceller live until then.
            threading.Thread(target=self._build_and_publish_dtln, args=(old, generation),
                             name="voxa-dtln-build", daemon=True).start()
            return
        if mode not in ("aec3", "voxa"):
            # "off" (or anything unknown): this epoch has no numpy canceller to rebuild; as
            # before, the old one is given up and the capture flags are left alone.
            self._publish_canceller(None, old, mode=mode)
            return
        try:
            canceller = self._build_canceller(mode)
        except Exception as exc:  # noqa: BLE001 - the microphone must survive a canceller failure
            log.warning("echo canceller could not restart (%s): raw microphone, degraded state", exc)
            self._publish_canceller(None, old, mode=mode)
            return
        self._publish_canceller(canceller, old, mode=mode)

    def _build_canceller(self, mode: str) -> Any:
        """Construct ONE canceller of ``mode`` without claiming ownership (the publish step claims).

        A2DP/HFP buffer hundreds of milliseconds on top of the room: AEC3 is seeded with the delay
        its estimator may expect (task 10's table); a normal output keeps the blind start, because
        a wrong seed costs more than it saves. The NLMS path claims nothing, exactly as before.
        """
        if mode == "aec3":
            # #72 (2026-12-31): AEC3 with its config reachable and WebRTC's double-talk tuning
            # (voxa/aec3full.py) when the shim is installed - the bench's best on talking over
            # her. Otherwise the wheel's AEC3, without the raw-frame double-talk guard: on the
            # bench that guard handed Whisper her full echo (penalty 418 vs 74 without it).
            from .aec3full import Aec3FullCanceller, aec3full_available

            if aec3full_available()[0]:
                return Aec3FullCanceller(claim=False)
            return Aec3Canceller(stream_delay_ms=int(self.tuning.aec3_seed_ms), claim=False,
                                 double_talk_guard=False)
        if mode == "voxa":
            return EchoCanceller()
        if mode == "dtln":
            return DtlnCanceller(claim=False)
        raise ValueError(f"no canceller for echo mode {mode!r}")

    def _build_and_publish_dtln(self, old: Any, generation: int) -> None:
        """The DTLN builder thread (issue #157): construct off the watcher/capture threads, then
        publish under the epoch lock. A newer epoch meanwhile drops this build as stale."""
        try:
            canceller = self._build_canceller("dtln")
        except Exception as exc:  # noqa: BLE001 - the microphone must survive a canceller failure
            log.warning("echo canceller could not restart (%s): raw microphone, degraded state", exc)
            self._publish_canceller(None, old, mode="dtln", generation=generation)
            return
        try:
            self._publish_canceller(canceller, old, mode="dtln", generation=generation)
        except Exception as exc:  # noqa: BLE001 - the builder thread must never die on a failed publish
            # Issue #157 (vrel4b): an exception escaping here used to kill the builder thread
            # silently ("Exception in thread voxa-dtln-build") with the built stage still holding
            # whatever it had; the build is abandoned and its claim given up.
            log.warning("the DTLN echo stage could not be published: %s", exc)
            with contextlib.suppress(Exception):
                canceller.close()

    def _publish_canceller(self, new: Any, old: Any, *, mode: str,
                           generation: int | None = None) -> None:
        """Swap the live canceller under ``_epoch_lock`` (issue #157).

        The old canceller stays live and published until the new one is ready, ownership passes in
        the same lock hold, and the old one is closed only AFTER the swap - so no chunk can see a
        None window or process with a closed instance. ``generation`` is the epoch the replacement
        was built for: a build that arrives after a newer epoch already published (or after the
        mode replaced the canceller) is dropped without ever being published.
        """
        with self._epoch_lock:
            if generation is not None and (self.epoch != generation or self.canceller is not old):
                log.info("echo canceller built for epoch %d arrived late; epoch %d is already live",
                         generation, self.epoch)
                if new is not None:
                    with contextlib.suppress(Exception):
                        new.close()  # never published: give up whatever it holds, if anything
                return
            if old is not None:
                release_aec_owner(old)
            if new is not None:
                kind = {"aec3": "aec3", "dtln": "dtln"}.get(mode)
                if kind is not None:
                    try:
                        claim_aec_owner(new, kind)
                    except AssertionError:
                        # Issue #157 (vrel4b): a live owner that is NOT `old` blocks the swap.
                        # The replacement is dropped and the live stage kept - the builder thread
                        # must not die on this, and the path must not end up owned by nobody
                        # while a canceller still runs (old re-takes its claim where it can).
                        log.warning("echo path is owned by another canceller; the %s replacement "
                                    "is dropped and the live stage kept", mode)
                        with contextlib.suppress(Exception):
                            new.close()
                        if old is not None:
                            with contextlib.suppress(AssertionError):
                                claim_aec_owner(old, getattr(old, "_aec_kind", kind))
                        return
            self.canceller = new
            if old is not None:
                with contextlib.suppress(Exception):
                    old.close()  # AEC3/DTLN expose close(); the NLMS path does not
            if mode not in ("aec3", "voxa", "dtln"):
                return  # "webrtc"/"off": no numpy canceller in this mode; the pipeline restart
                # (or the app) owns these flags, exactly as the old early return left them
            self._canceller_enabled = new is not None
            self._canceller_logged = False
            self._canceller_failures = 0
            self.apply_clock_drift()
            log.info("echo canceller reborn (epoch %d, mode %s): %s", self.epoch, mode,
                     type(new).__name__)

    def _remeasure_latency(self) -> float | None:
        """Read the live capture latency again (an epoch may have changed the driver's buffer)."""
        current = self.capture_clock.latency
        if callable(current):
            # The app handed us a live question, so ask it again: a Bluetooth profile changes the
            # answer, and this is exactly why set_capture_latency accepts a callable.
            try:
                value = float(current())
            except Exception:  # noqa: BLE001 - the source may be gone mid-switch
                return None
            log.debug("capture latency re-measured: %.1f ms", value * 1000.0)
            return value
        source = self._capture_src
        if source is not None:
            # The PulseAudio/PipeWire source driver tells its own latency in microseconds, the same
            # property _start_reference sets on the reference side.
            with contextlib.suppress(Exception):
                if source.find_property("latency") is not None:
                    microseconds = float(source.get_property("latency"))
                    self.capture_clock.latency = max(0.0, microseconds / 1_000_000.0)
                    log.debug("capture latency re-measured from the source: %.1f ms",
                              self.capture_clock.latency * 1000.0)
                    return self.capture_clock.latency
        return current if isinstance(current, (int, float)) else None

    def reference_mode(self) -> str:
        """``own-render`` / ``monitor`` / ``none``: what the canceller is being fed right now."""
        if self.own_reference:
            return "own-render"
        if self._ref_ring is not None or self.reference_source:
            return "monitor"
        return "none"

    def reference_via(self) -> str:
        """``timeline`` when the render timeline answers, ``ring`` when the plain ring does.

        A tap that never attached leaves the timeline empty; the capture path then keeps serving the
        ring it was always fed, so a missing tap costs the clock, not the reference.
        """
        if self.timeline is not None and self._last_arrival is not None and self.timeline.total > 0:
            return "timeline"
        if self._ref_ring is not None or self.timeline is not None:
            return "ring"
        return "none"

    def feed_reference(self, samples, *, generation: str | None = None, path: str = "tts-file",
                       sink: Any = None) -> int:
        """Hand Voxa's own rendered samples to the reference; returns the reference length.

        With a render timeline (roadmap task 1) the samples go to it with their generation id and the
        sink they were submitted to, so the timeline can say when each of them was audible. Without
        one they fall back to the plain ring, which has no clock and is aligned by the anchor trick.
        This is the only writer of the reference in own-reference mode, which is why a stream playing
        on the speakers - VoxaTest's test voice included - can never appear in it.
        """
        if self.timeline is not None and generation is not None:
            self.timeline.submit(samples, generation=generation, path=path, sink=sink)
            return self.timeline.total
        if self._ref_ring is None:
            self._ref_ring = ReferenceRing(REFERENCE_SECONDS * REFERENCE_RATE)
        self._ref_ring.append(samples)
        return self._ref_ring.total

    @property
    def reference_ring(self) -> ReferenceRing | None:
        return self._ref_ring

    def _microphone_identity(self) -> str | None:
        """The microphone Voxa listens with, as her settings and the running capture name it."""
        if self.hearing_microphone:
            return self.hearing_microphone
        return self._start_args[0] if self._start_args is not None else None

    def _start_reference(self, gst) -> None:
        """Open the second pipeline that records the computer's own playback into the ring buffer."""
        if self.own_reference:
            log.info("echo reference: Voxa's own rendered samples; no monitor pipeline is opened")
            return
        decision = self.reference_decision
        if decision is not None:
            from .reference import log_reference

            log_reference(decision)
            if decision.source and decision.source != self.reference_source:
                log.info("echo reference moved to the narrowest source offered: %s", decision.source)
                self.reference_source = decision.source
        src = gst.ElementFactory.make("pulsesrc")
        convert = gst.ElementFactory.make("audioconvert")
        resample = gst.ElementFactory.make("audioresample")
        capsfilter = gst.ElementFactory.make("capsfilter")
        sink = gst.ElementFactory.make("appsink")
        if not all((src, convert, resample, capsfilter, sink)):
            log.info("reference capture unavailable: GStreamer elements missing")
            return
        src.set_property("device", self.reference_source)
        if src.find_property("latency") is not None:
            # Default PulseAudio latency delivers huge late chunks; a small latency
            # keeps the monitor stream flowing in near-real-time pieces.
            src.set_property("latency", 20)
        capsfilter.set_property("caps", gst.Caps.from_string("audio/x-raw,format=S16LE,channels=1,rate=16000"))
        sink.set_property("emit-signals", True)
        sink.connect("new-sample", self._on_ref_sample, None)
        pipeline = gst.Pipeline.new("voxa-reference")
        for element in (src, convert, resample, capsfilter, sink):
            pipeline.add(element)
        if not src.link(convert) or not convert.link(resample) or not resample.link(capsfilter) or not capsfilter.link(sink):
            pipeline.set_state(gst.State.NULL)
            log.info("reference capture unavailable: could not connect pipeline")
            return
        result = pipeline.set_state(gst.State.PLAYING)
        if result == gst.StateChangeReturn.ASYNC:
            # Live sources report NO_PREROLL; anything else still pending gets 3 s to settle.
            result = pipeline.get_state(3 * gst.SECOND)[0]
        if result == gst.StateChangeReturn.FAILURE or result == gst.StateChangeReturn.ASYNC:
            # Issue #165: a reference that never started must not be held as live - the
            # canceller would then run with zero/stale reference while the app believes echo
            # cancellation is active. Name it, once, through the app's error callback.
            pipeline.set_state(gst.State.NULL)
            log.info("reference capture unavailable: monitor pipeline did not start")
            if self._on_error is not None:
                self._on_error("echo reference unavailable: her playback could not be captured, "
                               "so echo cancellation has no reference to measure against")
            return
        self._ref_pipeline = pipeline

    def _start_webrtc(self, gst, device_id: str, on_audio, on_level) -> bool:
        """Build ONE pipeline: the monitor branch feeds the probe, the mic branch runs webrtcdsp.

        With Voxa's own render as the reference (roadmap task 1) the monitor branch is NOT opened at
        all: the probe belongs on the playback branch, where her own samples actually go (handoff 5.6:
        "the monitor branch is not the actual TTS playback branch"). The render tap then registers a
        ``webrtcechoprobe`` under :attr:`echo_probe_name` and the DSP here reads it, so the reference
        the GStreamer canceller uses is Voxa's own playback and never another application's sound.

        Returns True when the pipeline is playing; False means the caller must fall back to the
        plain capture pipeline (never leaving the user without a microphone).
        """
        make = gst.ElementFactory.make
        playback_probe = bool(self.own_reference)
        monitor_src = None if playback_probe else make("pulsesrc")
        # The microphone is opened exactly as the plain capture pipeline opens it.
        selected = next((item for item in self._devices if item.identifier == device_id), None)
        mic_src = selected.device.create_element(None) if selected is not None else make("pulsesrc")
        self._capture_src = mic_src  # an epoch re-reads this driver's latency (task 10)
        convert_m, resample_m, caps_m = make("audioconvert"), make("audioresample"), make("capsfilter")
        probe, probe_sink = make("webrtcechoprobe"), make("fakesink")
        convert, resample, capsfilter = make("audioconvert"), make("audioresample"), make("capsfilter")
        dsp, sink = make("webrtcdsp"), make("appsink")
        monitor_branch = () if playback_probe else (monitor_src, convert_m, resample_m, caps_m, probe, probe_sink)
        mic_branch = (mic_src, convert, resample, capsfilter, dsp, sink)
        if not all(monitor_branch + mic_branch):
            log.info("webrtc echo cancellation unavailable: GStreamer elements missing")
            return False
        if playback_probe:
            self.echo_probe_name = self.echo_probe_name or "voxa-echo-probe"
            if self.timeline is not None:
                self.timeline.echo_probe_name = self.echo_probe_name
            dsp.set_property("probe", self.echo_probe_name)
            log.info("webrtc echo cancellation: the probe %s rides Voxa's own playback branch; "
                     "no monitor stream is opened", self.echo_probe_name)
        else:
            monitor_src.set_property("device", self.reference_source)
        for src in (monitor_src, mic_src):
            if src is None:
                continue
            # Default PulseAudio latency delivers huge late chunks; both branches need small ones.
            for key, value in (("latency-time", 20000), ("buffer-time", 40000)):
                if src.find_property(key) is not None:
                    src.set_property(key, value)
        # The probe and the processor must see the same format (verified live: 16 kHz mono S16LE).
        caps = gst.Caps.from_string("audio/x-raw,format=S16LE,layout=interleaved,channels=1,rate=16000")
        capsfilter.set_property("caps", caps)
        if not playback_probe:
            caps_m.set_property("caps", caps)
            probe.set_property("name", "probe")
            probe_sink.set_property("sync", False)
            dsp.set_property("probe", "probe")
        for key, value in (("echo-cancel", True), ("echo-suppression-level", 1), ("noise-suppression", False),
                           ("gain-control", False), ("high-pass-filter", False), ("voice-detection", False),
                           ("limiter", False)):
            if dsp.find_property(key) is not None:
                dsp.set_property(key, value)
        sink.set_property("emit-signals", True)
        sink.set_property("sync", False)
        sink.set_property("max-buffers", 12)
        if sink.find_property("drop") is not None:
            sink.set_property("drop", True)
        sink.connect("new-sample", self._on_sample, on_level)

        pipeline = gst.Pipeline.new("voxa-webrtc")
        for element in monitor_branch + mic_branch:
            pipeline.add(element)
        linked = all(a.link(b) for branch in (monitor_branch, mic_branch) for a, b in zip(branch, branch[1:], strict=False))
        if not linked:
            pipeline.set_state(gst.State.NULL)
            log.info("webrtc echo cancellation unavailable: could not connect pipeline")
            return False
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_bus_error)
        bus.connect("message::eos", self._on_bus_eos)  # issue #158: starvation reaches the app too
        result = pipeline.set_state(gst.State.PLAYING)
        if result == gst.StateChangeReturn.ASYNC:
            # Live sources report NO_PREROLL; anything else still pending gets 3 s to settle.
            result = pipeline.get_state(3 * gst.SECOND)[0]
        if result == gst.StateChangeReturn.FAILURE or result == gst.StateChangeReturn.ASYNC:
            pipeline.set_state(gst.State.NULL)
            log.info("webrtc echo cancellation failed: pipeline did not start (monitor or microphone unavailable)")
            return False
        self._mic_counter = 0
        self._ref_anchor = None
        self._canceller_enabled = False
        self._canceller_logged = False
        self._canceller_failures = 0
        self._delay_done = True
        self._delay_mic = []
        self._delay_ref = []
        self._delay_lock = None  # a fresh capture or mode change is an explicit epoch
        self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
        self._residual_mask = None  # the GStreamer DSP owns the whole echo path, stage included
        self._residual_retry = False  # issue #170: the webrtc route has no NLMS stage to retry
        self._reset_joint_frames()  # the webrtc route feeds no joint frames: drop any NLMS residue
        self._ref_ring = None
        self.pipeline = pipeline
        # One AEC owner: the GStreamer DSP owns the echo path for as long as this pipeline lives.
        claim_aec_owner(self, "gst-webrtcdsp")
        return True

    def _on_ref_sample(self, sink, _on_level):
        gst = _ensure_gstreamer()
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.ERROR
        buffer = sample.get_buffer()
        success, mapped = buffer.map(gst.MapFlags.READ)
        if not success:
            return gst.FlowReturn.ERROR
        try:
            pcm = bytes(mapped.data)
        finally:
            buffer.unmap(mapped)
        if self._ref_ring is not None:
            ref = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            self._ref_ring.append(ref)
            self._ref_level = self._rms(pcm)
            # The anchor is NOT set here: this callback runs on the reference thread and does not
            # know the microphone chunk length the anchor needs. ``_reference_window`` sets it on
            # the capture thread, where both the chunk length and the ring total are known.
        return gst.FlowReturn.OK

    def reference_level(self) -> float:
        """RMS of the last chunk of the echo reference (the computer's own playback), on the
        microphone level's scale; 0.0 when no reference stream runs (e.g. "webrtc" mode).

        Both reference kinds feed it: the monitor pipeline in ``_on_ref_sample``, and the
        own-render timeline in ``_mix_or_passthrough`` with the window it just served the
        canceller (vx09 — without that second feed the barge-in energy floor and the reply
        stats read ``ref=0.000`` on every reply that used her own render).
        """
        return self._ref_level

    def _echo_chain_needed(self) -> bool:
        """Task vdict8 (issue #188 step 2): does THIS chunk need the full echo chain?

        The chain - the canceller, the GCC-PHAT alignment and the reference window - only does
        work while there is something to cancel: her reply being rendered (the timeline's turn,
        which stays live through the echo tail) or the pilot chirp still resolving. Idle
        listening has no reference to subtract, so the chain sleeps and the capture path runs
        the cheap level/VAD pass. The monitor reference (``reference_source``) is a live stream -
        the computer's own playback, not necessarily her reply - so with one the chain never
        sleeps.
        """
        if self.canceller is None or not self._canceller_enabled:
            return False
        if self.timeline is None:
            return True  # the monitor ring is a live reference stream: it owns every chunk
        if self._pilot is not None and not self._pilot["done"]:
            return True  # the chirp is still being resolved: its pair must be collected
        return bool(self.timeline.turn_is_live())

    def _idle_chunk(self, pcm: bytes) -> bytes:
        """Task vdict8 step 2: the cheap path while the echo chain sleeps.

        The mic counter keeps moving (so the reference alignment stays continuous when the chain
        wakes), the raw chunk is buffered for the pre-roll, and the raw bytes pass straight
        through to the app: the wake-word/VAD path runs on the raw microphone anyway, and idle
        has no reply of hers to cancel. This is the whole idle cost of the capture path - a
        counter, a bounded buffer, and the numpy reductions the app does regardless.
        """
        self._mic_counter += len(pcm) // 2
        if self._last_arrival is not None:
            self._preroll.append((pcm, self._last_arrival))
            self._preroll_samples += len(pcm) // 2
            cap = int(PREROLL_SECONDS * REFERENCE_RATE)
            while self._preroll_samples > cap and self._preroll:
                old, _arrival = self._preroll.popleft()
                self._preroll_samples -= len(old) // 2
        return pcm

    def _flush_preroll(self) -> list[tuple[bytes, float]]:
        """Task vdict8 step 2: hand the pre-roll to the waking echo chain.

        Every buffered chunk goes through the same per-chunk path the live chain runs, at its
        own arrival time, so the canceller's state, the alignment pair and the joint frames the
        hearing worker reads are continuous from before the first syllable: the wake does not
        eat the start of the turn. The cleaned chunks and their levels are RETURNED, not
        delivered here - the app callbacks run outside the epoch lock, as always.
        """
        buffered = list(self._preroll)
        self._preroll.clear()
        self._preroll_samples = 0
        live_arrival = self._last_arrival
        delivered: list[tuple[bytes, float]] = []
        for pcm, arrival in buffered:
            self._last_arrival = arrival
            # Task vrel11 (issue #166): a pre-roll chunk is a real chunk - it gets the ONE
            # window the per-chunk path builds, not a second read of the timeline per stage.
            if self.canceller is not None and self._canceller_enabled:
                window = self._reference_window(len(pcm) // 2)
                self._maybe_estimate_delay(pcm, window)
                cleaned = self._mix_or_passthrough(pcm, window)
            else:
                cleaned = self._mix_or_passthrough(pcm)
            delivered.append((cleaned, self._rms(cleaned)))
        self._last_arrival = live_arrival
        return delivered

    def _on_sample(self, sink, on_level):
        gst = _ensure_gstreamer()
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.ERROR
        buffer = sample.get_buffer()
        success, mapped = buffer.map(gst.MapFlags.READ)
        if not success:
            return gst.FlowReturn.ERROR
        try:
            pcm = bytes(mapped.data)
        finally:
            buffer.unmap(mapped)
        # The moment this buffer reached us: the capture clock turns it into the moment the
        # microphone sampled the first of these samples (roadmap task 1).
        self._last_arrival = time.monotonic()

        # Issue #157: one chunk is processed entirely under the epoch lock, so a device change
        # landing mid-chunk waits for this chunk to finish with the OLD epoch's coherent state;
        # the swap (begin_epoch -> _publish_canceller) takes the same lock. A chunk never sees a
        # None or closed canceller, and never mixes the old canceller with the new epoch's
        # flushed reference. The app callbacks below run OUTSIDE the lock: they are the app's.
        # Task vdict8 (issue #188): the echo chain runs only while there is something to cancel;
        # idle, the chunk takes the cheap path and the pre-roll wakes with the chain.
        with self._epoch_lock:
            flushed: list[tuple[bytes, float]] = []
            if self._echo_chain_needed():
                if not self._echo_chain_live:
                    self._echo_chain_live = True
                    flushed = self._flush_preroll()
                window = _WINDOW_UNSET
                if self.canceller is not None and self._canceller_enabled:
                    # Task vrel11 (issue #166): ONE window per microphone chunk. The delay lock,
                    # the wide anchor, the pilot pair and the canceller all read the SAME
                    # reference for these samples; before this they each re-derived it from the
                    # timeline, and any stage that moved ``_echo_travel`` mid-chunk made the next
                    # stage read a DIFFERENT window than the one that proved it. The stages take
                    # it as given - the trade is that a travel re-parked in this chunk shows up in
                    # their windows one chunk later, never inside the chunk.
                    window = self._reference_window(len(pcm) // 2)
                    self._maybe_estimate_delay(pcm, window)
                pcm = self._mix_or_passthrough(pcm, window)
            else:
                self._echo_chain_live = False
                pcm = self._idle_chunk(pcm)

        level = self._rms(pcm)
        try:
            for pre_pcm, pre_level in flushed:
                if self._on_audio is not None:
                    self._on_audio(pre_pcm, pre_level)
            if self._on_audio is not None:
                self._on_audio(pcm, level)
            now = time.monotonic()
            if on_level is not None and now - self._last_level_emit >= 0.05:
                self._last_level_emit = now
                # Task vdict5 (crhy/voxa#188): the level tap carries this chunk's
                # loudest sample too, so the Preferences meter's peak hold and
                # "clipped" latch see the real peak, not just the RMS.
                on_level(level, self._peak(pcm))
        except Exception as exc:  # noqa: BLE001 - callback boundary
            if self._on_error is not None:
                self._on_error(str(exc))
            return gst.FlowReturn.ERROR
        return gst.FlowReturn.OK

    def _reference_window(self, samples: int) -> np.ndarray | None:
        """The reference samples the microphone chunk of ``samples`` could be hearing.

        With a render timeline (roadmap task 1) the answer comes from the clock: the buffer's arrival
        time minus the capture latency is the moment its first sample was captured, and the timeline
        says which of her own rendered samples were audible then. Without one the ring is used, aligned
        by the anchor the monitor's first sample happened to land on.
        """
        if (self.timeline is not None and self._last_arrival is not None
                and self.timeline.total > 0):
            mic_start, _end = self.capture_clock.stamp(self._last_arrival, samples)
            window = self.timeline.reference_window(mic_start=mic_start, length=samples,
                                                  echo_travel=self._echo_travel)
            # Task v11c step 3: a blank window while her reply is on the timeline is a
            # stamp/ring disagreement, not silence - name it with the numbers. (A reply that has
            # not started or has drained legitimately blanks.) Issue #165: the field measured
            # ~60 of these lines per second with idle capture - the diagnostic is still worth
            # having, but rate-limited, never per chunk.
            if window is not None and not np.any(window):
                self._blank_log_suppressed += 1
                now = time.monotonic()
                if now - self._last_blank_log >= BLANK_WINDOW_LOG_SECONDS:
                    log.info("reference window blank: mic_start=%.3f total=%.1f arrival=%.3f "
                             "latency=%s (%d blank windows in the last %.0f s)",
                             mic_start, self.timeline.total,
                             self._last_arrival, self.capture_clock.latency,
                             self._blank_log_suppressed, now - self._last_blank_log)
                    self._last_blank_log = now
                    self._blank_log_suppressed = 0
            return window
        if self._ref_ring is None:
            return None
        if self._ref_anchor is None and self._ref_ring.total > 0:
            # The monitor's first sample landed. Anchor reference position 0 to the microphone
            # position of the same moment, shifted by this chunk's length: the raw
            # ``mic_counter - ring.total`` anchor lands the served window exactly on the ring's
            # produced edge, so every frame of a live monitor reference came back zero-padded and
            # the canceller never saw a reference to fit (crhy/voxa#72). With the shift the window
            # is the ring's last ``samples`` - the pair the microphone chunk is hearing now.
            self._ref_anchor = self._mic_counter + samples - self._ref_ring.total
        return self._ref_ring.window(self._mic_counter - (self._ref_anchor or 0), samples)

    def _mix_or_passthrough(self, pcm: bytes, window: Any = _WINDOW_UNSET) -> bytes:
        """Clean ``pcm`` against the reference when a canceller is active; never break recording.

        Task vrel11 (issue #166): ``window`` is the reference window the capture path built once
        for this chunk; the default recomputes it for direct callers."""
        # Issue #157: ONE canceller snapshot per chunk, taken under the epoch lock (re-entrant
        # with _on_sample's hold). A concurrent epoch publishes its replacement only after this
        # returns, so this chunk is processed entirely with the instance snapshotted here -
        # never a None window, never an instance closed underneath it, never a mixture of the
        # old canceller with the new epoch's flushed reference.
        with self._epoch_lock:
            canceller = self.canceller
            if canceller is None or not self._canceller_enabled:
                self._mic_counter += len(pcm) // 2
                return pcm
            if window is _WINDOW_UNSET:
                window = self._reference_window(len(pcm) // 2)
            if window is None:
                self._mic_counter += len(pcm) // 2
                return pcm
            try:
                self._note_mic_level(pcm)
                if self.reference_via() == "timeline":
                    self._ref_level = self._reference_rms(window)
                    cleaned = clean_chunk(pcm, window, canceller)
                else:
                    cleaned = mix_chunk(pcm, self._ref_ring, self._mic_counter, canceller,
                                        self._ref_anchor or 0)
            except Exception as exc:  # noqa: BLE001 - recording must never break
                # vfix4: one bad chunk is not a dead canceller. Count consecutive failures and keep
                # the canceller alive so later chunks retry it; give up for the session only after
                # many in a row (rc6 killed echo cancelling for the whole session on one IndexError).
                self._canceller_failures += 1
                if not self._canceller_logged:
                    log.warning("echo canceller failed; using raw microphone: %s", exc)
                    self._canceller_logged = True
                if self._canceller_failures >= CANCELLER_FAILURE_LIMIT:
                    log.warning("echo canceller failed %d chunks in a row; echo cancelling is off "
                                "for this session", self._canceller_failures)
                    self._canceller_enabled = False
                self._mic_counter += len(pcm) // 2
                return pcm
            self._canceller_failures = 0
            cleaned = self._residual_stage(cleaned, pcm, window)
            # f173: stage the frame the joint double-talk gate will read on the hearing worker. No
            # model runs here: the bytes plus the delay/margin/ERLE the canceller and mask measured.
            self._note_joint_frame(cleaned, pcm, window)
            self._mic_counter += len(pcm) // 2
            return cleaned

    def _note_mic_level(self, pcm: bytes) -> None:
        """Remember the loudest microphone level she is learning at, for :func:`anccal.profile_is_current`."""
        samples = np.frombuffer(pcm, dtype="<i2")
        if not samples.size:
            return
        peak = float(np.max(np.abs(samples.astype(np.float64)))) / 32768.0
        if peak > self.hearing_level:
            self.hearing_level = peak

    def _note_joint_frame(self, cleaned: bytes, mic_bytes: bytes, ref: np.ndarray) -> None:
        """Roadmap task 5 (f173): park one cleaned frame for the barge-in joint gate.

        The capture thread has no business running a model (handoff 6.8), so this only keeps the
        three sample streams the DoubleTalkGate needs plus the scalars the shipping chain already
        measured: the delay the lock drove the canceller at, the residual mask's per-band margin
        over its OWN prediction at that delay, and the running ERLE of the cleaned output. The
        hearing worker drains the ring (``drain_joint_frames``), runs the cleaned-stream Silero and
        the gate there, and hands the joint verdicts back to ``window._hearing_evidence``.
        """
        if self.canceller is None or not self._canceller_enabled:
            return
        try:
            mic = np.frombuffer(mic_bytes, dtype="<i2").astype(np.float64) / 32768.0
            out = np.frombuffer(cleaned, dtype="<i2").astype(np.float64) / 32768.0
            erle = erle_db(mic, out)
            mask = self._residual_mask
            margin = (float(mask.band_margin_db)
                      if mask is not None and np.isfinite(mask.band_margin_db) else None)
            delay = int(self.canceller.delay_samples)
            # The gate's coherence half reads only where the lock PROVED the frame (the exact
            # render-timeline delay), never a drifting estimate - f132's blocker, f168 shipped the
            # lock. AEC3 owns its delay internally, so it always counts as healthy.
            align_healthy = bool(self.delay_confident
                                 or getattr(self.canceller, "delay_managed_internally", False))
            ref_power = float(np.mean(np.asarray(ref, dtype=np.float64) ** 2))
            ref_active = bool(ref_power > MIN_REFERENCE_POWER)
            with self._joint_lock:
                if len(self._joint_frames) == self._joint_frames.maxlen:
                    self._joint_dropped += 1
                self._joint_frames.append((cleaned, mic_bytes,
                                           np.asarray(ref, dtype=np.float64),
                                           delay if delay > 0 else None, margin, erle,
                                           align_healthy, ref_active))
        except Exception as exc:  # noqa: BLE001 - the tap must never break the recording
            # Issue #170: once per episode at WARNING - the joint gate losing its evidence is a
            # degradation the log has to carry, not a debug detail.
            if not self._joint_tap_logged:
                self._joint_tap_logged = True
                log.warning("joint-evidence tap skipped: %s", exc)

    def drain_joint_frames(self) -> list[tuple]:
        """Take every frame staged since the last drain (the hearing worker consumes them).

        The capture appends under the lock and the worker drains it whole, so each frame is fed to
        the gate exactly once and contiguously; a full ring drops the oldest (a counted drop, the
        degraded path), never a silent loss of the start of a turn.
        """
        with self._joint_lock:
            frames = list(self._joint_frames)
            self._joint_frames.clear()
        return frames

    def _reset_joint_frames(self) -> None:
        """A capture/mode epoch is a new echo path: drop frames staged under the old one."""
        with self._joint_lock:
            self._joint_frames.clear()
        self._joint_tap_logged = False  # issue #170: the new episode may warn about its own tap

    def _residual_stage(self, cleaned: bytes, mic_bytes: bytes, ref: np.ndarray) -> bytes:
        """Roadmap task 4 on the EXACT-DELAY output (task f171, issue #72).

        The residual suppressor runs ON THE CANCELLER'S OWN OUTPUT with the same reference
        window the canceller just heard: it predicts the residue the linear stage left per band
        (:class:`voxa.refmask.LockedResidualMask`, the f131 machinery with the delay the lock
        proved handed to it by :meth:`voxa.refmask.ReferenceMask.set_delay`, so the reference it
        reads and the canceller's residue are the SAME pair). The canceller is unchanged and
        stays the only AEC owner: the mask is a spectral gain on its output, not a second
        canceller, and it engages only while one of her TTS turns is live (plus its echo tail):
        over continuous media there is no reply of hers to protect, so the stage stays out of
        the way and the linear canceller owns the music alone (crhy/voxa#72). A frame the mask
        can not explain is kept, never deleted.

        A mask failure degrades the stage alone, visibly: the cleaned stream still carries the
        canceller's verdict, exactly as it did before this task. Issue #170: the degradation is
        per-TURN - a failed mask is rebuilt for the next turn of hers, never kept dead for the
        whole session on one bad frame.
        """
        timeline = self.timeline
        turn = timeline.turn if timeline is not None else None
        turn_id = turn.id if turn is not None else None
        if self._residual_mask is None:
            # Issue #170: the rebuild waits for a DIFFERENT live turn of hers - retrying inside
            # the failed turn would rebuild, raise and warn every frame when the failure is no
            # one-frame accident. The carry belongs to the old mask instance: the stage below
            # zeroes it whenever the carry's mask is not the live one.
            if (self._residual_retry and timeline is not None and timeline.turn_is_live()
                    and turn_id != self._residual_retry_turn):
                self._residual_mask = LockedResidualMask(rate=REFERENCE_RATE)
                self._residual_retry = False
                self._residual_retry_turn = None
            else:
                return cleaned
        # crhy/voxa#72: the residual stage rides on a live TTS turn only. Over continuous media
        # (music) the reference never rests, so the mask would suppress the near end too and
        # distort the user's voice; there the linear canceller alone owns the music.
        if timeline is not None and not timeline.turn_is_live():
            return cleaned
        try:
            mic = np.frombuffer(mic_bytes, dtype="<i2").astype(np.float64) / 32768.0
            out = np.frombuffer(cleaned, dtype="<i2").astype(np.float64) / 32768.0
            # The running ERLE of the LINEAR canceller: where it removed little, the mask
            # subtracts deeper (roadmap task 4's over-subtraction ramp).
            self._residual_mask.set_running_erle(erle_db(mic, out))
            masked = np.clip(self._residual_mask.process(out, np.asarray(ref, dtype=np.float64)),
                             -1.0, 1.0)
            # Issue #154: the mask holds back its last frame-1 samples (their WOLA frame is not
            # complete until more audio arrives) and emits them on a later call, so its raw
            # output is never chunk-aligned. Carry that boundary and return EXACTLY len(chunk):
            # emit the first len(chunk) samples of the mask's own stream, and where its warm-up
            # has not covered a sample yet pad with the canceller's output - counted, never
            # deleted. The carry belongs to the mask instance it was built against: a fresh mask
            # (capture start, epoch change, mode change) starts with an empty carry.
            if self._residual_carry_mask is not self._residual_mask:
                self._residual_carry = np.zeros(0, dtype=np.float64)
            self._residual_carry_mask = self._residual_mask
            carry = np.concatenate([self._residual_carry, masked])
            n = out.size
            if carry.size >= n:
                emit = carry[:n]
                self._residual_carry = carry[n:]
            else:
                self._residual_gap_samples += n - carry.size
                emit = np.concatenate([carry, out[carry.size:n]])
                self._residual_carry = np.zeros(0, dtype=np.float64)
            emit = np.clip(np.rint(emit * 32767.0), -32768, 32767)
            return emit.astype("<i2").tobytes()
        except Exception as exc:  # noqa: BLE001 - recording must never break
            log.warning("residual echo stage failed; keeping the canceller's output: %s", exc)
            # Issue #170: dead for THIS turn only - the next turn of hers rebuilds the mask.
            self._residual_mask = None
            self._residual_retry = True
            self._residual_retry_turn = turn_id
            return cleaned

    def _maybe_estimate_delay(self, pcm: bytes, window: Any = _WINDOW_UNSET) -> None:
        """Track the echo delay and the clock drift continuously (roadmap task 3), through
        the exact lock issue #72/task f168 shipped: the render timeline's :class:`ExactAligner`
        lock (roadmap Hearing 2) drives the canceller's reference while it is proven, and the
        task-3 estimate (:class:`voxa.anc.DelayTracker`) keeps it pointed while it is not -
        visibly degraded, never silently.

        The GCC-PHAT fallback over the first 0.5 s of every TTS utterance gives the coarse
        offset, re-estimated every 0.5 s after that: the slope of the estimates is the clock
        drift in ppm (above 50 ppm the drift flag latches and the interpolated offsets resample
        the reference), and an abrupt jump is an explicit epoch the drift never sees. The
        canceller NEVER rebuilds per sentence: only its reference offset is re-pointed, its
        filter, convergence and double-talk state carry across utterances.

        Task vrel11 (issue #166): ``window`` is the reference window the capture path already
        built for this chunk, so every stage below reads the SAME reference; the default
        recomputes it for direct callers."""
        if window is _WINDOW_UNSET:
            window = self._reference_window(len(pcm) // 2)
        # Task v11c step 4: the wide anchor runs whatever the canceller does with the delay,
        # dtln included - that mode owns the delay internally and reported nothing, which is
        # exactly why no "echo delay:" line ever appeared live.
        self._observe_wide_anchor(pcm, ref=window)
        self._observe_pilot(pcm, ref=window)
        if (getattr(self.canceller, "delay_managed_internally", False)
                and self._echo_mode == "dtln"):
            # Task v11c step 3: the neural stage owns its delay inside its 32 ms analysis
            # window, but the reference it is HANDED must still start at the right place:
            # the exact lock measures the map-vs-microphone travel per chunk and
            # _reference_window reads at it. Tracked continuously, like every lock.
            # vrel11: deliberately UNSHIFTED - this stage is what MEASURES the travel the
            # shared window is shifted by, so it must not read a window that travel moved.
            self._fit_echo_travel(pcm)
            self._delay_done = True
            return
        if self._delay_done:
            return
        if getattr(self.canceller, "delay_managed_internally", False):
            # AEC3 estimates the delay itself and does not report one; the flag it carries
            # (apply_clock_drift) and its own estimator stay in charge. The estimator here
            # is done: nothing to build, AEC3 is never replaced by the NLMS canceller.
            self._delay_done = True
            return
        if self._delay_lock is None:
            self._delay_lock = ExactDelayLock(
                sample_rate=REFERENCE_RATE, canceller=self.canceller)
            self._seed_delay_lock()
        if window is None:
            return
        mic = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        update = self._delay_lock.observe(
            self._mic_counter / REFERENCE_RATE, mic, np.asarray(window, dtype=np.float32))
        if update == "lock" and self._residual_mask is not None:
            # f171 (roadmap task 4 on the exact-delay output): the mask reads its reference at
            # the SAME delay the canceller was just driven at, so every band ratio, every held
            # tail and the 6 dB near-end rule all see the pair the lock proved. Before the
            # first lock nothing is handed and the mask estimates its own lag (the pre-f169
            # behaviour); a degraded frame never hands the mask a delay the canceller is NOT
            # using, so it never passes a verdict measured against an unmeasured alignment.
            self._residual_mask.set_delay(float(self._delay_lock.delay_frac))
        if update == "lock":
            if not self._delay_lock_logged:
                log.info("echo delay: exact lock at %.3f ms (drift %.1f ppm)",
                         float(self._delay_lock.delay_frac) / REFERENCE_RATE * 1000.0,
                         self._delay_lock.drift_ppm)
                self._delay_lock_logged = True
        elif update == "estimate":
            if not self._delay_degraded_logged:
                log.info("echo delay: exact lock not yet confident; the estimated delay "
                         "drives the reference (degraded: lock unproven, never raw audio)")
                self._delay_degraded_logged = True
            est = self._delay_lock.tracker.last_update
            if est is not None and est["kind"] != "track":
                log.info("echo delay %s: %d samples (%.3f s), drift %.1f ppm", est["kind"],
                         est["delay_samples"], est["delay_samples"] / REFERENCE_RATE,
                         est["drift_ppm"])

    def _fit_echo_travel(self, pcm: bytes) -> None:
        """Task v11c step 3 for DTLN: measure the map-vs-microphone travel with the exact
        lock on the UNSHIFTED pair, and move the reference read by it. The neural stage
        learns the echo delay itself; what it cannot learn is where the render map parked
        the samples it is handed - v11b's +-480 ms straddle and this run's alternating
        residuals are that parking error, and the lock is how the rest of the fleet fits it.
        """
        if self.timeline is None or self._last_arrival is None or self.timeline.total <= 0:
            return
        n = len(pcm) // 2
        mic_start, _end = self.capture_clock.stamp(self._last_arrival, n)
        ref = self.timeline.reference_window(mic_start=mic_start, length=n)
        if ref is None:
            return
        if self._delay_lock is None:
            # canceller=None: the neural stage is not driven by an offset, only observed.
            self._delay_lock = ExactDelayLock(sample_rate=REFERENCE_RATE)
            self._seed_delay_lock()
        mic = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self._delay_lock.observe(self._mic_counter / REFERENCE_RATE,
                                 mic[:ref.size], np.asarray(ref, dtype=np.float32)[:mic.size])
        if not self._delay_lock.delay_confident:
            return
        travel = float(self._delay_lock.delay_frac) / REFERENCE_RATE
        # Issue #72, task v11d: the render anchor parks the echo at a NEGATIVE travel - the
        # microphone carries the map's samples ~34 ms before the anchor promised they were
        # audible (chirp probe: -33.6..-34.6 ms, spread 0.9 ms). The old 0..1 s range threw
        # the honest lock away, so DTLN stayed handed the reference at travel 0 and its
        # residual sat +13..+32 dB above the echo. Accept a sane signed travel.
        if not -0.5 <= travel <= 1.0:
            return
        if abs(travel - self._echo_travel) > 0.02:
            self._echo_travel = travel
            if not self._echo_travel_logged:
                log.info("echo delay: exact lock at %.1f ms travel (drift %.1f ppm)",
                         travel * 1000.0, self._delay_lock.drift_ppm)
                self._echo_travel_logged = True

    _ANCHOR_CAP_S = 1.5
    _ANCHOR_GAP_FRAMES = 40
    _ANCHOR_SEARCH_S = 0.4

    def _observe_wide_anchor(self, pcm: bytes, ref: Any = _WINDOW_UNSET) -> None:
        """Accumulate one reply of (microphone, aligned reference) and anchor it once per reply.

        The reference window is the aligned one (:meth:`_reference_window`: what the render
        timeline says should be audible at these microphone samples), so the cross-correlation's
        peak lag IS the map-vs-microphone disagreement - the number v11b measured at +-480 ms
        straddling, which is why the search is capped at +-400 ms (the straddle was this search
        landing on a junk path outside every sane travel) and only a prominence-gated peak
        inside it parks the reference. The sign is the echo's own travel (+ = the microphone
        hears the reference after the map promised it)."""
        if ref is _WINDOW_UNSET:
            ref = self._reference_window(len(pcm) // 2)
        st = self._anchor
        if ref is None:
            st["gap"] += 1
            if not st["done"] and st["gap"] >= 10 and st["mic"]:
                # The reply ended before the cap: anchor what it rendered.
                self._finish_wide_anchor()
                st["done"] = True
            if st["done"] and st["gap"] >= self._ANCHOR_GAP_FRAMES:
                # The reply ended: the next reply re-anchors.
                st["mic"], st["ref"], st["gap"], st["done"] = [], [], 0, False
            return
        st["gap"] = 0
        if st["done"]:
            return
        st["mic"].append(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)
        st["ref"].append(np.asarray(ref, dtype=np.float32))
        if sum(a.size for a in st["mic"]) >= int(self._ANCHOR_CAP_S * REFERENCE_RATE):
            self._finish_wide_anchor()
            st["done"] = True

    def _energy_peak(self, mic: np.ndarray, ref: np.ndarray, span: int):
        """Signed sub-sample peak lag of an energy cross-correlation over +-``span``.

        Returns ``(lag, prominence, at_edge)``: lag is fractional samples (negative = the
        microphone carries the map's samples before the map said they were audible),
        prominence is the peak over the median of the search, at_edge flags a peak pinned
        to the edge of the search (an unresolved path, not a travel)."""
        nfft = 1
        while nfft < 2 * min(mic.size, ref.size) - 1:
            nfft <<= 1
        corr = np.fft.irfft(np.fft.rfft(mic, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)
        # lag k (0..n-1) = mic[i]*ref[i-k]; negative lags live at nfft - k.
        idx = list(range(1, span + 1)) + list(range(nfft - span, nfft))
        window = corr[idx]
        peak_i = int(np.argmax(window))
        lag = idx[peak_i]
        lag = lag if lag < nfft // 2 else lag - nfft
        peak = float(window[peak_i])
        # Sub-sample parabola through the peak (the same fine step the exact lock takes).
        if 0 < peak_i < window.size - 1:
            left, mid, right = window[peak_i - 1], peak, window[peak_i + 1]
            denom = left - 2.0 * mid + right
            if denom != 0.0:
                lag += float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
        prominence = peak / max(1e-9, float(np.median(np.abs(window))))
        return lag, prominence, abs(lag) > 0.9 * span

    def _finish_wide_anchor(self) -> None:
        st = self._anchor
        mic = np.concatenate(st["mic"]) if st["mic"] else np.zeros(0, np.float32)
        ref = np.concatenate(st["ref"]) if st["ref"] else np.zeros(0, np.float32)
        n = min(mic.size, ref.size)
        if n < int(0.6 * REFERENCE_RATE):
            return
        mic, ref = mic[:n], ref[:n]
        span = min(int(self._ANCHOR_SEARCH_S * REFERENCE_RATE), n // 2)
        lag, prominence, at_edge = self._energy_peak(mic, ref, span)
        self._anchor_ms = lag * 1000.0 / REFERENCE_RATE
        log.info("echo delay: %+.0f ms (wide cross-correlation: %.1f s of microphone, "
                 "+-%.0f ms search, prominence %.1f)",
                 self._anchor_ms, n / REFERENCE_RATE, self._ANCHOR_SEARCH_S * 1000.0, prominence)
        # The reading is only a parking candidate when it is a resolved peak, well inside
        # the search (a peak pinned to the edge is an unresolved path, not a travel).
        if prominence >= 8.0 and not at_edge:
            self._apply_anchor_travel(self._echo_travel + lag / REFERENCE_RATE)

    def _apply_anchor_travel(self, travel: float) -> None:
        """Task v11d: park the reference read at the wide anchor's travel while the exact
        lock cannot prove one. On the live microphone the echo is only a few percent of the
        captured energy, so the lock's confidence gates (built for the bench's strong echo)
        never confirm, and DTLN stayed handed the reference at travel 0 - 31 ms off the
        measured travel, outside its own 32 ms learning window, and its residual sat
        +13..+32 dB above the echo. The wide anchor over the whole reply measures that
        travel honestly (the v11d probe: +-25.6..-31.4 ms agreement); it is not confident,
        so it parks the reference rather than claiming a lock. The exact lock still wins:
        it re-points every frame, and the anchor only lands within +-80 ms of wherever the
        last parking left off (the anchor accumulates ALREADY-PARKED reference windows, so
        its reading is the residual of the current travel, converging toward the truth).
        """
        if self._delay_lock is not None and self._delay_lock.delay_confident:
            return
        if self._echo_travel and abs(travel - self._echo_travel) > 0.08:
            return
        if abs(travel - self._echo_travel) <= 0.01:
            return
        self._echo_travel = travel
        if not self._echo_travel_logged:
            log.info("echo delay: reference parked at %.1f ms travel (wide anchor, "
                     "lock unproven)", travel * 1000.0)
            self._echo_travel_logged = True

    _PILOT_BUFFER_S = 1.4
    _PILOT_SEARCH_S = 0.4
    _PILOT_PROMINENCE = 12.0
    # Task v11d (rhY's 21:48 note): a pilot peak this clean (>= 30 dB over the search's
    # median) has SEEN the echo path; the probe measured ~53 dB, repeats agreeing within
    # 0.3 ms. That, not speech self-similarity, is what marks the lock confident at once.
    _PILOT_SEED_PROMINENCE = 31.6
    _PILOT_SEED_AGREE_S = 0.002  # repeats agree: 2 ms

    @staticmethod
    def _pilot_template() -> np.ndarray:
        """Task v11d: the KNOWN pilot chirp (voxa.speech.pilot_wav_bytes) as float32 mono.

        The whole point of a pilot is that it is KNOWN: cross-correlating the microphone
        against the TEMPLATE (the probe's method) has the chirp's full matched-filter
        gain (~53 dB on the live mic), while correlating the microphone against the MAP
        read back through an unaligned reference dilutes the same echo against the noise
        floor and lands on a spurious near-zero peak (the v11k run measured prominence
        14 at travel -4.2 ms against the probe's -45 ms)."""
        import io
        import wave

        from .speech import pilot_wav_bytes
        with wave.open(io.BytesIO(pilot_wav_bytes())) as wav:
            return (np.frombuffer(wav.readframes(-1), "<i2").astype(np.float32) / 32768.0)

    def _template_onset(self, signal: np.ndarray, template: np.ndarray):
        """Where the known chirp appears in ``signal``: (valid-correlation peak index,
        prominence = peak / median(|corr|)). None when the signal is too short or the
        peak is not a resolved echo."""
        if signal.size < template.size + 256:
            return None, 0.0
        corr = np.correlate(signal, template, mode="valid")
        peak_i = int(np.argmax(corr))
        prominence = float(corr[peak_i]) / max(1e-9, float(np.median(np.abs(corr))))
        return peak_i, prominence

    def note_pilot_playback(self) -> None:
        """Task v11d: a calibration chirp is being rendered through the tapped pipeline.

        On the live microphone the echo is only a few percent of the captured energy, so
        no reply's CONTENT resolves its own travel (the v11d measurements: the exact lock's
        confidence gates never pass, and the wide anchor over one reply sits at the noise
        floor). A known chirp does: its matched-filter gain is time-bandwidth, so one 0.35
        second pilot parks the reference read at the map-vs-microphone travel before the
        first reply needs the alignment, and every reply's attribution reads a DTLN that
        was handed a reference with a fighting chance to cancel."""
        self._pilot = {"mic": [], "ref": [], "done": False, "silent": 0}
        # Task v11d (rhY's 21:48 note): a chirp seen in an earlier session on this exact
        # device pair (same sink, same microphone, same sample rate) locks the aligner
        # INSTANTLY - the physical delay does not move between conversations, only
        # re-searching speech made it look like it did.
        if self._echo_seed is None and self.hearing_sink and self.hearing_microphone:
            seed = anccal.echo_seed(anccal.load_profile(self.hearing_sink,
                                                        self.hearing_microphone),
                                    REFERENCE_RATE)
            if seed is not None:
                self._echo_seed = seed / 1000.0
                if self._delay_lock is not None:
                    self._delay_lock.seed_delay(seed)
                log.info("echo delay: locked instantly from the saved pilot seed "
                         "(%.1f ms travel)", seed)

    def _observe_pilot(self, pcm: bytes, ref: Any = _WINDOW_UNSET) -> None:
        st = getattr(self, "_pilot", None)
        if st is None or st["done"]:
            return
        if ref is _WINDOW_UNSET:
            ref = self._reference_window(len(pcm) // 2)
        if ref is not None and np.any(ref):
            st["silent"] = 0
            st["mic"].append(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)
            st["ref"].append(np.asarray(ref, dtype=np.float32))
        else:
            st["silent"] += 1
        # The pilot is 0.35 s: the map is silent again soon after. Resolve when the pairs
        # span the cap, or when the reference has clearly moved past it - either way the
        # matched filter has all the pilot it will ever get.
        if st["mic"] and (sum(a.size for a in st["mic"]) >= int(self._PILOT_BUFFER_S * REFERENCE_RATE)
                          or st["silent"] >= 4):
            st["done"] = True
            self._finish_pilot()

    def _finish_pilot(self) -> None:
        st = self._pilot
        mic = np.concatenate(st["mic"]) if st["mic"] else np.zeros(0, np.float32)
        ref = np.concatenate(st["ref"]) if st["ref"] else np.zeros(0, np.float32)
        n = min(mic.size, ref.size)
        if n < int(0.5 * REFERENCE_RATE):
            return
        mic, ref = mic[:n], ref[:n]
        # Task v11d: correlate BOTH against the KNOWN chirp (the probe's method), not the
        # microphone against the map: the map read back through an unaligned reference
        # dilutes the same echo against the noise floor and lands on a spurious near-zero
        # travel (the v11k run measured prominence 14 at -4.2 ms where the probe saw 53 dB
        # at -45 ms). Travel = where the chirp appears in the microphone minus where it
        # appears in the map, on one capture clock: negative = the microphone carries it
        # before the map made it audible.
        try:
            template = self._pilot_template()
        except (OSError, ValueError, TypeError):
            return
        mi, mprom = self._template_onset(mic, template)
        ri, rprom = self._template_onset(ref, template)
        prominence = min(mprom, rprom)
        last = n - template.size
        if mi is None or ri is None or prominence < self._PILOT_PROMINENCE:
            log.info("echo pilot: unresolved (prominence %.1f): travel left to the "
                     "lock and the anchor", prominence)
            return
        if mi in (0, last) or ri in (0, last):
            log.info("echo pilot: unresolved (peak pinned to the edge of the capture): "
                     "travel left to the lock and the anchor")
            return
        travel = (mi - ri) / REFERENCE_RATE
        # Task v11d (rhY's 21:48 note): a RESOLVED chirp always narrows the exact lock's
        # tracking window to its travel (speech can no longer hunt +-400 ms of
        # reflections); it is CONFIDENT at once only when the peak is clean (SNR >=
        # 30 dB) or the repeats agree - the saved seed for this device pair landing
        # within 2 ms of this chirp, the spread the probe measured at 0.3 ms.
        self._pilot_prominence = prominence
        agrees = (self._echo_seed is not None
                  and abs(travel - self._echo_seed) <= self._PILOT_SEED_AGREE_S)
        confident = prominence >= self._PILOT_SEED_PROMINENCE or agrees
        self._echo_seed = travel
        self._echo_travel = travel
        if self._delay_lock is None:
            self._delay_lock = ExactDelayLock(sample_rate=REFERENCE_RATE,
                                              canceller=self.canceller)
        self._delay_lock.seed_delay(travel * REFERENCE_RATE, confident=confident)
        if confident:
            self._save_echo_seed(travel, prominence)
        log.info("echo delay: pilot %s the reference at %.1f ms travel "
                 "(matched-filter prominence %.1f%s)",
                 "SEEDS" if confident else "narrows the lock around",
                 travel * 1000.0, prominence,
                 ", repeats agree" if agrees else "")

    def _seed_delay_lock(self) -> None:
        """Task v11d (rhY's 21:48 note): a fresh lock starts AT the pilot chirp's travel
        when a chirp has already seen this path (this session, or the saved profile for
        this device pair) - the physical delay does not move between replies; only
        re-searching speech made it jump between 40, 368 and -93 ms."""
        if self._delay_lock is not None and self._echo_seed is not None:
            self._delay_lock.seed_delay(self._echo_seed * REFERENCE_RATE)

    def _save_echo_seed(self, travel: float, prominence: float) -> None:
        """Remember the chirp's travel for this device pair (voxa/anccal.py profile).

        Issue #183: this runs on the CAPTURE thread, which must not pay for the profile write's
        disk I/O. The device pair and the resolved numbers are snapshotted here and the write
        runs on a named daemon thread (the DTLN build's reasoning); stop() joins that thread, so
        the seed lands before the session ends.
        """
        sink, source = self.hearing_sink, self.hearing_microphone
        if not sink or not source:
            return
        worker = threading.Thread(target=self._write_echo_seed, args=(sink, source, travel, prominence),
                                  name="voxa-echo-seed", daemon=True)
        self._echo_seed_worker = worker
        worker.start()

    def _write_echo_seed(self, sink: str, source: str, travel: float, prominence: float) -> None:
        """The echo-seed profile write, off the capture thread (voxa-echo-seed)."""
        try:
            anccal.save_echo_seed(sink, source, travel * 1000.0, prominence, REFERENCE_RATE)
        except (OSError, ValueError, TypeError):
            log.info("could not save the echo seed for %s/%s", sink, source)

    @property
    def wide_anchor_ms(self) -> float | None:
        """The last wide cross-correlation anchor (None until the first reply is anchored)."""
        return self._anchor_ms

    @staticmethod
    def _rms(pcm: bytes) -> float:
        samples = np.frombuffer(pcm, dtype="<i2")
        if not samples.size:
            return 0.0
        stride = max(1, samples.size // 2048)
        chosen = samples[::stride].astype(np.float64)
        return float(np.sqrt(np.mean(chosen * chosen)))

    @staticmethod
    def _peak(pcm: bytes) -> float:
        """The loudest int16 sample of this chunk (0..32768) for the level tap's peak hold.

        Widened to int32 first: ``abs(-32768)`` overflows int16 back to itself.
        """
        samples = np.frombuffer(pcm, dtype="<i2")
        if not samples.size:
            return 0.0
        return float(np.max(np.abs(samples.astype(np.int32))))

    @staticmethod
    def _reference_rms(window: Any) -> float:
        """The RMS of a served float reference window on the microphone's int16 scale.

        ``_rms`` weighs the microphone bytes; the reference arrived as float samples, so the two
        numbers have to agree on one scale (vx09: the barge-in gate's ``ref_level01`` and the
        reply stats read ``reference_level()``, and on the own-render path it stayed 0.0).
        """
        arr = np.asarray(window, dtype=np.float64)
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr * arr)) * 32768.0)

    def _on_bus_error(self, _bus, message) -> None:
        error, debug = message.parse_error()
        detail = f"{error.message}"
        if debug:
            detail = f"{detail} ({debug})"
        self._pipeline_failed(detail)

    def _on_bus_eos(self, _bus, _message) -> None:
        """Issue #158: EOS on the capture bus means the source starved or went away - the same
        failure path as an error message, so the app hears about it and the pipeline comes down."""
        self._pipeline_failed("the capture source reached end-of-stream (starved or disconnected)")

    def _pipeline_failed(self, detail: str) -> None:
        """The ONE failure path for the capture bus: tell the app, then tear the pipeline down.

        Issue #158: the app's callback is guarded - a callback that raises must not skip stop(),
        or the session is left with a dead pipeline and no way back.
        """
        if self._on_error is not None:
            try:
                self._on_error(detail)
            except Exception:  # noqa: BLE001 - the teardown must run even if the callback fails
                log.exception("the app's capture-error callback raised; tearing the pipeline down anyway")
        self.stop()

    @property
    def is_active(self) -> bool:
        """True while a capture pipeline exists, i.e. the microphone may be recording."""
        return self.pipeline is not None

    def reference_power(self, samples: int = 1600) -> float:
        """Power of the reference over the most recent ~100 ms (0.0 with no reference source).

        Attribution evidence, read-only: "is the speaker path live at this moment" is handoff 6.3's
        first stream. The window is the canceller's own block size scale, so a reply that stopped
        a moment ago still counts while its echo is in flight.

        Issue #72 / task v08: while one of her turns is LIVE this read is the turn's own render
        (voxa/timeline.py ``turn_reference_window``) - continuous across the gaps between the
        pieces of a reply and over the echo tail - so a mid-reply moment never reads silent.
        That reading used to credit her own voice to the user, which is how she answered herself.
        """
        window = self._attribution_reference_window(max(1, int(samples)))
        if window is None:
            return 0.0
        return float(np.mean(np.asarray(window, dtype=np.float64) ** 2)) if len(window) else 0.0

    def _attribution_reference_window(self, samples: int) -> np.ndarray | None:
        """The reference window for ATTRIBUTION: the canceller keeps the exact-aligned read.

        Falls back to :meth:`_reference_window` when no render timeline is answering, or when no
        turn of hers is live (a silent reference is then honest: nothing is playing).
        """
        timeline = self.timeline
        if timeline is None or self._last_arrival is None or timeline.total <= 0:
            return self._reference_window(samples)
        mic_start, _end = self.capture_clock.stamp(self._last_arrival, samples)
        if not timeline.turn_is_live(mic_start):
            return timeline.reference_window(mic_start=mic_start, length=samples)
        return timeline.turn_reference_window(moment=mic_start, length=samples)

    def echo_measurements(self) -> tuple[float, float | None, float | None]:
        """(reference_power, echo_explained_db, residual_db) of the last block the canceller fitted.

        ``None`` for the two dB fields means this path has no echo model to measure with (echo off,
        or no reference sink): the attribution decision then says so instead of guessing.
        """
        if self.canceller is None or not self._canceller_enabled:
            return self.reference_power(), None, None
        return self.reference_power(), self.canceller.echo_explained_db, self.canceller.residual_power_db

    @property
    def guard_frames(self) -> int:
        """Frames the canceller's guard passed through raw (issue #170): AEC3 raised, returned a
        wrong-size/non-finite frame, or was louder than the microphone. 0 when the canceller is
        the NLMS path (which has no such counter) or there is no canceller at all."""
        return int(getattr(self.canceller, "guard_frames", 0) or 0)

    @property
    def pilot_prominence(self) -> float | None:
        """The matched-filter prominence (peak / median) of the last RESOLVED pilot chirp,
        or None while none has resolved on this path (task v11d)."""
        return self._pilot_prominence

    def echo_travel_ms(self) -> float | None:
        """The echo travel (ms) last fitted into the reference read (task v11c), SIGNED like
        the lock that fitted it; None until the lock has fitted one (0.0 is the unfitted
        default, not a measurement)."""
        return self._echo_travel * 1000.0 if self._echo_travel else None

    @property
    def delay_samples(self) -> int:
        """The delay the echo path was fitted with (0 = never estimated: alignment unhealthy)."""
        return self.canceller.delay_samples if self.canceller is not None else 0

    @property
    def delay_frac(self) -> float:
        """The fractional reference read offset the lock holds (0.0 = never locked)."""
        return float(self._delay_lock.delay_frac) if (
            self._delay_lock is not None and self._delay_lock.delay_frac is not None) else 0.0

    @property
    def delay_confident(self) -> bool:
        """True only while the exact lock has proven itself (never on the fallback estimate)."""
        return bool(self._delay_lock is not None and self._delay_lock.delay_confident)

    @property
    def delay_degraded(self) -> bool:
        """True while the reference is driven by the estimate because the lock is unproven."""
        return bool(self._delay_lock is not None and self._delay_lock.degraded)

    def stop(self) -> None:
        # Issue #183: the echo-seed write runs off the capture thread on voxa-echo-seed; wait for
        # it here so the profile is on disk before the session (and the hearing-profile save) ends.
        worker, self._echo_seed_worker = self._echo_seed_worker, None
        if worker is not None:
            worker.join()
        self._save_hearing_profile()
        # Issue #158: halt the watcher's thread but REMEMBER the app wanted it - a restart via
        # start() re-arms it, so a transient bus error does not end device epochs for good.
        self._halt_device_watch()
        gst = _ensure_gstreamer() if (self.pipeline is not None or self._ref_pipeline is not None) else None
        pipeline, self.pipeline = self.pipeline, None
        ref_pipeline, self._ref_pipeline = self._ref_pipeline, None
        if pipeline is not None:
            if gst is not None:
                pipeline.set_state(gst.State.NULL)
            # The GStreamer DSP route owned the echo path while that pipeline lived.
            release_aec_owner(self)
        # Issue #157 (vrel4b): the session's canceller owned the echo path while the session
        # ran; a stopped session leaves the path free, or the next claim - and every test after
        # it - fails on a claim nobody gave up. start() re-claims it for the new session.
        release_aec_owner(self.canceller)
        if ref_pipeline is not None and gst is not None:
            ref_pipeline.set_state(gst.State.NULL)
        self._ref_level = 0.0

    def _save_hearing_profile(self) -> None:
        """Save the filter the running canceller learned, under this speaker/microphone pair.

        Only a filter that actually did work is worth remembering: it must have adapted on real
        reference material and removed at least 3 dB of the computer's own sound. The hearing
        profile IS Voxa's own NLMS filter, so only an EchoCanceller's export may be saved as one
        (issue #164): an AEC3 stage exports other state and a DTLN stage exports none, and saving
        either under this name would leave a profile no EchoCanceller can load back.
        """
        canceller = self.canceller
        if canceller is None or not self.hearing_sink or not self.hearing_microphone:
            return
        if not isinstance(canceller, EchoCanceller):
            return
        if not self.hearing_profile_applied and canceller._blocks_adapted <= 0:
            return
        if canceller.converged_db < 3.0:
            return
        try:
            anccal.save_live_state(canceller.export_state(), canceller._delay, self.hearing_sink,
                                   self.hearing_microphone, self.hearing_level)
        except (OSError, ValueError, TypeError):
            log.info("could not save the hearing profile for %s/%s", self.hearing_sink,
                     self.hearing_microphone)
            return
        log.info("saved the hearing profile for %s/%s (%.1f dB of the computer's own sound removed)",
                 self.hearing_sink, self.hearing_microphone, canceller.converged_db)

    def apply_hearing_profile(self, sink: str | None, source: str | None,
                              level: float | None = None) -> bool:
        """Start the canceller from the hearing profile saved for this speaker/microphone pair.

        Returns True when the saved filter was loaded, False when echo cancellation is off, when no
        profile exists for the pair, when the running canceller is not an EchoCanceller (the saved
        filter is Voxa's own NLMS one: it only ever starts an EchoCanceller and never replaces a
        selected AEC3 or DTLN stage), or when the saved one belongs to another speaker, a very
        different volume, or is not an NLMS filter at all (then Voxa adapts from scratch and sets
        :attr:`hearing_profile_stale`).
        Either way the pair is remembered, so what the running canceller learns can be saved back
        by :meth:`stop`.
        """
        if not sink or not source:
            return False
        self.hearing_sink, self.hearing_microphone = sink, source
        if level is not None:
            self.hearing_level = max(self.hearing_level, float(level))
        if self.canceller is None:
            return False
        profile = anccal.load_profile(sink, source)
        if profile is None:
            return False
        if not isinstance(self.canceller, EchoCanceller):
            # Issue #164: the hearing profile is Voxa's own NLMS filter. It only ever starts an
            # EchoCanceller - a selected AEC3 or DTLN stage keeps its place, never clobbered.
            log.info("hearing profile for %s/%s kept for the NLMS stage; %s is running",
                     sink, source, type(self.canceller).__name__)
            return False
        canceller = EchoCanceller(delay=int(profile.get("delay", 0) or 0))
        state = profile.get("state")
        if isinstance(state, dict):
            backend = state.get("backend")
            if backend in (None, "nlms") and "taps" in state and "weights" in state:
                canceller.load_state(state)
            else:
                # Issue #164: a profile saved by the old bug carries another canceller's export
                # (AEC3 has no readable filter). Degrade to adapting from scratch, never raise.
                log.warning("saved hearing profile for %s/%s is not an NLMS filter "
                            "(backend=%r); adapting from scratch", sink, source, backend)
        if canceller.weights is None or not anccal.profile_is_current(profile, sink, source, level):
            self.hearing_profile_stale = True
            log.info("saved profile is for a different speaker or volume; adapting from scratch")
            return False
        self.canceller = canceller
        self.hearing_profile_applied = True
        log.info("starting from the hearing profile saved for %s/%s", sink, source)
        return True

    def set_echo_mode(self, mode: str | bool = "voxa", reference_source: str | None = None) -> None:
        """Switch echo cancellation mode ("voxa", "aec3", "webrtc" or "off"), applying immediately if capture is running.

        A boolean is accepted for the old call style: ``True`` maps to "voxa", ``False`` to "off".
        "aec3" is WebRTC AEC3 in this process (roadmap task 2); without the binding it falls back to
        Voxa's own NLMS canceller and says so, exactly as "webrtc" falls back to "off".
        """
        if isinstance(mode, bool):
            mode = "voxa" if mode else "off"
        if mode == "dtln" and not dtln_available()[0]:
            # Hearing 2 h04: the neural stage is the default, but a machine without onnxruntime or
            # the shipped weights falls back to Voxa's own canceller and says so exactly once.
            log.info("DTLN echo stage unavailable (%s): using Voxa's own canceller", dtln_available()[1])
            mode = "voxa"
        if mode == "aec3" and not aec3_available():
            log.info("AEC3 echo cancellation unavailable (pywebrtc-audio not installed): "
                     "using Voxa's own canceller")
            mode = "voxa"
        if mode == "webrtc" and not webrtc_available():
            log.info("webrtc echo cancellation unavailable: running with echo off")
            mode = "off"
        self._echo_mode = mode  # an epoch (task 10) recreates THIS mode's canceller
        if mode == "webrtc":
            self.pulse_source = None
            self.reference_source = reference_source
            release_aec_owner(self.canceller)
            self.canceller = None
            self._canceller_enabled = False
            self._canceller_logged = False
            self._canceller_failures = 0
            self._delay_done = True
            self._delay_mic = []
            self._delay_ref = []
            self._delay_lock = None  # a mode change is an explicit epoch
            self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
            self._residual_mask = None  # no canceller output to put a stage on
            self._reset_joint_frames()
            self._ref_ring = None
            self._ref_anchor = None
            if self._ref_pipeline is not None:
                gst = _ensure_gstreamer()
                self._ref_pipeline.set_state(gst.State.NULL)
                self._ref_pipeline = None
            if self.is_active and self._start_args is not None:
                device_id, on_audio, on_level, on_error = self._start_args
                self.stop()
                self.start(device_id, on_audio, on_level, on_error)
            return
        if mode not in ("voxa", "aec3", "dtln"):
            self.pulse_source = None
            self.reference_source = None
            # Issue #157 (vrel4b): "off" replaces the canceller too - the one being dropped
            # gives its claim up, like every other replaced owner does.
            release_aec_owner(self.canceller)
            self.canceller = None
            self._canceller_enabled = False
            self._delay_done = True
            self._delay_mic = []
            self._delay_ref = []
            self._delay_lock = None  # a mode change is an explicit epoch
            self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
            self._residual_mask = None  # no canceller output to put a stage on
            self._reset_joint_frames()
            self._ref_ring = None
            self._ref_anchor = None
            if self._ref_pipeline is not None:
                gst = _ensure_gstreamer()
                self._ref_pipeline.set_state(gst.State.NULL)
                self._ref_pipeline = None
            return
        self.pulse_source = None
        self.reference_source = reference_source
        wanted = Aec3Canceller if mode == "aec3" else (
            DtlnCanceller if mode == "dtln" else EchoCanceller)
        if not isinstance(self.canceller, wanted):
            # Exactly one canceller owns the echo path: give the old one up before the new one claims it.
            release_aec_owner(self.canceller)
            if mode == "aec3":
                # Task 10: a Bluetooth link buffers hundreds of ms on top of the room, and the
                # output is already known here - seed the estimator instead of starting blind.
                self.canceller = wanted(stream_delay_ms=int(self.tuning.aec3_seed_ms))
            else:
                self.canceller = wanted()
            self.apply_hearing_profile(self.reference_source, self.hearing_microphone)
        # f171 (roadmap task 4 on the exact-delay output): the residual stage rides on THIS
        # canceller's output - it is a spectral gain, not a second AEC owner. A mode change is
        # an explicit epoch, so the stage starts fresh with it: no delay handed yet, and the
        # mask estimates its own lag until the exact lock proves one and hands it over.
        self._residual_mask = (LockedResidualMask(rate=REFERENCE_RATE)
                               if mode == "voxa" else None)
        self._canceller_enabled = True
        self._canceller_logged = False
        self._canceller_failures = 0
        self.apply_clock_drift()
        if not self.is_active:
            self._delay_done = False
            self._delay_mic = []
            self._delay_ref = []
            self._delay_lock = None  # a mode change is an explicit epoch
            self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
            self._reset_joint_frames()
            self._ref_ring = None
            return
        if self._ref_ring is None:
            self._ref_ring = ReferenceRing(REFERENCE_SECONDS * REFERENCE_RATE)
        if self._ref_pipeline is None and reference_source:
            gst = _ensure_gstreamer()
            self._start_reference(gst)
        self._delay_done = False
        self._delay_mic = []
        self._delay_ref = []
        self._delay_lock = None  # a fresh capture or mode change is an explicit epoch
        self._echo_seed = None  # task v11d: the seed belongs to THIS path; a new chirp brings a new one
