"""Voxa's own microphone input level (issue #72, task v11e step 3b).

rhY: "voxa should be able to adjust her own volume(s) so she can definitely hear."
The webcam microphone sits on top of a very large monitor with the speakers behind it,
so a person's voice (and VoxaTest's prompts, from farther away) reaches it too quietly
to keep her name. This calibrates the INPUT gain of the ONE source Voxa records from -
that microphone, never the system output and never another app's stream - so her speech
peaks near :data:`TARGET_PEAK_DBFS` without clipping.

The level is remembered per ``microphone_id`` (``Settings.mic_levels``); a change the
user made by hand wins and stops the automatic tracking for that microphone. It is
never touched while she is speaking. Everything is offline-testable: the pactl
conversation is the injected ``runner``, exactly like :mod:`voxa.echo`.

Task vdict5 (crhy/voxa#188): the input-shaping numbers of the Preferences meter,
the verdict and "Set level for me" MIRROR crhy/spaced#498 (the Spaced Sound
Manager), kept in this one module so the two apps never disagree.

Issue #192: "Set level for me" measures five seconds of speech on the SELECTED
source itself (:class:`SpeechMeasurement`, raw - no canceller, no AGC), keeps the
per-channel balance when the levels differ, and remembers the old per-channel
levels for an exact Undo.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable

import numpy as np

from .echo import _pactl, source_for
from .onset import level_dbfs

# ---------------------------------------------------------------------------
# Input-shaping numbers shared with the Spaced Sound Manager: these MIRROR
# crhy/spaced#498, and the Sound Manager keeps the same figures on its side, so
# the two apps never disagree or fight over the microphone level.
# ---------------------------------------------------------------------------

# The segmented live input meter, in dBFS: green up to GREEN_ZONE_DBFS, yellow
# from there to RED_ZONE_DBFS, red from there to full scale.
GREEN_ZONE_DBFS = -18.0
RED_ZONE_DBFS = -6.0
FULL_SCALE_DBFS = 0.0
# The meter's quiet end: anything at or below this draws at the left edge.
METER_FLOOR_DBFS = -60.0
# "Set level for me" lands the measured speech peak in the top of yellow
# (-9 to -6 dBFS). TARGET_PEAK_DBFS is the ONE calibration target both apps
# use - it sits inside that band, one dB below the red zone - so there is only
# ever a single calibrator (calibrate below), never a second one.
SET_LEVEL_TARGET_MIN_DBFS = -9.0
SET_LEVEL_TARGET_MAX_DBFS = -6.0
# The button measures this long: "Talk normally for 5 seconds" (crhy/spaced#498).
SET_LEVEL_SECONDS = 5.0
# The raw capture may take this long to deliver its first sample before it counts
# as a capture timeout (issue #192): the source is open but silent or broken.
MEASURE_TIMEOUT_GRACE_SECONDS = 2.0
TARGET_PEAK_DBFS = -7.0
# A peak this hot is clipping: the gain must come down even if that is a big step.
CLIP_DBFS = -1.0
# PulseAudio source-volume range Voxa will ever set (percent, over-amplification allowed).
MIN_SOURCE_PERCENT = 1
MAX_SOURCE_PERCENT = 150
# A change this small in percent is not worth writing to the sound server.
STEP_TOLERANCE_PERCENT = 3


def zone_for_dbfs(dbfs: float) -> str:
    """The meter zone a level in dBFS falls in (crhy/spaced#498): green, yellow or red.

    The boundaries belong to the warmer zone: -18 dBFS is already yellow, -6 dBFS
    is already red.
    """
    if dbfs < GREEN_ZONE_DBFS:
        return "green"
    if dbfs < RED_ZONE_DBFS:
        return "yellow"
    return "red"


def verdict_for_dbfs(dbfs: float) -> str:
    """The plain-words verdict under the meter (crhy/spaced#498)."""
    return {
        "green": "Too quiet",
        "yellow": "Good",
        "red": "Too loud — it will distort",
    }[zone_for_dbfs(dbfs)]


def level_warnings(percent: int | None, muted: bool | None) -> list[str]:
    """Plain-words warnings for the gain control (crhy/spaced#498).

    Above 100 % the sound server amplifies in software (which adds noise), and a
    muted source can never be heard no matter how hot the meter runs.
    """
    warnings: list[str] = []
    if percent is not None and percent > 100:
        warnings.append("Gain is above 100 % — the software boost adds noise")
    if muted:
        warnings.append("This microphone is muted")
    return warnings


class ClipLatch:
    """The meter's "clipped" latch (crhy/spaced#498): stays lit until it is reset.

    A peak at or above full scale (0 dBFS) lights it; quieter peaks leave it
    exactly as it is, because the clipping already happened and the user needs
    to see it. Only :meth:`reset` clears it.
    """

    def __init__(self) -> None:
        self.clipped = False

    def note(self, peak_dbfs: float) -> bool:
        """Feed one measured peak; returns whether the latch is lit now."""
        if peak_dbfs >= FULL_SCALE_DBFS:
            self.clipped = True
        return self.clipped

    def reset(self) -> None:
        self.clipped = False


def parse_source_volume(text: str) -> int | None:
    """The highest percent from ``pactl get-source-volume`` output (``… / 85% / …``)."""
    percents = [int(p) for p in re.findall(r"(\d+)%", text)]
    return max(percents) if percents else None


def target_percent(current: int, peak_dbfs: float,
                   target: float = TARGET_PEAK_DBFS,
                   cap: int = MAX_SOURCE_PERCENT) -> int:
    """The source volume that would move a measured ``peak_dbfs`` to ``target``.

    PulseAudio software amplitude is the cube of the displayed volume
    fraction, so a 20 dB amplitude change takes a 10**(20/60) volume ratio.
    ``cap`` limits the result: 100 keeps the change inside the software-boost
    range (issue #192 asks separately before boosting above it).
    """
    current = max(current, MIN_SOURCE_PERCENT)
    delta = target - peak_dbfs
    if peak_dbfs >= CLIP_DBFS:
        delta = min(0.0, delta)
    scale = 10.0 ** (delta / 60.0)
    scaled = current * scale
    return int(max(MIN_SOURCE_PERCENT, min(cap, round(scaled))))


def parse_channel_volumes(text: str) -> list[tuple[str, int]]:
    """``(channel, percent)`` for every channel line of ``pactl get-source-volume``.

    The first line reads ``Source volume: front-left: 43253 / 66% / ...`` and each
    further line names its own channel, so a stereo source with unequal left and
    right levels is readable - the balance "Set level for me" must keep (#192).
    """
    channels: list[tuple[str, int]] = []
    for line in text.splitlines():
        match = re.search(r"([A-Za-z][A-Za-z-]*)\s*:\s*\d+\s*/\s*(\d+)%", line)
        if match:
            channels.append((match.group(1), int(match.group(2))))
    return channels


def read_source_channels(source: str, runner: Callable = subprocess.run) -> list[tuple[str, int]] | None:
    """The source's per-channel volumes, or None when unreadable."""
    code, out = _pactl("get-source-volume", source, runner=runner)
    if code != 0:
        return None
    return parse_channel_volumes(out) or None


def channel_targets(channels: list[tuple[str, int]], peak_dbfs: float,
                    target: float = TARGET_PEAK_DBFS,
                    cap: int = MAX_SOURCE_PERCENT) -> list[tuple[str, int]]:
    """Every channel scaled by the SAME factor: the balance is kept, the peak moves.

    Unequal left and right levels stay unequal - each is multiplied by the same
    volume ratio the single-percent path uses, clamped to the source range.
    """
    delta = target - peak_dbfs
    if peak_dbfs >= CLIP_DBFS:
        delta = min(0.0, delta)
    scale = 10.0 ** (delta / 60.0)
    return [
        (name, int(max(MIN_SOURCE_PERCENT, min(cap, round(percent * scale)))))
        for name, percent in channels
    ]


def write_source_channels(source: str, channels: list[tuple[str, int]],
                          *, runner: Callable = subprocess.run) -> bool:
    """Set each channel's own volume on the ONE source; True when it took."""
    args = [f"{name}:{percent}%" for name, percent in channels]
    code, _ = _pactl("set-source-volume", source, *args, runner=runner)
    return code == 0


def stored_level(microphone_id: str, mic_levels: dict) -> dict:
    entry = mic_levels.get(microphone_id)
    return entry if isinstance(entry, dict) else {}


def user_owns_level(microphone_id: str, mic_levels: dict) -> bool:
    return bool(stored_level(microphone_id, mic_levels).get("user_picked"))


def note_user_change(microphone_id: str, mic_levels: dict, percent: int) -> None:
    """The user set this microphone by hand: remember it and stop auto-adjusting it."""
    mic_levels[microphone_id] = {
        "volume_percent": int(percent),
        "user_picked": True,
    }


def read_source_volume(source: str, runner: Callable = subprocess.run) -> int | None:
    code, out = _pactl("get-source-volume", source, runner=runner)
    return parse_source_volume(out) if code == 0 else None


def read_source_mute(source: str, runner: Callable = subprocess.run) -> bool | None:
    """Whether the one source is muted (``pactl get-source-mute``), or None if unreadable."""
    code, out = _pactl("get-source-mute", source, runner=runner)
    if code != 0:
        return None
    return "mute: yes" in out.casefold()


def write_source_volume(source: str, percent: int, *, runner: Callable = subprocess.run) -> bool:
    """Set the ONE source's volume (the gain slider's write); True when it took."""
    code, _ = _pactl("set-source-volume", source, f"{percent}%", runner=runner)
    return code == 0


def apply_level(microphone_id: str, mic_levels: dict, percent: int,
                *, user_picked: bool = False, undo_percent: int | None = None) -> dict:
    entry: dict = {
        "volume_percent": int(percent),
        "user_picked": bool(user_picked),
    }
    if undo_percent is not None:
        # The level to hand back to undo_level (#192), persisted with the setting.
        entry["undo_percent"] = int(undo_percent)
    mic_levels[microphone_id] = entry
    return mic_levels[microphone_id]


def calibrate(microphone_id: str, mic_levels: dict, peak_dbfs: float,
              *, speaking: bool = False,
              source: str | None = None,
              runner: Callable = subprocess.run,
              cap: int = MAX_SOURCE_PERCENT) -> dict:
    """One calibration step for the microphone Voxa records.

    ``peak_dbfs`` is the peak of a short, real speech sample measured at this source at
    its CURRENT gain. Returns a dict with ``changed`` and a ``reason``. Refuses while she
    is speaking, when the user has taken over the level, or when the source cannot be
    found; and it only ever writes that one source's volume. A source whose channels
    sit at UNEQUAL levels is scaled channel by channel by the same factor, so the
    balance is kept (#192); the result then carries ``undo_channels`` for an exact undo.
    """
    result: dict = {"microphone_id": microphone_id, "changed": False}
    if speaking:
        result["reason"] = "she is speaking"
        return result
    if user_owns_level(microphone_id, mic_levels):
        result["reason"] = "the user set this microphone's level"
        return result
    if not microphone_id:
        result["reason"] = "no microphone selected"
        return result
    source = source or source_for(microphone_id, runner=runner)
    if not source:
        result["reason"] = "microphone source not found"
        return result
    result["source"] = source
    channels = read_source_channels(source, runner=runner)
    current = read_source_volume(source, runner=runner)
    if current is None:
        if channels:
            current = max(percent for _, percent in channels)
        else:
            result["reason"] = "source volume unreadable"
            return result
    want = target_percent(current, peak_dbfs, cap=cap)
    result["current"] = current
    result["target"] = want
    if want == current or (peak_dbfs < RED_ZONE_DBFS and abs(want - current) < STEP_TOLERANCE_PERCENT):
        result["reason"] = "already at target"
        apply_level(microphone_id, mic_levels, current)
        return result
    if channels and len(channels) > 1:
        targets = channel_targets(channels, peak_dbfs, cap=cap)
        result["undo_channels"] = channels
        if not write_source_channels(source, targets, runner=runner):
            result["reason"] = "sound server refused the change"
            return result
        apply_level(microphone_id, mic_levels, max(percent for _, percent in targets),
                    undo_percent=current)
        result["changed"] = True
        result["channels"] = targets
        result["reason"] = "set to reach the target"
        return result
    code, _ = _pactl("set-source-volume", source, f"{want}%", runner=runner)
    if code != 0:
        result["reason"] = "sound server refused the change"
        return result
    apply_level(microphone_id, mic_levels, want, undo_percent=current)
    result["changed"] = True
    result["reason"] = "set to reach the target"
    return result


def set_level_for_me(microphone_id: str, mic_levels: dict, peak_dbfs: float,
                     *, speaking: bool = False,
                     source: str | None = None,
                     runner: Callable = subprocess.run,
                     cap: int = MAX_SOURCE_PERCENT) -> dict:
    """The "Set level for me" step of crhy/spaced#498, on the ONE calibrator.

    ``peak_dbfs`` is the loudest moment of five seconds of normal speech, measured
    at the source's CURRENT gain. The source volume is set so the measured peak
    lands in the top of yellow (:data:`SET_LEVEL_TARGET_MIN_DBFS` to
    :data:`SET_LEVEL_TARGET_MAX_DBFS`, via :data:`TARGET_PEAK_DBFS`) - the same
    target the Spaced Sound Manager uses, so the two never fight. Every refusal
    of :func:`calibrate` (she is speaking, the user set the level by hand, no
    source) applies here too, and only the selected source is ever written. When
    the level changes, the result carries ``undo_percent``: the volume to hand
    back to :func:`undo_level` - and ``undo_channels`` when the source's channels
    sat at unequal levels (#192), which restores them exactly.
    """
    result = calibrate(microphone_id, mic_levels, peak_dbfs,
                       speaking=speaking, source=source, runner=runner, cap=cap)
    if result.get("changed"):
        result["undo_percent"] = result.get("current")
    return result


def undo_level(microphone_id: str, mic_levels: dict, percent: int,
               *, speaking: bool = False,
               source: str | None = None,
               runner: Callable = subprocess.run,
               channels: list[tuple[str, int]] | None = None) -> dict:
    """Undo a "Set level for me": write ``percent`` back to that ONE source.

    ``channels`` - the ``undo_channels`` snapshot of a calibration that kept an
    unequal left/right balance (#192) - is written channel by channel, exactly as
    it was. The same guards as the calibration apply - never while she is speaking,
    never over a level the user has since set by hand - and only the selected
    source's volume is touched.
    """
    result: dict = {"microphone_id": microphone_id, "changed": False}
    if speaking:
        result["reason"] = "she is speaking"
        return result
    if user_owns_level(microphone_id, mic_levels):
        result["reason"] = "the user set this microphone's level"
        return result
    if not microphone_id:
        result["reason"] = "no microphone selected"
        return result
    source = source or source_for(microphone_id, runner=runner)
    if not source:
        result["reason"] = "microphone source not found"
        return result
    if channels:
        if not write_source_channels(source, channels, runner=runner):
            result["reason"] = "sound server refused the change"
            return result
        apply_level(microphone_id, mic_levels, max(p for _, p in channels))
    else:
        code, _ = _pactl("set-source-volume", source, f"{percent}%", runner=runner)
        if code != 0:
            result["reason"] = "sound server refused the change"
            return result
        apply_level(microphone_id, mic_levels, percent)
    result["changed"] = True
    result["source"] = source
    result["reason"] = "restored the previous volume"
    return result


class SpeechMeasurement:
    """The raw five-second sample of "Set level for me" (crhy/voxa#192).

    It opens the SELECTED source itself - never the default input - and measures the
    peak and RMS of the speech BEFORE any noise suppression or automatic gain: no
    echo canceller, no reference stream, no AGC, exactly the signal the sound server
    feeds the source. The samples live in memory only and are gone when the
    measurement ends. ``factory`` builds the pipeline; tests inject a stand-in.
    """

    def __init__(self, source: str, seconds: float = SET_LEVEL_SECONDS,
                 factory: Callable[[str, float], object] | None = None) -> None:
        self.source = source
        self.seconds = seconds
        self.factory = factory
        self.pipeline: object | None = None
        self.samples: list[tuple[float, float]] = []  # (peak, rms) per chunk, int16 scale
        self.started = 0.0
        self.last_arrival: float | None = None
        self.error: str | None = None

    def start(self) -> None:
        """Open the source and begin collecting; ``error`` says why it could not."""
        self.started = time.monotonic()
        try:
            self.pipeline = self._build()
        except Exception as exc:  # noqa: BLE001 - platform boundary (GStreamer)
            self.error = str(exc) or "the microphone could not be opened"

    def _build(self) -> object:
        if self.factory is not None:
            return self.factory(self.source, self.seconds)
        from .audio import _ensure_gstreamer

        gst = _ensure_gstreamer()
        source = gst.ElementFactory.make("pulsesrc")
        if source is None:
            raise RuntimeError("GStreamer pulsesrc is unavailable.")
        source.set_property("device", self.source)
        convert = gst.ElementFactory.make("audioconvert")
        resample = gst.ElementFactory.make("audioresample")
        capsfilter = gst.ElementFactory.make("capsfilter")
        sink = gst.ElementFactory.make("appsink")
        if not all((convert, resample, capsfilter, sink)):
            raise RuntimeError("Required GStreamer audio elements are unavailable.")
        capsfilter.set_property("caps", gst.Caps.from_string(
            "audio/x-raw,format=S16LE,channels=1,rate=16000"))
        sink.set_property("emit-signals", True)
        sink.set_property("sync", False)
        sink.connect("new-sample", self._on_sample)
        pipeline = gst.Pipeline.new("voxa-mic-level")
        for element in (source, convert, resample, capsfilter, sink):
            pipeline.add(element)
        if not source.link(convert) or not convert.link(resample) \
                or not resample.link(capsfilter) or not capsfilter.link(sink):
            pipeline.set_state(gst.State.NULL)
            raise RuntimeError("Could not connect the GStreamer audio pipeline.")
        if pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            pipeline.set_state(gst.State.NULL)
            raise RuntimeError("The selected microphone could not be opened.")
        return pipeline

    def _on_sample(self, sink: object) -> None:
        from .audio import _ensure_gstreamer

        gst = _ensure_gstreamer()
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.OK
        buffer = sample.get_buffer()
        success, mapped = buffer.map(gst.MapFlags.READ)
        if not success:
            return gst.FlowReturn.OK
        try:
            pcm = bytes(mapped.data)
        finally:
            buffer.unmap(mapped)
        samples = np.frombuffer(pcm, dtype="<i2")
        if samples.size:
            wide = samples.astype(np.int32)
            peak = float(np.max(np.abs(wide)))
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            self.samples.append((peak, rms))
        self.last_arrival = time.monotonic()
        return gst.FlowReturn.OK

    def timed_out(self) -> bool:
        """The source is open but has delivered nothing for the whole grace window."""
        if self.samples:
            return time.monotonic() - (self.last_arrival or self.started) > MEASURE_TIMEOUT_GRACE_SECONDS
        return time.monotonic() - self.started > self.seconds + MEASURE_TIMEOUT_GRACE_SECONDS

    def finish(self) -> tuple[float, float] | None:
        """Stop the capture and return ``(peak_dbfs, rms_dbfs)``, or None when silent.

        The peak is the loudest sample of the whole window and the RMS the mean of
        the chunks - the same numbers the Preferences meter reports, from the raw
        input. Samples stay in memory only.
        """
        if self.pipeline is not None:
            try:
                from .audio import _ensure_gstreamer

                self.pipeline.set_state(_ensure_gstreamer().State.NULL)
            except Exception:  # noqa: BLE001 - teardown is best-effort
                pass
            self.pipeline = None
        if not self.samples:
            return None
        peak_raw = max(peak for peak, _ in self.samples)
        rms_raw = sum(rms for _, rms in self.samples) / len(self.samples)
        return level_dbfs(peak_raw), level_dbfs(rms_raw)
