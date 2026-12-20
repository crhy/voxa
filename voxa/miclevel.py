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
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable

from .echo import _pactl, source_for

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
                   target: float = TARGET_PEAK_DBFS) -> int:
    """The source volume that would move a measured ``peak_dbfs`` to ``target``.

    PulseAudio software amplitude is the cube of the displayed volume
    fraction, so a 20 dB amplitude change takes a 10**(20/60) volume ratio.
    """
    current = max(current, MIN_SOURCE_PERCENT)
    delta = target - peak_dbfs
    if peak_dbfs >= CLIP_DBFS:
        delta = min(0.0, delta)
    scale = 10.0 ** (delta / 60.0)
    scaled = current * scale
    return int(max(MIN_SOURCE_PERCENT, min(MAX_SOURCE_PERCENT, round(scaled))))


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
                *, user_picked: bool = False) -> dict:
    mic_levels[microphone_id] = {
        "volume_percent": int(percent),
        "user_picked": bool(user_picked),
    }
    return mic_levels[microphone_id]


def calibrate(microphone_id: str, mic_levels: dict, peak_dbfs: float,
              *, speaking: bool = False,
              source: str | None = None,
              runner: Callable = subprocess.run) -> dict:
    """One calibration step for the microphone Voxa records.

    ``peak_dbfs`` is the peak of a short, real speech sample measured at this source at
    its CURRENT gain. Returns a dict with ``changed`` and a ``reason``. Refuses while she
    is speaking, when the user has taken over the level, or when the source cannot be
    found; and it only ever writes that one source's volume.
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
    current = read_source_volume(source, runner=runner)
    if current is None:
        result["reason"] = "source volume unreadable"
        return result
    want = target_percent(current, peak_dbfs)
    result["current"] = current
    result["target"] = want
    if want == current or (peak_dbfs < RED_ZONE_DBFS and abs(want - current) < STEP_TOLERANCE_PERCENT):
        result["reason"] = "already at target"
        apply_level(microphone_id, mic_levels, current)
        return result
    code, _ = _pactl("set-source-volume", source, f"{want}%", runner=runner)
    if code != 0:
        result["reason"] = "sound server refused the change"
        return result
    apply_level(microphone_id, mic_levels, want)
    result["changed"] = True
    result["reason"] = "set to reach the target"
    return result


def set_level_for_me(microphone_id: str, mic_levels: dict, peak_dbfs: float,
                     *, speaking: bool = False,
                     source: str | None = None,
                     runner: Callable = subprocess.run) -> dict:
    """The "Set level for me" step of crhy/spaced#498, on the ONE calibrator.

    ``peak_dbfs`` is the loudest moment of five seconds of normal speech, measured
    at the source's CURRENT gain. The source volume is set so the measured peak
    lands in the top of yellow (:data:`SET_LEVEL_TARGET_MIN_DBFS` to
    :data:`SET_LEVEL_TARGET_MAX_DBFS`, via :data:`TARGET_PEAK_DBFS`) - the same
    target the Spaced Sound Manager uses, so the two never fight. Every refusal
    of :func:`calibrate` (she is speaking, the user set the level by hand, no
    source) applies here too, and only the selected source is ever written. When
    the level changes, the result carries ``undo_percent``: the volume to hand
    back to :func:`undo_level`.
    """
    result = calibrate(microphone_id, mic_levels, peak_dbfs,
                       speaking=speaking, source=source, runner=runner)
    if result.get("changed"):
        result["undo_percent"] = result.get("current")
    return result


def undo_level(microphone_id: str, mic_levels: dict, percent: int,
               *, speaking: bool = False,
               source: str | None = None,
               runner: Callable = subprocess.run) -> dict:
    """Undo a "Set level for me": write ``percent`` back to that ONE source.

    The same guards as the calibration apply - never while she is speaking, never
    over a level the user has since set by hand - and only the selected source's
    volume is touched.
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
    code, _ = _pactl("set-source-volume", source, f"{percent}%", runner=runner)
    if code != 0:
        result["reason"] = "sound server refused the change"
        return result
    apply_level(microphone_id, mic_levels, percent)
    result["changed"] = True
    result["source"] = source
    result["reason"] = "restored the previous volume"
    return result
