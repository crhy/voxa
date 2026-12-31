"""The mic_level tool (crhy/voxa#192): calibrate the selected microphone by voice.

The window special-cases this tool to run the full Preferences flow - device name,
mute state and gain shown first, a five-second countdown with live peak and Stop,
command recognition suspended while sampling. The registry handler is the headless
path: it measures five seconds of speech on the SELECTED source itself (never the
default input), writes the level on the ONE calibrator, and undoes it on request.
The settings store and the measurement factory are injectable for tests, exactly
like the reminders tool's store.
"""

from __future__ import annotations

import logging
import subprocess

from voxa import miclevel
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

log = logging.getLogger("voxa.agent.tools.miclevel")

# Injectables for tests: the pactl runner and the settings stand-in.
_runner = subprocess.run
_settings: object | None = None


def _load_settings():
    if _settings is not None:
        return _settings
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _save_settings(settings) -> None:
    if _settings is not None:
        return  # a test's stand-in store holds its own state; nothing to persist
    from voxa.config import ConfigStore

    ConfigStore().save(settings)


def _wait_sample_window(measurement) -> None:
    """Let the source deliver for the whole window: a main loop in THIS thread, so
    the appsink's samples actually arrive (a worker thread has no loop of its own)."""
    from gi.repository import GLib

    loop = GLib.MainLoop()
    GLib.timeout_add(int(measurement.seconds * 1000), loop.quit)
    loop.run()
    if measurement.timed_out():
        log.info("mic level: the capture delivered nothing for %s s", measurement.source)


def mic_level(args: dict[str, str]) -> ToolResult:
    action = (args.get("action") or "calibrate").casefold()
    settings = _load_settings()
    mic_id = settings.microphone_id or ""
    if not mic_id:
        return ToolResult.failure("No microphone is selected.")
    source = miclevel.source_for(mic_id, runner=_runner)
    if not source:
        return ToolResult.failure("I could not find that microphone.")
    if action == "undo":
        entry = miclevel.stored_level(mic_id, settings.mic_levels)
        # The level the calibration came from (#192), persisted with the setting.
        percent = entry.get("undo_percent") or entry.get("volume_percent")
        if not percent:
            return ToolResult.failure("There is no saved microphone level to undo.")
        result = miclevel.undo_level(mic_id, settings.mic_levels, percent,
                                     source=source, runner=_runner)
        if result.get("changed"):
            _save_settings(settings)
            return ToolResult.success(f"Microphone volume back to {percent} percent.")
        return ToolResult.failure(f"I could not undo: {result.get('reason', 'unknown reason')}.")
    muted = miclevel.read_source_mute(source, runner=_runner)
    if muted:
        return ToolResult.failure("This microphone is muted - unmute it first.")
    measurement = miclevel.SpeechMeasurement(source)
    measurement.start()
    if measurement.error:
        return ToolResult.failure(f"I could not measure: {measurement.error}.")
    _wait_sample_window(measurement)
    measured = measurement.finish()
    if measured is None:
        return ToolResult.failure("I did not hear you - talk normally for 5 seconds.")
    peak_db, rms_db = measured
    result = miclevel.set_level_for_me(mic_id, settings.mic_levels, peak_db, source=source,
                                       runner=_runner)
    if result.get("changed"):
        _save_settings(settings)
        return ToolResult.success(
            f"Microphone set to {result['target']} percent - "
            f"peak {peak_db:.1f} dBFS, RMS {rms_db:.1f} dBFS.")
    return ToolResult.failure(f"Level not changed: {result.get('reason', 'unknown reason')}.")


def miclevel_tools() -> list[Tool]:
    return [
        Tool(
            name="mic_level",
            description=(
                "Calibrate the selected microphone's input level: measure five seconds "
                "of speech and set the gain so the voice peaks near -7 dBFS, or undo "
                "that change."
            ),
            parameters={"action": "calibrate or undo"},
            risk=RiskLevel.REVERSIBLE,
            handler=mic_level,
            required=("action",),
        ),
    ]