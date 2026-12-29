"""Task vdict5 (crhy/voxa#188): microphone input shaping in Voxa's Preferences.

The same numbers as the Spaced Sound Manager (crhy/spaced#498), kept in one module
(voxa/miclevel.py) so the two apps never disagree: the segmented green/yellow/red
meter, the plain-words verdict, the clipped latch, and "Set level for me" on the ONE
calibrator - never while she is speaking, never over a level the user set by hand,
and only ever on the one selected source.
"""

from __future__ import annotations

import types

import pytest
from conftest import make_test_application

from voxa.audio import AudioCapture
from voxa.miclevel import (
    FULL_SCALE_DBFS,
    GREEN_ZONE_DBFS,
    METER_FLOOR_DBFS,
    RED_ZONE_DBFS,
    SET_LEVEL_SECONDS,
    SET_LEVEL_TARGET_MAX_DBFS,
    SET_LEVEL_TARGET_MIN_DBFS,
    ClipLatch,
    level_warnings,
    note_user_change,
    set_level_for_me,
    undo_level,
    verdict_for_dbfs,
    zone_for_dbfs,
)

MIC_ID = "device.serial:Image+_Galyimage_Live_camera_HU12345679876543"
SOURCE = "alsa_input.usb-Image__Galyimage_Live_camera_HU12345679876543-02.analog-stereo"


class FakePactl:
    """A tiny stand-in for pactl: a fixed source volume it remembers, plus the set calls."""

    def __init__(self, volume: int = 66) -> None:
        self.volume = volume
        self.set_calls: list[tuple[str, int]] = []

    def __call__(self, cmd, *_args, **_kwargs):
        # host_command may wrap pactl; find the pactl sub-args.
        if "pactl" not in cmd:
            return types.SimpleNamespace(returncode=1, stdout="")
        args = cmd[cmd.index("pactl") + 1:]
        verb = " ".join(args[:2]) if args[:2] == ["list", "short"] else args[0]
        if verb == "list short":
            out = f"1\t{SOURCE}\talsa-source\n2\talsa_output.pci.monitor\talsa-sink\n"
            return types.SimpleNamespace(returncode=0, stdout=out)
        if args[0] == "get-source-volume":
            return types.SimpleNamespace(returncode=0,
                                          stdout=f"Source volume: front-left: {self.volume * 655 / 100:.0f} / {self.volume}% / 0.72 (mutable)")
        if args[0] == "set-source-volume":
            self.set_calls.append((args[1], int(args[2].rstrip("%"))))
            self.volume = int(args[2].rstrip("%"))
            return types.SimpleNamespace(returncode=0, stdout="")
        return types.SimpleNamespace(returncode=1, stdout="")


# ---------------------------------------------------------------------------
# The shared numbers mirror crhy/spaced#498 exactly.
# ---------------------------------------------------------------------------

def test_the_shaping_numbers_mirror_the_sound_manager() -> None:
    assert GREEN_ZONE_DBFS == -18.0
    assert RED_ZONE_DBFS == -6.0
    assert FULL_SCALE_DBFS == 0.0
    assert METER_FLOOR_DBFS == -60.0
    assert SET_LEVEL_TARGET_MIN_DBFS == -9.0
    assert SET_LEVEL_TARGET_MAX_DBFS == -6.0
    assert SET_LEVEL_SECONDS == 5.0


def test_the_meter_zones() -> None:
    assert zone_for_dbfs(-60.0) == "green"
    assert zone_for_dbfs(-18.1) == "green"
    # The boundaries belong to the warmer zone: -18 is yellow, -6 is red.
    assert zone_for_dbfs(-18.0) == "yellow"
    assert zone_for_dbfs(-12.0) == "yellow"
    assert zone_for_dbfs(-6.0) == "red"
    assert zone_for_dbfs(0.0) == "red"


def test_the_plain_words_verdicts() -> None:
    assert verdict_for_dbfs(-30.0) == "Too quiet"
    # -18 dBFS is already yellow, so the verdict is already "Good".
    assert verdict_for_dbfs(-18.0) == "Good"
    assert verdict_for_dbfs(-10.0) == "Good"
    assert verdict_for_dbfs(-6.0) == "Too loud — it will distort"
    assert verdict_for_dbfs(0.0) == "Too loud — it will distort"


def test_the_gain_warnings() -> None:
    assert level_warnings(80, False) == []
    assert level_warnings(None, None) == []
    warnings = level_warnings(120, True)
    assert len(warnings) == 2
    assert any("above 100 %" in w for w in warnings)
    assert any("muted" in w for w in warnings)


def test_the_clipped_latch_stays_lit_until_reset() -> None:
    latch = ClipLatch()
    assert latch.note(-20.0) is False
    assert latch.note(-3.0) is False
    assert latch.clipped is False
    assert latch.note(0.0) is True  # full scale is clipping
    assert latch.note(-30.0) is True  # stays lit: the clipping already happened
    latch.reset()
    assert latch.clipped is False
    assert latch.note(-30.0) is False


# ---------------------------------------------------------------------------
# "Set level for me" rides the ONE calibrator and lands the peak in yellow.
# ---------------------------------------------------------------------------

def test_set_level_for_me_lands_the_peak_in_the_top_of_yellow() -> None:
    runner = FakePactl(volume=40)
    levels: dict = {}
    result = set_level_for_me(MIC_ID, levels, peak_dbfs=-45.0,
                              source=SOURCE, runner=runner)
    assert result["changed"] is True
    # The single calibration target sits inside the "top of yellow" band of crhy/spaced#498.
    assert SET_LEVEL_TARGET_MIN_DBFS <= -7.0 <= SET_LEVEL_TARGET_MAX_DBFS
    # Whatever the target is, it only ever wrote the one selected source.
    assert runner.set_calls, "must set a volume"
    assert all(name == SOURCE for name, _ in runner.set_calls)
    assert result["undo_percent"] == 40


def test_set_level_for_me_refuses_the_same_ways_as_the_calibrator() -> None:
    runner = FakePactl(volume=40)
    levels: dict = {}
    assert set_level_for_me(MIC_ID, levels, -45.0, speaking=True,
                            source=SOURCE, runner=runner)["reason"] == "she is speaking"
    note_user_change(MIC_ID, levels, 70)
    result = set_level_for_me(MIC_ID, levels, -45.0, source=SOURCE, runner=runner)
    assert result["reason"] == "the user set this microphone's level"
    assert runner.set_calls == []
    result = set_level_for_me("", levels, -45.0, runner=runner)
    assert result["reason"] == "no microphone selected"
    result = set_level_for_me("device.serial:not_there_zzz", {}, -45.0, runner=runner)
    assert result["reason"] == "microphone source not found"
    assert runner.set_calls == []


def test_undo_puts_the_previous_volume_back() -> None:
    runner = FakePactl(volume=40)
    levels: dict = {}
    set_level_for_me(MIC_ID, levels, peak_dbfs=-45.0, source=SOURCE, runner=runner)
    assert runner.volume > 40
    result = undo_level(MIC_ID, levels, 40, source=SOURCE, runner=runner)
    assert result["changed"] is True
    assert runner.volume == 40
    # Same guards as the calibration.
    assert undo_level(MIC_ID, levels, 40, speaking=True,
                      source=SOURCE, runner=runner)["reason"] == "she is speaking"
    note_user_change(MIC_ID, levels, 55)
    assert undo_level(MIC_ID, levels, 40, source=SOURCE,
                      runner=runner)["reason"] == "the user set this microphone's level"
    assert runner.volume == 40


def test_the_tap_carries_the_true_peak_not_only_the_rms() -> None:
    """Field evidence: peak 32768 with RMS ~12k never lit an RMS-only clip latch."""
    capture = AudioCapture()
    # -32768 in little-endian int16: abs() must widen to int32, not overflow back.
    assert capture._peak(b"\x00\x80\x00\x80") == 32768.0
    assert capture._peak(b"\xff\x7f\x00\x00") == 32767.0
    assert capture._peak(b"\x00\x00\x00\x00") == 0.0
    assert capture._peak(b"") == 0.0


# ---------------------------------------------------------------------------
# The Preferences UI: the rows exist and the verdict and latch follow the tap.
# ---------------------------------------------------------------------------

def test_preferences_mic_level_ui_follows_the_level_tap(tmp_path, monkeypatch):
    """GTK test: the meter's verdict, the clipped latch and the buttons behave."""
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk  # noqa: E402

    if not Gtk.init_check():
        pytest.skip("no GTK display available")
    import voxa.window as window_module
    from voxa.window import MainWindow

    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    monkeypatch.setattr(window_module, "aec3_available", lambda: False, raising=False)
    monkeypatch.setattr(window_module, "dtln_available", lambda: (False, ""), raising=False)
    monkeypatch.setattr(window_module, "webrtc_available", lambda: False, raising=False)
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = make_test_application("io.github.crhy.voxa.vdict5")
    win = MainWindow(app)
    win.listening = False
    win.conversation_active = False
    win.present()

    win.show_preferences()
    ui = win._mic_level_ui
    assert ui is not None, "the mic-level rows were not added to the dialog"
    assert isinstance(ui["meter"], Gtk.DrawingArea)
    assert isinstance(ui["gain"], Gtk.Scale)
    assert ui["set_button"].get_label() == "Set level for me"
    assert ui["undo_button"].get_visible() is False
    assert ui["clip_reset"].get_visible() is False

    # Not listening yet: the verdict says so, nothing else moves.
    win._queue_level(0.0, 0.0)
    win._mic_level_tick()
    assert ui["verdict"].get_text() == "Start Dictate or Conversation mode to see your level"

    # The tap feeds the meter: quiet is "Too quiet", speech is "Good", hot is loud.
    win.listening = True
    win._queue_level(1000.0, 1000.0)  # ~ -30 dBFS
    win._mic_level_tick()
    assert ui["verdict"].get_text() == "Too quiet"
    win._queue_level(10000.0, 10000.0)  # ~ -10 dBFS
    win._mic_level_tick()
    assert ui["verdict"].get_text() == "Good"
    win._queue_level(30000.0, 30000.0)  # ~ -1 dBFS
    win._mic_level_tick()
    assert ui["verdict"].get_text() == "Too loud — it will distort"

    # A full-scale peak latches the clipped light; quieter frames do not clear it.
    win._queue_level(1000.0, 32768.0)
    win._mic_level_tick()
    assert ui["clip_reset"].get_visible() is True
    win._queue_level(1000.0, 1000.0)
    win._mic_level_tick()
    assert ui["clip_reset"].get_visible() is True, "the latch must stay until reset"

    # The meter draws its own zones without crashing (theme colours resolve).
    cairo = pytest.importorskip("cairo")
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 26)
    win._draw_mic_meter(ui["meter"], cairo.Context(surface), 200, 26)

    win._on_reset_mic_peak()
    assert ui["clip_reset"].get_visible() is False
    assert ui["peak_dbfs"] <= METER_FLOOR_DBFS

    # "Set level for me" (#192): a raw five-second measurement on the SELECTED
    # source - not the listening tap - on the stand-in sound server.
    import voxa.miclevel as miclevel_module
    from voxa.onset import level_dbfs

    class LevelServer:
        def __init__(self, volume=50):
            self.volume = volume
            self.set_calls = []

        def pactl(self, *args, runner=None):
            if args[0] == "get-source-volume":
                return 0, (f"Source volume: front-left: {self.volume * 655 // 100} / "
                           f"{self.volume}% / 0.00 dB")
            if args[0] == "get-source-mute":
                return 0, "Source mute: no"
            if args[0] == "set-source-volume":
                self.set_calls.append(args)
                self.volume = int(args[2].rstrip("%"))
                return 0, ""
            return 1, ""

    class FakeMeasurement:
        def __init__(self, source, seconds=5.0, factory=None):
            self.source = source
            self.samples = [(4000.0, 2000.0)]  # peak about -18.3 dBFS
            self.error = None

        def start(self):
            pass

        def timed_out(self):
            return False

        def finish(self):
            return level_dbfs(4000.0), level_dbfs(2000.0)

    server = LevelServer()
    monkeypatch.setattr(miclevel_module, "_pactl", server.pactl)
    monkeypatch.setattr(miclevel_module, "source_for",
                        lambda mic_id, runner=None: SOURCE if mic_id == MIC_ID else None)
    monkeypatch.setattr(miclevel_module, "SpeechMeasurement", FakeMeasurement)

    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    assert ui["measuring"] is True
    assert ui["set_button"].get_sensitive() is False
    ui["measure_ends"] = 0.0  # the five seconds are up; finish on the next tick
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert ui["set_button"].get_sensitive() is True
    assert "Set to 77 %" in ui["result"].get_text()
    assert ui["undo_button"].get_visible() is True
    assert server.set_calls == [("set-source-volume", SOURCE, "77%")]

    # A real measurement with no microphone selected says so and writes nothing.
    win.settings.microphone_id = ""
    win.devices = []
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    assert "No microphone is selected" in ui["result"].get_text()
    assert len(server.set_calls) == 1, "nothing was written for the missing microphone"

    # The dialog going away stops the poller and forgets the widgets.
    win._stop_mic_level_ui()
    assert win._mic_level_ui is None
    win._closing = True
    win.assistant.go_offline()
    win.destroy()