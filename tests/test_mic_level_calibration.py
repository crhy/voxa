"""Issue #192: "Set level for me" on the SELECTED microphone, from Audio settings and by voice.

A stand-in sound server and recorded levels only - never rhY's real microphone or volume.
The acceptance tests of the issue, the sentences people really say, and the Preferences
flow under xvfb: device name, mute state and gain shown first, countdown with live peak,
clipping light and Stop; command recognition suspended for the sample and the previous
listening state restored on every exit; nothing written on silence, mute, a device switch,
a manual gain change, Voxa speaking, a capture timeout or cancellation.
"""

from __future__ import annotations

import types

import pytest
from conftest import make_test_application

from voxa import miclevel as miclevel_mod
from voxa.agent.intents import route, route_spoken
from voxa.config import Settings
from voxa.onset import level_dbfs

MIC_ID = "device.serial:Image+_Galyimage_Live_camera_HU12345679876543"
OTHER_MIC_ID = "device.serial:OtherUSBHeadset_987654321"
SOURCE = "alsa_input.usb-Image__Galyimage_Live_camera_HU12345679876543-02.analog-stereo"
OTHER_SOURCE = "alsa_input.usb-OtherUSBHeadset_987654321-02.analog-stereo"


class FakePactl:
    """A stand-in for the sound server: per-channel volumes, a mute flag, and every call."""

    def __init__(self, channels=(("front-left", 50),), muted=False, refuse=False) -> None:
        self.channels = list(channels)
        self.muted = muted
        self.refuse = refuse
        self.calls: list[tuple] = []

    def pactl(self, *args, runner=None):
        self.calls.append(args)
        verb = " ".join(args[:2]) if args[:2] == ("list", "short") else args[0]
        if verb == "list short":
            out = (f"1\t{SOURCE}\talsa-source\n"
                   f"2\t{OTHER_SOURCE}\talsa-source\n"
                   f"3\talsa_output.pci.monitor\talsa-sink\n")
            return 0, out
        if args[0] == "get-source-volume":
            lines = []
            for index, (name, pct) in enumerate(self.channels):
                prefix = "Source volume: " if index == 0 else " " * 15
                lines.append(f"{prefix}{name}: {int(pct * 655):6d} / {pct}% / 0.00 dB")
            return 0, "\n".join(lines)
        if args[0] == "get-source-mute":
            return 0, f"Source mute: {'yes' if self.muted else 'no'}"
        if args[0] == "set-source-volume":
            if self.refuse:
                return 1, ""
            new = []
            for spec in args[2:]:
                if ":" in spec:
                    name, _, pct = spec.partition(":")
                    new.append((name, int(pct.rstrip("%"))))
                else:
                    pct = int(spec.rstrip("%"))
                    new = [(name, pct) for name, _ in self.channels]
            self.channels = new
            return 0, ""
        if args[0] == "set-source-mute":
            self.muted = args[2] == "1"
            return 0, ""
        return 1, ""

    def set_calls(self) -> list[tuple]:
        return [call for call in self.calls if call[0] == "set-source-volume"]


@pytest.fixture
def server(monkeypatch):
    fake = FakePactl()
    monkeypatch.setattr(miclevel_mod, "_pactl", fake.pactl)
    monkeypatch.setattr(miclevel_mod, "source_for",
                        lambda mic_id, runner=None: SOURCE if mic_id == MIC_ID else
                        (OTHER_SOURCE if mic_id == OTHER_MIC_ID else None))
    return fake


# ---------------------------------------------------------------------------
# The sentences of the issue and the ways people really say it (#192).
# ---------------------------------------------------------------------------

TRIGGERS = [
    "set the microphone level for me",            # the issue's own words
    "calibrate my microphone",
    "set my mic level",
    "adjust my microphone volume",
    "fix the mic gain",
    "set the mic volume for me",
    "calibrate the microphone",
    "auto-set my mic level",
    "measure my mic level",
    "set my microphone's level",
    "set the input level for me",
    "calibrate my mic for me",
    "raise my mic level",
    "change my mic gain",
    "tune my mic volume",
]


@pytest.mark.parametrize("said", TRIGGERS)
def test_these_sentences_set_the_microphone_level(said) -> None:
    call = route(said)
    assert call is not None and call.tool == "mic_level" and call.args == {"action": "calibrate"}


NOT_TRIGGERS = [
    "what is my mic level",
    "how loud is my mic",
    "turn up the speakers",
    "set the volume to 50",
    "mute the mic",
    "what microphone am I using",
    "test my microphone",
    "start dictation",
    "set the speaker level",
    "my mic is broken",
    "is my microphone working",
    "record my voice",
    "play music",
    "set the output volume to 80",
    "what is the microphone level",
]


@pytest.mark.parametrize("said", NOT_TRIGGERS)
def test_these_sentences_do_not_set_the_microphone_level(said) -> None:
    call = route(said)
    assert call is None or call.tool != "mic_level"


def test_the_issue_sentence_survives_company() -> None:
    # route_spoken: the request inside a sentence that was not meant for Voxa.
    call, _said = route_spoken("Set the microphone level for me. Thanks.")
    assert call is not None and call.tool == "mic_level"
    call, _said = route_spoken("Hey Voxa, set my mic level.")
    assert call is not None and call.tool == "mic_level"


def test_undo_the_microphone_level() -> None:
    call = route("undo the mic level")
    assert call is not None and call.tool == "mic_level" and call.args == {"action": "undo"}


# ---------------------------------------------------------------------------
# The acceptance tests of the issue, on the stand-in sound server.
# ---------------------------------------------------------------------------

def test_minus20_at_50_requests_about_82(server) -> None:
    levels: dict = {}
    result = miclevel_mod.set_level_for_me(MIC_ID, levels, -20.0, source=SOURCE,
                                           runner=server.pactl)
    assert result["changed"] is True
    assert result["target"] == 82
    assert server.set_calls() == [("set-source-volume", SOURCE, "82%")]


def test_at_minus7_no_gain_write_occurs(server) -> None:
    levels: dict = {}
    result = miclevel_mod.set_level_for_me(MIC_ID, levels, -7.0, source=SOURCE,
                                           runner=server.pactl)
    assert result["changed"] is False
    assert result["reason"] == "already at target"
    assert server.set_calls() == []


def test_no_sink_or_other_microphone_changes(server) -> None:
    levels: dict = {}
    miclevel_mod.set_level_for_me(MIC_ID, levels, -20.0, source=SOURCE, runner=server.pactl)
    assert all(call[1] == SOURCE for call in server.set_calls())
    assert any(call[0] == "set-source-volume" for call in server.calls)
    # The monitor sink and the other microphone are never written.
    assert not any(OTHER_SOURCE in call for call in server.calls)


def test_a_muted_microphone_stays_muted(server) -> None:
    server.muted = True
    levels: dict = {}
    miclevel_mod.set_level_for_me(MIC_ID, levels, -20.0, source=SOURCE, runner=server.pactl)
    assert server.muted is True, "the calibration never unmutes"
    assert not any(call[0] == "set-source-mute" for call in server.calls)


def test_undo_restores_unequal_left_right_levels_exactly(server) -> None:
    server.channels = [("front-left", 60), ("front-right", 80)]
    levels: dict = {}
    result = miclevel_mod.set_level_for_me(MIC_ID, levels, -20.0, source=SOURCE,
                                           runner=server.pactl)
    assert result["changed"] is True
    # The balance is kept: both channels scaled by the same factor.
    assert result["channels"] == [("front-left", 99), ("front-right", 132)]
    assert result["undo_channels"] == [("front-left", 60), ("front-right", 80)]
    undone = miclevel_mod.undo_level(MIC_ID, levels, 60, source=SOURCE,
                                     runner=server.pactl,
                                     channels=result["undo_channels"])
    assert undone["changed"] is True
    assert server.channels == [("front-left", 60), ("front-right", 80)]


# ---------------------------------------------------------------------------
# The headless tool handler: the voice path's own machinery.
# ---------------------------------------------------------------------------

class FakeMeasurement:
    """A stand-in for the raw capture: recorded levels, no GStreamer, no microphone."""

    def __init__(self, source, seconds=5.0, factory=None, peak=4000.0, rms=2000.0) -> None:
        self.source = source
        self.seconds = seconds
        self.samples = [(peak, rms)]
        self.error = None
        self.finished = False

    def start(self) -> None:
        pass

    def timed_out(self) -> bool:
        return False

    def finish(self):
        self.finished = True
        if not self.samples:
            return None
        peak_raw = max(peak for peak, _ in self.samples)
        rms_raw = sum(rms for _, rms in self.samples) / len(self.samples)
        return level_dbfs(peak_raw), level_dbfs(rms_raw)


def test_the_handler_calibrates_the_selected_source(monkeypatch, server) -> None:
    from voxa.agent.tools import miclevel as tool

    settings = Settings()
    settings.microphone_id = MIC_ID
    monkeypatch.setattr(tool, "_runner", server.pactl)
    monkeypatch.setattr(tool, "_settings", settings)
    monkeypatch.setattr(tool, "_wait_sample_window", lambda measurement: None)
    monkeypatch.setattr(miclevel_mod, "SpeechMeasurement", FakeMeasurement)
    result = tool.mic_level({"action": "calibrate"})
    assert result.ok
    # peak -18.3 dBFS at 50 % -> about 77 %, on the selected source only.
    assert "77" in result.speech
    assert server.set_calls() == [("set-source-volume", SOURCE, "77%")]
    assert settings.mic_levels[MIC_ID]["volume_percent"] == 77
    assert settings.mic_levels[MIC_ID]["undo_percent"] == 50


def test_the_handler_undo_restores_the_old_level(monkeypatch, server) -> None:
    from voxa.agent.tools import miclevel as tool

    settings = Settings()
    settings.microphone_id = MIC_ID
    settings.mic_levels[MIC_ID] = {"volume_percent": 77, "user_picked": False,
                                   "undo_percent": 50}
    monkeypatch.setattr(tool, "_runner", server.pactl)
    monkeypatch.setattr(tool, "_settings", settings)
    result = tool.mic_level({"action": "undo"})
    assert result.ok
    assert server.set_calls() == [("set-source-volume", SOURCE, "50%")]
    assert settings.mic_levels[MIC_ID]["volume_percent"] == 50


def test_the_handler_refuses_a_muted_microphone(monkeypatch, server) -> None:
    from voxa.agent.tools import miclevel as tool

    server.muted = True
    settings = Settings()
    settings.microphone_id = MIC_ID
    monkeypatch.setattr(tool, "_runner", server.pactl)
    monkeypatch.setattr(tool, "_settings", settings)
    result = tool.mic_level({"action": "calibrate"})
    assert not result.ok
    assert "muted" in result.speech
    assert server.set_calls() == []


def test_the_handler_never_falls_back_to_another_input(monkeypatch, server) -> None:
    from voxa.agent.tools import miclevel as tool

    settings = Settings()
    settings.microphone_id = "device.serial:gone_zzz"
    monkeypatch.setattr(tool, "_runner", server.pactl)
    monkeypatch.setattr(tool, "_settings", settings)
    result = tool.mic_level({"action": "calibrate"})
    assert not result.ok
    assert server.set_calls() == []


# ---------------------------------------------------------------------------
# The Preferences flow under xvfb: the widgets, the stop rules, the restores.
# ---------------------------------------------------------------------------

class FakeAssistant:
    def __init__(self) -> None:
        self.is_active = True
        self.is_paused = False
        self.pause_calls = 0
        self.resume_calls = 0

    def pause(self) -> bool:
        self.pause_calls += 1
        self.is_paused = True
        return True

    def resume(self) -> bool:
        self.resume_calls += 1
        self.is_paused = False
        return True


class FakeConversation:
    def __init__(self) -> None:
        self.feed_calls = 0

    def feed(self, pcm, level=None) -> None:
        self.feed_calls += 1


_window_count = 0


def _build_window(tmp_path, monkeypatch):
    global _window_count
    _window_count += 1
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")
    import voxa.window as window_module
    from voxa.window import MainWindow

    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    monkeypatch.setattr(window_module, "aec3_available", lambda: False, raising=False)
    monkeypatch.setattr(window_module, "dtln_available", lambda: (False, ""), raising=False)
    monkeypatch.setattr(window_module, "webrtc_available", lambda: False, raising=False)
    for name in (
        "_load_whisper", "_load_wake_whisper", "_detect_hardware_async",
        "_refresh_ollama_models", "_refresh_devices", "_start_ai_server_async",
        "_restart_ai_server_async", "_stop_ai_server_async",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                     ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = make_test_application(f"io.github.crhy.voxa.vc192-{_window_count}")
    win = MainWindow(app)
    win.listening = False
    win.conversation_active = False
    win.present()
    win.show_preferences()
    return win


def _start_measuring(win, peak=4000.0, rms=2000.0):
    ui = win._mic_level_ui
    measurement = FakeMeasurement(SOURCE, peak=peak, rms=rms)
    ui["measurement"] = measurement
    ui["measuring"] = True
    ui["measure_ends"] = 0.0  # the window is up on the next tick
    return measurement


def test_the_flow_shows_name_gain_and_measures(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    assert ui["measuring"] is True
    text = ui["result"].get_text()
    assert "USB Headset Mic" in text and "gain 50%" in text
    assert ui["stop_button"].get_visible() is True
    assert ui["set_button"].get_sensitive() is False
    ui["measure_ends"] = 0.0  # the window is up -> finish on the next tick
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "Set to 77 %" in ui["result"].get_text()
    assert ui["undo_button"].get_visible() is True
    assert win.settings.mic_levels[MIC_ID]["volume_percent"] == 77


def test_stop_changes_nothing_and_restores(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win.assistant = FakeAssistant()
    win.conversation = FakeConversation()
    win.conversation_active = True
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    assert win.assistant.pause_calls == 1, "command recognition is suspended for the sample"
    win._on_stop_mic_level_measure()
    assert ui["measuring"] is False
    assert "Stopped" in ui["result"].get_text()
    assert win.assistant.resume_calls == 1, "the listening state is restored on every exit"
    assert win.assistant.is_paused is False
    assert win._server.set_calls() == []
    assert win.conversation.feed_calls == 0, "the sample never reaches the conversation"


def test_device_switch_mid_countdown_leaves_both_unchanged(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win)
    # The user picks the other headset mid-countdown.
    win.settings.microphone_id = OTHER_MIC_ID
    win.devices = [types.SimpleNamespace(name="Other Headset", identifier=OTHER_MIC_ID)]
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "switched microphone" in ui["result"].get_text()
    assert win._server.set_calls() == []


def test_mute_mid_countdown_stops_without_writing(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win)
    win._server.muted = True
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "muted" in ui["result"].get_text()
    assert win._server.set_calls() == []


def test_manual_gain_change_mid_countdown_stops_without_writing(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win)
    ui["gain_moved"] = True
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "moved the gain" in ui["result"].get_text()
    assert win._server.set_calls() == []


def test_vixa_speaking_mid_countdown_stops_without_writing(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win)
    monkey_speak = win._barge_ctl
    monkey_speak.speaking_now = lambda: True
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "speaking" in ui["result"].get_text()
    assert win._server.set_calls() == []


def test_capture_timeout_stops_without_writing(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    measurement = _start_measuring(win)
    measurement.samples = []
    measurement.timed_out = lambda: True
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "went silent" in ui["result"].get_text()
    assert win._server.set_calls() == []


def test_server_refusion_writes_nothing_and_restores(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._server.refuse = True
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    _start_measuring(win)
    ui = win._mic_level_ui
    win._mic_level_tick()
    assert ui["measuring"] is False
    assert "Level not changed" in ui["result"].get_text()
    assert "refused" in ui["result"].get_text()
    assert win.settings.mic_levels.get(MIC_ID) is None


def test_the_boost_is_asked_for_separately(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    # A very quiet voice at 50 % needs a boost above 100 %.
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win, peak=400.0, rms=150.0)  # about -38 dBFS
    ui["boost_answer"] = True
    win._mic_level_tick()
    assert "Set to 150 %" in ui["result"].get_text()
    assert win._server.channels == [("front-left", 150)]


def test_staying_at_100_caps_the_boost(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win, peak=400.0, rms=150.0)
    ui["boost_answer"] = False
    win._mic_level_tick()
    assert "Set to 100 %" in ui["result"].get_text()
    assert win._server.channels == [("front-left", 100)]


def test_clipping_lowers_the_gain_and_invites_a_second_measurement(win_factory):
    win = win_factory()
    win.settings.microphone_id = MIC_ID
    win.devices = [types.SimpleNamespace(name="USB Headset Mic", identifier=MIC_ID)]
    win._refresh_mic_level_gain()
    win._on_set_level_for_me()
    ui = win._mic_level_ui
    _start_measuring(win, peak=32000.0, rms=20000.0)  # about -0.2 dBFS: clipping
    win._mic_level_tick()
    assert "clipped" in ui["result"].get_text()
    assert "5 more seconds" in ui["result"].get_text()
    assert win.settings.mic_levels[MIC_ID]["volume_percent"] == 39, "the gain came down"
    assert ui["measuring"] is True, "a second measurement is invited"
    assert ui["undo_percent"] == 50


@pytest.fixture
def win_factory(tmp_path, monkeypatch, server):
    """A real window with the stand-in sound server and capture wired into its UI."""

    def build():
        monkeypatch.setattr(miclevel_mod, "SpeechMeasurement", FakeMeasurement)
        win = _build_window(tmp_path, monkeypatch)
        win._server = server
        return win

    yield build