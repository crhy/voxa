"""vfix7: the rc7 live-run misses of 2026-12-12 (50% and 70% volume).

Two code fixes are covered here:
- routing: the mic heard "up, read my notes" and "uh, read my notes" (70% run, 12:48:27);
  neither routed, so the planner was asked and failed on take_note (voxa/agent/intents.py).
- playback: the "open YouTube" case (12:41:59) left a video autoplaying and every later case
  was held as an unqualified echo at playback; VoxaTest now stops the audio after EVERY case
  (voxatest/runner.py, voxatest/__main__.py).

The live audio itself is not reproduced here: the task's gate runs offline, and the MPRIS bus
and the sound server are replaced by fakes with the shapes of the real rc7 session.
"""

import types

from voxa.agent import intents
from voxa.agent.calc import answer
from voxatest import runner as runner_module
from voxatest.cases import TestCase
from voxatest.config import HarnessSettings
from voxatest.runner import (
    STOP_SETTLE_SECONDS,
    browser_streams_playing,
    parse_playback_streams,
    run_case,
    stop_playback_after_case,
)


class FakeGradingClient:
    def generate_stream(self, model, prompt, cancel_event, on_chunk, num_predict):
        return "{}"

    def list_models(self):
        return ["test"]


class FakeSpeech:
    def speak(self, text, rate, voice, *, on_started, on_done, on_error):
        on_done()

    def stop(self):
        return None


class FakeCapture:
    def start(self, device_id, on_audio, on_level, on_error):
        return None

    def stop(self):
        return None


class FakeWhisper:
    def transcribe(self, pcm, language):
        return ""


FakeGio = types.SimpleNamespace(DBusCallFlags=types.SimpleNamespace(NONE=0))
FakeGlib = types.SimpleNamespace(
    VariantType=lambda spec: spec,
    Variant=lambda spec, value=None: (spec, value),
)


class FakeVariant:
    def __init__(self, value):
        self.value = value

    def unpack(self):
        return self.value


class FakeReply:
    def __init__(self, value):
        self.value = value

    def unpack(self):
        return self.value


class FakeBus:
    """A session bus with the players of the rc7 live run: a Brave that is playing and
    other players that are paused. Same call_sync shape as Gio's; replies unpack to the
    tuple contents of the real GVariant reply."""

    def __init__(self, statuses):
        self.statuses = dict(statuses)
        self.stopped = []

    def call_sync(self, dest, _path, _interface, method, _params, _return_type,
                  _flags, _timeout, _cancellable):
        if method == "ListNames":
            return FakeReply((list(self.statuses),))
        if method == "Get":
            return FakeReply((FakeVariant(self.statuses[dest]),))
        if method == "Stop":
            self.stopped.append(dest)
            self.statuses[dest] = "stopped"
            return FakeReply((None,))
        raise AssertionError(f"unexpected DBus call: {method}")


def quiet_pactl(_command, **_kwargs):
    return types.SimpleNamespace(returncode=0, stdout="")


def listing_pactl(listing):
    def run(_command, **_kwargs):
        return types.SimpleNamespace(returncode=0, stdout=listing)

    return run


# ``pactl list sink-inputs`` on the rc7 session: a Brave video playing, a suspended Brave
# stream, a corked Firefox stream and a VLC stream. Only the first has audio flowing.
PLAYBACK_LISTING = """\
Sink Input #3213
\tDriver: protocol-native.c
\tOwner Module: 13
\tSink: 1
\tClient: 39
\tState: RUNNING
\tCorked: no
\tMuted: no
\tProperties:
\t\tapplication.name = "Brave Browser"
\t\tmedia.role = "Video"
\t\tmedia.name = "Audio Stream"
\t\tapplication.process.binary = "brave"
Sink Input #3220
\tSink: 1
\tClient: 44
\tState: SUSPENDED
\tCorked: no
\tProperties:
\t\tapplication.name = "Brave Browser"
\t\tapplication.process.binary = "brave"
Sink Input #3230
\tSink: 1
\tClient: 51
\tState: RUNNING
\tCorked: yes
\tProperties:
\t\tapplication.name = "Firefox"
\t\tapplication.process.binary = "firefox"
Sink Input #3240
\tSink: 1
\tClient: 60
\tState: RUNNING
\tCorked: no
\tProperties:
\t\tapplication.name = "VLC media player"
\t\tapplication.process.binary = "vlc"
"""


# ---------------------------------------------------------------- routing (voxa/agent/intents.py)


def test_route_reads_notes_behind_a_filler_word():
    # rc7 70% run: the mic heard "up, read my notes" (12:48:27) and "uh, read my notes";
    # neither routed, so the planner was asked and failed on take_note.
    assert intents.route("up, read my notes") == intents.ToolCall("read_notes", {})
    assert intents.route("uh, read my notes") == intents.ToolCall("read_notes", {})
    assert intents.route("Up, read my notes") == intents.ToolCall("read_notes", {})


def test_filler_retry_never_changes_a_command_that_already_routed():
    # The retry runs only when the whole text matched nothing, and only once.
    assert intents.route("scroll up") == intents.ToolCall("scroll", {"direction": "up", "amount": "page"})
    assert intents.route("volume up") == intents.ToolCall("system_volume", {"action": "louder"})
    assert intents.route("open youtube") == intents.ToolCall("open_site", {"name": "youtube"})
    assert intents.route("up") is None
    assert intents.route("uh") is None


def test_rc7_item_two_heard_texts_route_to_their_tools():
    # The words reached her at both volumes; live they never ran because the open_site case
    # left YouTube playing (item 4) and the mic clipped (16 dB over the room). Offline, the
    # heard texts themselves route - these pin that path.
    assert intents.route("Search for images of the northern lights") == intents.ToolCall(
        "image_search", {"query": "the northern lights"})
    assert intents.route("Show me pictures of golden retrievers") == intents.ToolCall(
        "image_search", {"query": "golden retrievers"})
    assert intents.route("Hey, can you give me walking directions to the park") == intents.ToolCall(
        "directions", {"destination": "the park", "mode": "walking"})
    assert intents.route("Get walking directions to the park") == intents.ToolCall(
        "directions", {"destination": "the park", "mode": "walking"})
    assert intents.route("Can you show me the way to the park") == intents.ToolCall(
        "directions", {"destination": "park"})
    assert intents.route("Route to Denver") == intents.ToolCall(
        "directions", {"destination": "Denver"})


def test_junk_prefix_routes_help_and_calculate_too():
    # 50% run: help-01 heard "up, what can you do" and everyday-question-divide heard
    # "up, what is 20 divided by 4"; both fell to the planner instead of their tool.
    assert intents.route("up, what can you do") == intents.ToolCall("voxa_help", {})
    call = intents.route("up, what is 20 divided by 4")
    assert call is not None and call.tool == "calculate"
    assert "5" in answer(call.args["expression"])


# ------------------------------------------------- playback stop (voxatest/runner.py)


def test_parse_playback_streams_reads_state_and_corked():
    rows = parse_playback_streams(PLAYBACK_LISTING)
    assert [row["index"] for row in rows] == [3213, 3220, 3230, 3240]
    assert rows[0]["application_name"] == "Brave Browser"
    assert rows[0]["binary"] == "brave"
    assert rows[0]["state"] == "RUNNING"
    assert rows[0]["corked"] == "no"
    assert parse_playback_streams("") == []


def test_only_running_uncorked_browser_streams_count_as_playing():
    playing = browser_streams_playing(listing_pactl(PLAYBACK_LISTING))
    assert [row["index"] for row in playing] == [3213]


def test_stop_playback_after_case_stops_the_playing_player():
    bus = FakeBus({
        "org.mpris.MediaPlayer2.brave.instance2": "playing",
        "org.mpris.MediaPlayer2.vlc": "paused",
    })
    lines = []
    slept = []

    stopped = stop_playback_after_case(
        "web-01", lines.append, bus=bus, gio=FakeGio, glib=FakeGlib,
        runner=quiet_pactl, sleep=slept.append,
    )

    assert stopped == 1
    assert bus.stopped == ["org.mpris.MediaPlayer2.brave.instance2"]
    assert bus.statuses["org.mpris.MediaPlayer2.brave.instance2"] == "stopped"
    assert slept == [STOP_SETTLE_SECONDS]
    assert any(line.startswith("Stopped playback after web-01") for line in lines)


def test_paused_players_are_left_alone():
    bus = FakeBus({"org.mpris.MediaPlayer2.vlc": "paused"})
    lines = []

    stopped = stop_playback_after_case(
        "web-02", lines.append, bus=bus, gio=FakeGio, glib=FakeGlib,
        runner=quiet_pactl, sleep=lambda _seconds: None,
    )

    assert stopped == 0
    assert bus.stopped == []
    assert lines == []


def test_browser_stream_still_playing_is_reported():
    bus = FakeBus({})
    lines = []

    stopped = stop_playback_after_case(
        "web-03", lines.append, bus=bus, gio=FakeGio, glib=FakeGlib,
        runner=listing_pactl(PLAYBACK_LISTING), sleep=lambda _seconds: None,
    )

    assert stopped == 0
    assert any("browser stream(s) still playing" in line for line in lines)


def test_run_case_stops_playback_after_every_case(monkeypatch, tmp_path):
    # rc7: the open_site case left the browser autoplaying; every case must end with the
    # playback check, not only media cases, so the next case starts in silence.
    calls = []
    monkeypatch.setattr(
        runner_module, "stop_playback_after_case",
        lambda case_id, _log: calls.append(case_id) or 0,
    )
    monkeypatch.setattr(runner_module, "segment_stream", lambda *_args, **_kwargs: iter([]))

    settings = HarnessSettings(
        wake_word="", settle_seconds=0.0, speak_timeout_seconds=1.0, reply_wait_seconds=1.0,
        max_reply_seconds=2.0, action_log_path=tmp_path / "actions.jsonl",
    )
    for case_id in ("open-youtube", "web-01"):
        case = TestCase(id=case_id, category="web", prompt="open YouTube")
        result = run_case(
            case, settings, FakeGradingClient(), FakeWhisper(), FakeCapture(), FakeSpeech(),
            log=lambda _message: None,
        )
        assert result.case_id == case_id

    assert calls == ["open-youtube", "web-01"]