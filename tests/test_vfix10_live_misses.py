"""vfix10: the rc10 live misses (docs/voxatest/live-rc10-20261213/).

Each test names the rc10 failure it reproduces: mishearings that must still route,
the no-action requests whose routing already works (the live miss was capture
timing), the harness grace window and reply-aware settle, and audible grading
judged on playback evidence instead of microphone coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

from voxa.agent import intents, radio
from voxatest import runner
from voxatest.cases import TestCase
from voxatest.grader import grade_logged_reply

# --- item 1a: "please got radio" / "PlayScoT Radio" for "play ska radio" (media-02, rc10) ---


def test_please_got_radio_routes_to_ska():
    call = intents.route("Voxa, please got radio")
    assert call is not None and call.tool == "play_radio" and call.args.get("name") == "ska"


def test_playscot_radio_routes_to_ska():
    call = intents.route("PlayScoT Radio")
    assert call is not None and call.tool == "play_radio" and call.args.get("name") == "ska"


def test_scot_genre_survives_a_bad_transcript():
    station = radio.find("scot", radio.BUILTIN)
    assert station is not None and station.name == "Bob's Ska Radio"


def test_polka_still_matches_no_station():
    # Regression guard: the fuzzy genre stage must not turn "polka" into a station
    # (a missing station asks for the list: tests/test_live_fixes_f2.py).
    assert radio.find("polka", radio.BUILTIN) is None


# --- item 1b: "So, three notes" for "hey, read my notes" (files2-05-p1, rc10) ---


def test_so_three_notes_routes_to_read_notes():
    call = intents.route("Voxa, So, three notes")
    assert call is not None and call.tool == "read_notes"


def test_read_my_notes_still_routes():
    call = intents.route("Voxa, hey, read my notes")
    assert call is not None and call.tool == "read_notes"


def test_take_note_is_not_read_notes():
    call = intents.route("Voxa, take a note to call the vet")
    assert call is not None and call.tool == "take_note"


# --- item 1c: "for you" for "who are you" (who-are-you, rc10) ---


def test_for_you_routes_to_identity():
    call = intents.route("Voxa, for you")
    assert call is not None and call.tool == "identity"


def test_for_you_counts_only_as_the_whole_utterance():
    call = intents.route("Voxa, this is for you")
    assert call is None or call.tool != "identity"


# --- item 2: the four no-action requests already route; the live miss was capture timing ---


def test_cancel_my_timer_routes_to_cancel_reminders():
    call = intents.route("Voxa, cancel my timer")
    assert call is not None and call.tool == "cancel_reminders"


def test_bare_destination_routes_to_directions():
    call = intents.route("Voxa, route to Denver")
    assert call is not None and call.tool == "directions" and call.args.get("destination") == "Denver"


def test_local_weather_routes():
    call = intents.route("Voxa, show the local weather")
    assert call is not None and call.tool == "local_weather"
    call = intents.route("Voxa, what's the weather in Tokyo")
    assert call is not None and call.tool == "local_weather" and call.args.get("place") == "Tokyo"


# --- item 2: the grace window for an action record logged after the capture ends ---


class _LateLog:
    """An action log whose record only appears on a later read (rc10: local weather logged 1.2 s late)."""

    def __init__(self, records: list[dict]):
        self.records = records
        self.reads = 0

    def read(self) -> list[dict]:
        self.reads += 1
        return [] if self.reads < 2 else self.records


def test_wait_for_action_finds_a_late_record():
    late = [{"tool": "local_weather", "heard": "Show the local weather"}]
    slept: list[float] = []
    records = runner._wait_for_action(_LateLog(late), 0, "local_weather", 6.0, slept.append)
    assert records == late
    assert slept == [0.25]


# --- item 2: the reply-aware settle and the render-tap playback evidence ---


def test_wait_for_reply_end_stops_at_the_line(tmp_path):
    barge = tmp_path / "barge.log"
    barge.write_text("01:00:00.000 reply-end calls=1 ticks=2\n")
    assert runner._wait_for_reply_end(barge, 0, 5.0, lambda _s: None) is True
    barge.write_text("01:00:00.000 speak-start text='x'\n")  # no reply-end yet
    assert runner._wait_for_reply_end(barge, 0, 0.25, lambda _s: None) is False


def test_render_tap_evidence_judges_playback():
    audible = "01:11:35.692 render-tap attached=True pieces=2 samples=88704 peak=0.481 silent=False error=''"
    silent = "01:11:35.692 render-tap attached=True pieces=1 samples=4096 peak=0.000 silent=True error=''"
    untapped = "01:11:35.692 render-tap attached=False pieces=0 samples=-1 peak=-1.000 silent=True error='gstreamer'"
    assert runner._render_tap_evidence([audible]) is True
    assert runner._render_tap_evidence([silent]) is False
    assert runner._render_tap_evidence([untapped]) is None
    assert runner._render_tap_evidence([]) is None


# --- item 4: audible judged on playback evidence, not microphone coverage ---


def test_logged_reply_passes_on_playback_with_low_mic_share():
    # rc10: "There are 60 minutes in an hour" was correct but only 21% was heard -> failed.
    spoken = "There are 60 minutes in an hour, according to the sources."
    case = TestCase(id="everyday-question-minutes-hour", category="question",
                    prompt="how many minutes are in an hour", expected_keywords=["60|sixty"])
    grade = grade_logged_reply(case, spoken, "Your notes say.", played=True)
    assert grade.passed


def test_logged_reply_fails_without_playback_evidence():
    # rc10: the reply was correct but nothing proved she spoke (0% heard, no tap evidence).
    spoken = "nice to meet you. I'm Voxa, an ai assistant."
    case = TestCase(id="everyday-chat-nice-to-meet-you", category="chat",
                    prompt="nice to meet you",
                    expected_keywords=["meet|glad|happy|nice|too|hello|help|today"])
    grade = grade_logged_reply(case, spoken, "", played=False)
    assert not grade.passed


def test_park_case_expects_the_destination():
    # rc10: "can you show me the way to the park" expected "walking" the prompt never said.
    path = Path(__file__).resolve().parents[1] / "voxatest" / "data" / "test_cases_2.json"
    cases = json.loads(path.read_text())["cases"]
    case = next(c for c in cases if c["id"] == "web2-04-p1")
    assert case["expected_keywords"] == ["park"]

def test_stop_media_players_reads_a_fully_unpacked_status_string() -> None:
    # rc11 live run: "Could not check playback ...: 'str' object has no attribute 'unpack'" after
    # every case - real PyGObject returns the PlaybackStatus already unpacked to a str.
    from types import SimpleNamespace

    from voxatest.runner import stop_media_players

    stopped: list[str] = []

    class Reply:
        def __init__(self, value):
            self.value = value

        def unpack(self):
            return self.value

    class Bus:
        def call_sync(self, name, path, iface, method, params, reply_type, flags, timeout, cancel):
            if method == "ListNames":
                return Reply((["org.mpris.MediaPlayer2.brave.instance2", "org.other"],))
            if method == "Get":
                return Reply(("Playing",))  # what real PyGObject returns: (str,), no nested Variant
            stopped.append(name)
            return Reply(())

    glib = SimpleNamespace(Variant=lambda fmt, value: value, VariantType=lambda fmt: fmt)
    gio = SimpleNamespace(DBusCallFlags=SimpleNamespace(NONE=0))
    assert stop_media_players(Bus(), gio, glib) == 1
    assert stopped == ["org.mpris.MediaPlayer2.brave.instance2"]
