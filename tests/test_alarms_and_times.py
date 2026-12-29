"""Alarms, and reminders at the times people really say (#239)."""

from __future__ import annotations

from datetime import datetime

import pytest

from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.intents import route, route_spoken
from voxa.agent.reminders import ReminderStore, parse_when
from voxa.agent.tools import delay as delay_tool
from voxa.agent.tools import reminders as tool

NOW = datetime(2026, 12, 23, 14, 0)  # a Wednesday


@pytest.mark.parametrize(("said", "due"), [
    ("at seven", "12-23 19:00"), ("seven thirty", "12-23 19:30"), ("half past six", "12-23 18:30"), ("quarter to seven", "12-23 18:45"),
    ("twenty five past six", "12-23 18:25"), ("at seven oh five", "12-23 19:05"), ("at 5 p.m.", "12-23 17:00"), ("at 9 o'clock", "12-23 21:00"),
    ("at noon", "12-24 12:00"), ("at midnight", "12-24 00:00"), ("tonight at midnight", "12-24 00:00"), ("at twelve", "12-24 12:00"),
    ("tomorrow", "12-24 09:00"), ("tomorrow evening", "12-24 19:00"), ("at seven tomorrow", "12-24 07:00"), ("tomorrow at 3", "12-24 15:00"),
    ("tonight", "12-23 20:00"), ("tonight at ten", "12-23 22:00"), ("at seven in the morning", "12-24 07:00"),
    ("friday at ten", "12-25 10:00"), ("on Friday evening", "12-25 19:00"), ("the day after tomorrow", "12-25 09:00"),
    ("24th of december", "12-24 09:00"), ("in two days", "12-25 14:00"), ("in half an hour", "12-23 14:30"),
    # Nobody who says "at one" in the afternoon means one in the night.
    ("at one", "12-24 13:00"),
])
def test_a_time_as_people_say_it(said, due) -> None:
    assert parse_when(said, NOW) == datetime.strptime(f"2026-{due}", "%Y-%m-%d %H:%M")


@pytest.mark.parametrize("said", ["the shop", "at the shop", "the milk", "chapter 7", "something", "the first time", "one thing", "at 25", "at 99pm", ""])
def test_what_is_not_a_time(said) -> None:
    assert parse_when(said, NOW) is None


@pytest.mark.parametrize(("said", "when", "text"), [
    ("Set an alarm for seven thirty", "seven thirty", "wake up"),
    ("Wake me up at 7", "at 7 in the morning", "wake up"),
    ("Could you wake me at half past six tomorrow, please?", "at half past six tomorrow in the morning", "wake up"),
    ("Set an alarm for 5 pm", "5 pm", "wake up"),
    ("Wake me up in twenty minutes", "in twenty minutes", "wake up"),
    ("Remind me tonight to call mum", "tonight", "call mum"),
    ("Remind me to call mum tomorrow evening", "tomorrow evening", "call mum"),
    ("Remind me tomorrow at ten to pay the rent", "tomorrow at ten", "pay the rent"),
    ("Remind me to meet Ana at the shop at five", "at five", "meet Ana at the shop"),
    ("Remind me about the meeting on Friday at ten", "on Friday at ten", "the meeting"),
    ("Remind me to go to the dentist next Friday at 3 pm", "next Friday at 3 pm", "go to the dentist"),
    ("Don't let me forget to call mum tonight", "tonight", "call mum"),
    ("Remind me to take my pills every day at 8", "every day at 8", "take my pills"),
    # As before.
    ("Remind me to take the bread out in 20 minutes", "20 minutes", "take the bread out"),
])
def test_asking_for_it(said, when, text) -> None:
    call = route(said)
    assert call is not None and (call.tool, call.args) == ("set_reminder", {"when": when, "text": text})


def test_an_alarm_can_be_cancelled_and_asked_about() -> None:
    assert route("Cancel my alarm").args == {"name": "wake up"}
    assert route("What alarms do I have?").tool == "list_reminders"


@pytest.mark.parametrize("said", ["Wake me up before you go", "You remind me of summer", "Remind me why I do this", "Remind me to read chapter 7"])
def test_no_time_no_reminder(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "reminders.json"
    monkeypatch.setattr(tool, "ReminderStore", lambda: ReminderStore(path))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(tool, "datetime", Clock)
    return path


@pytest.mark.parametrize(("when", "text", "speech"), [
    ("at five", "call my mum", "I'll remind you at 5:00 PM to call your mum."),
    ("friday at ten", "the meeting", "I'll remind you on Friday at 10:00 AM about the meeting."),
    ("at 7 in the morning", "wake up", "I'll wake you tomorrow at 7:00 AM."),
    ("the first", "pay the rent", "I'll remind you on January 1 at 9:00 AM to pay the rent."),
    ("every day at 8 am", "take my pills", "I'll remind you tomorrow at 8:00 AM to take your pills. Only this once: I can't repeat a reminder yet."),
])
def test_she_says_which_day(store, when, text, speech) -> None:
    result = tool._set_reminder_handler({"when": when, "text": text})
    assert result.ok and result.speech == speech
    assert [item.text for item in ReminderStore(store).upcoming()] == [text]


# ---------------------------------------------------------------- why did that take so long (#196)

#: The issue's synthetic turn: model generation runs 0-4 s, speech preparation 2-3 s,
#: playback begins at 3 s. The user waited three seconds to hear audio; the reply ended
#: at four. Adjacent spans add up to the turn (200+800+1000+1000+0 = 3000); the naive
#: sum of overlapping stage durations (4+1) would be five.
STAGE_TIMINGS = {
    "vad_endpoint_ms": 200,
    "endpoint_stt_ms": 800,
    "stt_route_ms": 1000,
    "route_first_pcm_ms": 1000,
    "first_pcm_sink_ms": 0,
    "vad_first_pcm_ms": 3000,
    "vad_sink_ms": 3000,
    "vad_reply_end_ms": 4000,
}


@pytest.fixture
def action_log(tmp_path, monkeypatch):
    path = tmp_path / "actions.jsonl"
    monkeypatch.setattr(delay_tool, "ActionLog", lambda: ActionLog(path))
    return ActionLog(path)


def _stage_record(heard: str, timings: dict, gaps: list[float] | None = None, detail: str = "t1") -> ActionRecord:
    return ActionRecord(
        time="2026-12-29T10:00:00", heard=heard, route="stage", detail=detail, timings=timings, gaps=gaps,
        meta={"hardware": "cpu", "whisper": "base-en", "voice_proc": "up"},
    )


def test_the_delay_of_one_turn_is_explained(action_log) -> None:
    action_log.append(_stage_record("what's the weather", STAGE_TIMINGS))
    result = delay_tool.explain_delay({})
    assert result.ok
    assert "3.0 seconds" in result.speech  # time to the first audible output
    assert "4.0 seconds" in result.speech  # time to the end, recorded separately
    assert "5.0 seconds" not in result.speech  # overlapping stages are not summed into the wait


def test_overlapping_stages_add_up(action_log) -> None:
    """The adjacent spans of the record sum to the whole turn, so the longest part is real."""
    action_log.append(_stage_record("what's the weather", STAGE_TIMINGS))
    result = delay_tool.explain_delay({})
    assert sum(STAGE_TIMINGS[name] for name in ("vad_endpoint_ms", "endpoint_stt_ms", "stt_route_ms", "route_first_pcm_ms", "first_pcm_sink_ms")) == STAGE_TIMINGS["vad_sink_ms"] == 3000
    assert "finding the answer" in result.speech and "1.0 seconds" in result.speech


def test_a_followup_still_refers_to_the_original_turn(action_log) -> None:
    """The explanation turn itself is a delay question: a follow-up must not explain it."""
    action_log.append(_stage_record("what's the weather", STAGE_TIMINGS, detail="t1"))
    action_log.append(_stage_record("why did that take so long", {"vad_sink_ms": 500, "vad_reply_end_ms": 1500}, detail="t2"))
    result = delay_tool.explain_delay({})
    assert "3.0 seconds" in result.speech
    assert "0.5 seconds" not in result.speech


def test_an_interrupted_reply_has_no_end(action_log) -> None:
    timings = dict(STAGE_TIMINGS)
    del timings["vad_reply_end_ms"]
    action_log.append(_stage_record("what's the weather", timings))
    result = delay_tool.explain_delay({})
    assert "3.0 seconds" in result.speech
    assert "interrupted" in result.speech
    assert "4.0 seconds" not in result.speech


def test_a_measured_pause_is_said_as_a_pause(action_log) -> None:
    """An intentional listening pause inside the reply is reported as measured, nothing else is attributed."""
    action_log.append(_stage_record("what's the weather", STAGE_TIMINGS, gaps=[1.25]))
    result = delay_tool.explain_delay({})
    assert "pause" in result.speech and "1.2 seconds" in result.speech


def test_without_data_she_says_so(action_log) -> None:
    result = delay_tool.explain_delay({})
    assert result.ok and "no measured" in result.speech
