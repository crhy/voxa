"""Alarms, and reminders at the times people really say (#239, #252)."""

from __future__ import annotations

from datetime import datetime

import pytest

from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.intents import route, route_spoken
from voxa.agent.reminders import ReminderFlow, ReminderStore, parse_when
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


@pytest.mark.parametrize(("said", "when", "name"), [
    ("Move my alarm to 8", "8", ""),
    ("Change my alarm to eight", "eight", ""),
    ("Move my alarm to seven thirty", "seven thirty", ""),
    ("Change my alarm to 7:30 tomorrow", "7:30 tomorrow", ""),
    ("Move my dentist reminder to 9", "9", "dentist"),
    ("Move my reminder to call mum to tomorrow at ten", "tomorrow at ten", ""),
    ("Change my 7am alarm to 8", "8", ""),
    ("Reschedule my alarm for noon", "noon", ""),
    ("Shift my alarm to six forty five", "six forty five", ""),
    ("Move my alarm back to seven", "seven", ""),
    ("Move my alarm to eight instead", "eight", ""),
    ("Can you move my alarm to 8", "8", ""),
])
def test_an_alarm_can_be_moved(said, when, name) -> None:
    call = route_spoken(said)[0]
    assert call is not None and (call.tool, call.args) == ("move_reminder", {"when": when, "name": name})


@pytest.mark.parametrize(("said", "day", "name"), [
    ("Don't wake me up tomorrow", "tomorrow", ""),
    ("Skip tomorrow's alarm", "tomorrow", ""),
    ("Skip my alarm tomorrow", "tomorrow", ""),
    ("Don't wake me tomorrow", "tomorrow", ""),
    ("Don't remind me friday", "friday", ""),
    ("Skip the alarm on friday", "friday", ""),
    ("Skip my pills reminder tomorrow", "tomorrow", "pills"),
    ("Miss tomorrow's alarm", "tomorrow", ""),
    ("Leave out tomorrow's reminder", "tomorrow", ""),
    ("No alarm tomorrow", "tomorrow", ""),
    ("I don't want an alarm tomorrow", "tomorrow", ""),
    ("Don't wake me up on monday", "monday", ""),
])
def test_an_alarm_can_be_skipped(said, day, name) -> None:
    call = route_spoken(said)[0]
    assert call is not None and (call.tool, call.args) == ("skip_reminder", {"day": day, "name": name})


@pytest.mark.parametrize("said", [
    "Wake me up at seven", "Cancel my alarm", "Set my alarm for seven", "What time is my alarm",
    "Move the table to the window", "Change my reminder to call mum", "Skip the meeting tomorrow",
    "Remind me to call mum at five", "Move my pasta timer to 10 minutes", "Change my alarm text to buy milk",
    "Move the file from downloads to documents", "Skip this song",
])
def test_what_does_not_move_or_skip(said) -> None:
    call = route_spoken(said)[0]
    assert call is None or call.tool not in ("move_reminder", "skip_reminder")


@pytest.mark.parametrize("said", ["You remind me of summer", "She reminds me of her mother", "That reminds me of a story"])
def test_not_a_reminder_request(said) -> None:
    assert route_spoken(said)[0] is None


@pytest.mark.parametrize(("said", "text"), [
    ("Remind me to call mum", "call mum"),
    ("Wake me up", "wake up"),
    ("Set an alarm", "wake up"),
    ("Remind me", ""),
    ("Set a reminder", ""),
    ("Remind me to take the pills", "take the pills"),
    ("Don't let me forget the milk", "the milk"),
    ("Remind me to call the dentist", "call the dentist"),
    ("Set a reminder to buy bread", "buy bread"),
    ("Wake me", "wake up"),
    ("Remind me to read chapter 7", "read chapter 7"),
    ("Wake me up before you go", "wake up"),
    ("Remind me why I do this", "why I do this"),
])
def test_no_time_asks_when(said, text) -> None:
    call = route(said)
    assert call is not None and call.tool == "ask_when" and call.args == {"text": text}


@pytest.mark.parametrize(("said", "tool_name"), [
    ("Remind me to call mum at five", "set_reminder"),
    ("Wake me up at seven", "set_reminder"),
    ("Set an alarm for seven thirty", "set_reminder"),
    ("Remind me tomorrow to call mum", "set_reminder"),
    ("Wake me up in twenty minutes", "set_reminder"),
    ("Remind me tonight to call mum", "set_reminder"),
    ("What alarms do I have?", "list_reminders"),
    ("Cancel my alarm", "cancel_reminder"),
    ("Remind me to call mum at 5 pm tomorrow", "set_reminder"),
    ("Set an alarm for 6 in the morning", "set_reminder"),
])
def test_with_a_time_no_question(said, tool_name) -> None:
    call = route(said)
    assert call is not None and call.tool == tool_name


def test_flow_gives_a_time_and_sets_the_reminder() -> None:
    flow = ReminderFlow("call mum")
    assert flow.active
    speech, action = flow.feed("at five")
    assert action == "set" and not flow.active


def test_flow_cancels() -> None:
    flow = ReminderFlow("call mum")
    speech, action = flow.feed("never mind")
    assert action == "cancel" and not flow.active


def test_flow_non_time_ends_it() -> None:
    flow = ReminderFlow("call mum")
    speech, action = flow.feed("open firefox")
    assert action is None and not flow.active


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
    ("every day at 8 am", "take my pills", "I'll remind you every day at 8:00 AM to take your pills."),
])
def test_she_says_which_day(store, when, text, speech) -> None:
    result = tool._set_reminder_handler({"when": when, "text": text})
    assert result.ok and result.speech == speech
    assert [item.text for item in ReminderStore(store).upcoming()] == [text]


def test_moving_an_alarm_keeps_one_alarm_in_the_morning(store) -> None:
    tool._set_reminder_handler({"when": "at seven tomorrow", "text": "wake up"})
    result = tool._move_reminder_handler({"when": "eight", "name": ""})
    assert result.ok and result.speech == "Your alarm is now tomorrow at 8:00 AM."
    items = ReminderStore(store).upcoming()
    assert len(items) == 1
    assert (items[0].due, items[0].text, items[0].kind) == (datetime(2026, 12, 24, 8, 0), "wake up", "alarm")


def test_a_reminder_by_name_moves_and_the_rest_stays(store) -> None:
    tool._set_reminder_handler({"when": "at five", "text": "call my mum"})
    tool._set_reminder_handler({"when": "friday at ten", "text": "the meeting"})
    result = tool._move_reminder_handler({"when": "at six", "name": "mum"})
    assert result.ok and result.speech == "Your reminder to call your mum is now at 6:00 PM."
    assert [(item.text, item.due) for item in ReminderStore(store).upcoming()] == [
        ("call my mum", datetime(2026, 12, 23, 18, 0)), ("the meeting", datetime(2026, 12, 25, 10, 0))
    ]


def test_without_an_alarm_she_says_so(store) -> None:
    result = tool._move_reminder_handler({"when": "eight", "name": ""})
    assert not result.ok and result.speech == "You have no reminders."


def test_with_several_she_asks_which_one(store) -> None:
    tool._set_reminder_handler({"when": "at seven tomorrow", "text": "wake up"})
    tool._set_reminder_handler({"when": "friday at ten", "text": "the meeting"})
    result = tool._move_reminder_handler({"when": "eight", "name": ""})
    assert not result.ok and result.speech.startswith("Which reminder? You have wake up at 7:00 AM and the meeting at 10:00 AM.")


def test_skipping_tomorrow_leaves_the_rest(store) -> None:
    tool._set_reminder_handler({"when": "at seven tomorrow", "text": "wake up"})
    tool._set_reminder_handler({"when": "friday at ten", "text": "the meeting"})
    result = tool._skip_reminder_handler({"day": "tomorrow", "name": ""})
    assert result.ok and result.speech == "Okay, your alarm for tomorrow is off."
    assert [item.text for item in ReminderStore(store).upcoming()] == ["the meeting"]


def test_skipping_a_day_with_nothing_on_it(store) -> None:
    tool._set_reminder_handler({"when": "friday at ten", "text": "the meeting"})
    result = tool._skip_reminder_handler({"day": "tomorrow", "name": ""})
    assert not result.ok and result.speech == "You have nothing set for tomorrow."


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
