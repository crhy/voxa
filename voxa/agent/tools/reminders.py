from __future__ import annotations

import math
import re
from dataclasses import replace
from datetime import datetime, timedelta

from voxa.agent import dates, durations
from voxa.agent.memory_facts import echo_fact
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.reminders import (
    ALARM,
    REMINDER_ASK_WHEN,
    Reminder,
    ReminderStore,
    _days_in_month,
    new_id,
    parse_repeat,
    parse_when,
    timer_name,
)
from voxa.agent.result import ToolResult
from voxa.agent.timertalk import ALL

SNOOZE_DEFAULT = "5 minutes"
SNOOZE_WITHIN = timedelta(minutes=15)

_ORDINAL_WORD = {number: word for word, number in dates.ORDINALS.items()}
_MONTH_NAME: dict[int, str] = {}
for _name, _number in dates.MONTHS.items():
    if _number not in _MONTH_NAME or len(_name) > len(_MONTH_NAME[_number]):
        _MONTH_NAME[_number] = _name
_COUNT_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
               11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
               18: "eighteen", 19: "nineteen", 20: "twenty"}
_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _weekdays_of(rule: str) -> set[str] | None:
    """The weekdays a rule rings on, or None when it is not about weekdays."""
    if rule == "weekday":
        return {"monday", "tuesday", "wednesday", "thursday", "friday"}
    days = rule.split(",")
    return set(days) if all(name in _WEEKDAY_NAMES for name in days) else None

#: The alert the window delivered last, and when: what "snooze" is about.
last_fired: tuple[Reminder, datetime] | None = None


def note_fired(item: Reminder, now: datetime) -> None:
    global last_fired
    last_fired = (item, now)


def _fmt_time(due: datetime) -> str:
    return due.strftime("%I:%M %p").lstrip("0")


def _spoken_due(due: datetime, now: datetime) -> str:
    """ "at 7:00 PM", "tomorrow at 9:00 AM", "on Friday at 10:00 AM", "on January 1 at 9:00 AM"."""
    days = (due.date() - now.date()).days
    if days == 0:
        day = ""
    elif days == 1:
        day = "tomorrow "
    elif days < 7:
        day = f"on {due:%A} "
    else:
        day = f"on {due:%B} {due.day} "
    return f"{day}at {_fmt_time(due)}"


def _save_failed(what: str) -> ToolResult:
    return ToolResult.failure(f"I couldn't save {what}. Please try again.")


def _repeat_how(rule: str, due: datetime) -> str:
    """How a reminder repeats, for the voice: "every day at 8:00 AM", "every Monday and Thursday at 6:00 PM"."""
    at = f" at {_fmt_time(due)}"
    if rule == "day":
        return f"every day{at}"
    if rule == "weekday":
        return f"every weekday{at}"
    days = rule.split(",")
    if all(name in _WEEKDAY_NAMES for name in days):
        return f"every {_and([name.capitalize() for name in days])}{at}"
    if rule.startswith("hours:"):
        count = int(rule[6:])
        return f"every {_COUNT_WORD.get(count, count)} hours"
    if rule.startswith("month:"):
        return f"on the {_ORDINAL_WORD.get(int(rule[6:]), rule[6:])} of every month{at}"
    if rule.startswith("year:"):
        month, day = (int(part) for part in rule[5:].split("-"))
        return f"every year on {_MONTH_NAME.get(month, str(month)).capitalize()} {day}{at}"
    return ""


def _first_due(rule: str, phrase: str, now: datetime) -> datetime | None:
    """The moment of the first ring: the next one the rule allows, at the spoken time when there is one."""
    if rule.startswith("hours:"):
        return now + timedelta(hours=int(rule[6:]))
    wanted = _weekdays_of(rule)
    stamp = parse_when(phrase, now) if phrase.strip() else None
    if stamp is not None:
        if wanted is not None:
            day = stamp.date()
            while day.strftime("%A").lower() not in wanted:
                day += timedelta(days=1)
            return datetime(day.year, day.month, day.day, stamp.hour, stamp.minute)
        return stamp
    if rule == "day":
        return parse_when("tomorrow", now)
    if wanted is not None:
        day = now.date() + timedelta(days=1)
        while day.strftime("%A").lower() not in wanted:
            day += timedelta(days=1)
        return datetime(day.year, day.month, day.day, 9)
    if rule.startswith("month:"):
        day = int(rule[6:])
        year, month = now.year, now.month
        if now.day >= day:
            month, year = (month % 12) + 1, year + (month == 12)
        return datetime(year, month, min(day, _days_in_month(year, month)), 9)
    if rule.startswith("year:"):
        month, day = (int(part) for part in rule[5:].split("-"))
        year = now.year if (now.month, now.day) <= (month, day) else now.year + 1
        return datetime(year, month, min(day, _days_in_month(year, month)), 9)
    return None


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _left(item: Reminder, now: datetime) -> str:
    return durations.spoken((item.due - now).total_seconds())


def _called(item: Reminder) -> str:
    return timer_name(item.text, item.label) if item.kind == "timer" else f"reminder to {item.text}"


def _pick(items: list[Reminder], name: str, what: str) -> tuple[Reminder | None, str]:
    """(the one that is meant, "") or (None, what to say instead). Never a guess between two."""
    if not items:
        return None, f"You have no {what}s."
    wanted = name.casefold().strip()
    if wanted:
        names = {item.id: (item.label or item.text).casefold() for item in items}
        found = [item for item in items if names[item.id] == wanted or _called(item).casefold() == f"{wanted} {what}"]
        found = found or [item for item in items if wanted in names[item.id]]
        if not found:
            return None, f"You have no {name} {what}." if what == "timer" else f"You have no reminder about {name}."
        items = found
    if len(items) == 1:
        return items[0], ""
    now = datetime.now()
    if what == "timer":
        listed = _and([f"the {_called(item)} with {_left(item, now)} left" for item in items])
    else:
        listed = _and([f"{item.text} at {_fmt_time(item.due)}" for item in items])
    return None, f"Which {what}? You have {listed}."


def _timers(store: ReminderStore) -> list[Reminder]:
    return [item for item in store.upcoming() if item.kind == "timer"]


def _set_timer_handler(args: dict[str, str]) -> ToolResult:
    duration = args["duration"].strip()
    label = args.get("name", "").strip()
    now = datetime.now()
    due = parse_when(f"in {duration}", now)
    if due is None:
        return ToolResult.failure("I couldn't understand that duration.")
    store = ReminderStore()
    if label:
        # Two timers of one name could not be told apart later.
        taken = {item.label.casefold() for item in _timers(store)}
        base, number = label, 2
        while label.casefold() in taken:
            label, number = f"{base} {number}", number + 1
    try:
        store.add(Reminder(id=new_id("t"), due=due, text=duration, kind="timer", label=label))
    except OSError:
        return _save_failed("that timer")
    speech = f"{label[0].upper()}{label[1:]} timer set for {duration}." if label else f"Timer set for {duration}."
    return ToolResult.success(speech, detail=due.isoformat(timespec="seconds"))


def _timer_left_handler(args: dict[str, str]) -> ToolResult:
    timers = _timers(ReminderStore())
    now = datetime.now()
    if len(timers) > 1 and not args.get("name", "").strip():
        listed = _and([f"{_left(item, now)} on the {_called(item)}" for item in timers])
        return ToolResult.success(f"You have {listed}.")
    item, problem = _pick(timers, args.get("name", ""), "timer")
    if item is None:
        return ToolResult.failure(problem)
    return ToolResult.success(f"{_left(item, now)} left on the {_called(item)}.")


def _timer_add_handler(args: dict[str, str]) -> ToolResult:
    extra = durations.seconds(args["duration"])
    if extra is None:
        return ToolResult.failure("I couldn't understand that duration.")
    store = ReminderStore()
    item, problem = _pick(_timers(store), args.get("name", ""), "timer")
    if item is None:
        return ToolResult.failure(problem)
    item = replace(item, due=item.due + timedelta(seconds=extra))
    try:
        store.add(item)
    except OSError:
        return _save_failed("that change")
    return ToolResult.success(f"The {_called(item)} now has {_left(item, datetime.now())} left.")


def _cancel_timer_handler(args: dict[str, str]) -> ToolResult:
    store = ReminderStore()
    timers = _timers(store)
    name = args.get("name", "")
    if name.casefold() == ALL:
        if not timers:
            return ToolResult.success("You have no timers.")
        doomed = timers
        speech = f"Cancelled {len(timers)} timers." if len(timers) > 1 else f"Cancelled the {_called(timers[0])}."
    else:
        item, problem = _pick(timers, name, "timer")
        if item is None:
            return ToolResult.failure(problem)
        doomed = [item]
        speech = f"Cancelled the {_called(item)}."
    try:
        for item in doomed:
            store.remove(item.id)
    except OSError:
        return _save_failed("that change")
    return ToolResult.success(speech)


def _cancel_reminder_handler(args: dict[str, str]) -> ToolResult:
    store = ReminderStore()
    reminders = [item for item in store.upcoming() if item.kind not in ("timer", "focus")]
    item, problem = _pick(reminders, args.get("name", ""), "reminder")
    if item is None:
        return ToolResult.failure(problem)
    try:
        store.remove(item.id)
    except OSError:
        return _save_failed("that change")
    if item.kind == "alarm":
        return ToolResult.success(f"Your alarm {_spoken_due(item.due, datetime.now())} is off.")
    return ToolResult.success(f"Cancelled the reminder: {item.text}.")


def _movable(store: ReminderStore) -> list[Reminder]:
    return [item for item in store.upcoming() if item.kind in ("alarm", "reminder")]


def _move_reminder_handler(args: dict[str, str]) -> ToolResult:
    when, name = args["when"].strip(), args.get("name", "").strip()
    now = datetime.now()
    items = _movable(ReminderStore())
    item, problem = _pick(items, name, "reminder")
    if item is None and name and len(items) == 1:
        item, problem = _pick(items, "", "reminder")  # "my 7am alarm" names it by its time
    if item is None:
        return ToolResult.failure(problem)
    # The new time on the old moment's day: a morning alarm moved to "eight" stays a morning.
    due = parse_when(when, item.due)
    if due is None:
        return ToolResult.failure("I couldn't understand that time.")
    try:
        ReminderStore().add(replace(item, due=due))
    except OSError:
        return _save_failed("that change")
    if item.kind == "alarm":
        speech = f"Your alarm is now {_spoken_due(due, now)}."
    else:
        speech = f"Your reminder to {echo_fact(item.text)} is now {_spoken_due(due, now)}."
    return ToolResult.success(speech, detail=due.isoformat(timespec="seconds"))


def _skip_day_word(due: datetime, now: datetime) -> str:
    days = (due.date() - now.date()).days
    return "today" if days == 0 else "tomorrow" if days == 1 else f"{due:%A}"


def _skip_reminder_handler(args: dict[str, str]) -> ToolResult:
    day, name = args.get("day", "").strip(), args.get("name", "").strip()
    now = datetime.now()
    store = ReminderStore()
    items = _movable(store)
    if day:
        target = parse_when(day, now)
        if target is None:
            return ToolResult.failure("I couldn't understand that day.")
        same_day = [item for item in items if item.due.date() == target.date()]
        if not same_day:
            return ToolResult.failure(f"You have nothing set for {_skip_day_word(target, now)}.")
        item, problem = _pick(same_day, name, "reminder")
    else:
        item, problem = _pick(items, name, "reminder")
        if item is None and name and len(items) == 1:
            item, problem = _pick(items, "", "reminder")
    if item is None:
        return ToolResult.failure(problem)
    try:
        store.remove(item.id)
    except OSError:
        return _save_failed("that change")
    word = _skip_day_word(item.due, now) if day else ""
    if item.kind == "alarm":
        return ToolResult.success(f"Okay, your alarm for {word} is off.") if word else ToolResult.success("Okay, your alarm is off.")
    what = f" for {word}" if word else ""
    return ToolResult.success(f"Okay, I've left out your reminder to {echo_fact(item.text)}{what}.")


def _snooze_handler(args: dict[str, str]) -> ToolResult:
    global last_fired
    duration = args.get("duration", "").strip() or SNOOZE_DEFAULT
    length = durations.seconds(duration)
    if length is None:
        return ToolResult.failure("I couldn't understand that duration.")
    now = datetime.now()
    if last_fired is None or now - last_fired[1] > SNOOZE_WITHIN:
        return ToolResult.failure("Nothing has gone off just now.")
    due = now + timedelta(seconds=length)
    try:
        ReminderStore().add(replace(last_fired[0], id=new_id("s"), due=due))
    except OSError:
        return _save_failed("that")
    last_fired = None
    return ToolResult.success(f"Okay, again in {durations.spoken(length)}.", detail=due.isoformat(timespec="seconds"))


def _set_reminder_handler(args: dict[str, str]) -> ToolResult:
    when, text = args["when"].strip(), args["text"].strip()
    now = datetime.now()
    rule, phrase, _span = parse_repeat(when)
    due = _first_due(rule, phrase, now)
    if due is None:
        return ToolResult.failure("I couldn't understand that time.")
    try:
        ReminderStore().add(Reminder(id=new_id("r"), due=due, text=text, kind="alarm" if text == ALARM else "reminder", repeat=rule))
    except OSError:
        return _save_failed("that reminder")
    what = echo_fact(text)
    link = "about" if re.match(r"(?:the|a|an|your|our|his|her|their|this|that)\b", what, re.IGNORECASE) else "to"
    if rule:
        how = _repeat_how(rule, due)
        said = f"I'll wake you {how}." if text == ALARM else f"I'll remind you {how} {link} {what}."
    else:
        spoken = _spoken_due(due, now)
        said = f"I'll wake you {spoken}." if text == ALARM else f"I'll remind you {spoken} {link} {what}."
    return ToolResult.success(said, detail=due.isoformat(timespec="seconds"))


def _ask_when_handler(args: dict[str, str]) -> ToolResult:
    """Ask "When?" and wait for the answer (#252)."""
    return ToolResult.success("When?", detail=f"{REMINDER_ASK_WHEN}\x00{args.get('text', '')}")


def _list_reminders_handler(args: dict[str, str]) -> ToolResult:
    store = ReminderStore()
    items = store.upcoming()
    if store.damaged:
        return ToolResult.failure("I can't read your saved reminders: the file is damaged. I kept it as it is.")
    if not items:
        return ToolResult.success("You have no reminders.")
    now = datetime.now()
    parts = []
    for r in items:
        if r.kind == "timer":
            parts.append(f"{_called(r)} with {_left(r, now)} left")
        elif r.kind == "focus":
            parts.append(f"focus time until {_fmt_time(r.due)}")
        elif r.repeat:
            how = _repeat_how(r.repeat, r.due)
            parts.append(f"an alarm {how}" if r.kind == "alarm" else f"{echo_fact(r.text)} {how}")
        elif r.kind == "alarm":
            parts.append(f"an alarm {_spoken_due(r.due, now)}")
        else:
            parts.append(f"{echo_fact(r.text)} {_spoken_due(r.due, now)}")
    if all(r.kind == "timer" for r in items):
        word = "timer"
    else:
        word = "reminder"
    return ToolResult.success(f"You have {len(items)} {word}{'s' if len(items) > 1 else ''}: {', '.join(parts)}.")


def _cancel_reminders_handler(args: dict[str, str]) -> ToolResult:
    """Every reminder; timers only when asked for too. A focus session has its own command."""
    kinds_kept = ("focus",) if args.get("which", "").casefold() == ALL else ("timer", "focus")
    store = ReminderStore()
    items = [item for item in store.upcoming() if item.kind not in kinds_kept]
    if not items:
        return ToolResult.success("There was nothing to cancel.")
    try:
        for item in items:
            store.remove(item.id)
    except OSError:
        return _save_failed("that change")
    return ToolResult.success(f"Cancelled {len(items)} reminder{'s' if len(items) > 1 else ''}.")


def _focus_start_handler(args: dict[str, str]) -> ToolResult:
    duration = args.get("duration", "").strip() or "25 minutes"
    what = args.get("what", "").strip()
    now = datetime.now()
    due = parse_when(f"in {duration}", now)
    if due is None:
        return ToolResult.failure("I couldn't understand that duration.")
    store = ReminderStore()
    earlier = [item for item in store.upcoming() if item.kind == "focus"]
    try:
        store.add(Reminder(id=new_id("f"), due=due, text=what, kind="focus"))
        for item in earlier:
            store.remove(item.id)
    except OSError:
        return _save_failed("that focus session")
    suffix = f" for {what}" if what else ""
    return ToolResult.success(
        f"Focus time started: {duration}{suffix}. I'll tell you when it's over.",
        detail=due.isoformat(timespec="seconds"),
    )


def _focus_status_handler(args: dict[str, str]) -> ToolResult:
    now = datetime.now()
    store = ReminderStore()
    focus = [r for r in store.upcoming() if r.kind == "focus"]
    if not focus and _timers(store):
        return _timer_left_handler({})  # "How long is left?" is about the timer then
    if not focus:
        return ToolResult.success("You are not in a focus session.")
    due = min(r.due for r in focus)
    minutes = max(1, math.ceil((due - now).total_seconds() / 60))
    word = "minute" if minutes == 1 else "minutes"
    return ToolResult.success(f"You have {minutes} {word} of focus time left.")


def _focus_stop_handler(args: dict[str, str]) -> ToolResult:
    store = ReminderStore()
    focus = [r for r in store.upcoming() if r.kind == "focus"]
    if not focus:
        return ToolResult.success("You are not in a focus session.")
    try:
        for item in focus:
            store.remove(item.id)
    except OSError:
        return _save_failed("that change")
    return ToolResult.success("Focus time ended.")


def reminders_tools() -> list[Tool]:
    return [
        Tool(
            name="set_timer",
            description="Set a countdown timer, e.g. for 10 minutes, optionally with a name.",
            parameters={
                "duration": "the duration, e.g. '10 minutes' or '2 hours'",
                "name": "what it is called, e.g. 'pasta', optional",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=_set_timer_handler,
            required=("duration",),
        ),
        Tool(
            name="set_reminder",
            description="Remind the user at a spoken time, e.g. at 3pm to call the dentist.",
            parameters={"when": "the when-phrase, e.g. 'at 3pm' or 'in 10 minutes'", "text": "what to remind about"},
            risk=RiskLevel.REVERSIBLE,
            handler=_set_reminder_handler,
            required=("when", "text"),
        ),
        Tool(
            name="ask_when",
            description="Ask when a reminder should fire, then wait for the answer (#252).",
            parameters={"text": "what to remind about"},
            risk=RiskLevel.REVERSIBLE,
            handler=_ask_when_handler,
            required=("text",),
        ),
        Tool(
            name="list_reminders",
            description="List the timers and reminders still waiting.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_list_reminders_handler,
        ),
        Tool(
            name="cancel_reminders",
            description="Cancel every reminder.",
            parameters={"which": "'all' to cancel the timers too, optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_cancel_reminders_handler,
        ),
        Tool(
            name="cancel_reminder",
            description="Cancel one reminder.",
            parameters={"name": "words from the reminder, optional when there is only one"},
            risk=RiskLevel.REVERSIBLE,
            handler=_cancel_reminder_handler,
        ),
        Tool(
            name="move_reminder",
            description="Move an alarm or reminder to a new time, e.g. move the alarm to eight.",
            parameters={"when": "the new time, e.g. 'eight' or 'tomorrow at 7'", "name": "words from the reminder, optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_move_reminder_handler,
            required=("when",),
        ),
        Tool(
            name="skip_reminder",
            description="Leave out one day of an alarm or reminder, e.g. skip tomorrow's alarm.",
            parameters={"day": "the day to leave out, e.g. 'tomorrow'; empty means the one that is left", "name": "words from the reminder, optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_skip_reminder_handler,
        ),
        Tool(
            name="cancel_timer",
            description="Cancel one timer, or all of them.",
            parameters={"name": "the timer's name, 'all', or empty when there is only one"},
            risk=RiskLevel.REVERSIBLE,
            handler=_cancel_timer_handler,
        ),
        Tool(
            name="timer_left",
            description="Say how much time is left on a timer.",
            parameters={"name": "the timer's name, optional"},
            risk=RiskLevel.READ_ONLY,
            handler=_timer_left_handler,
        ),
        Tool(
            name="timer_add",
            description="Give a running timer more time.",
            parameters={"duration": "how much longer, e.g. '5 minutes'", "name": "the timer's name, optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_timer_add_handler,
            required=("duration",),
        ),
        Tool(
            name="snooze",
            description="Bring back the timer or reminder that just went off a little later.",
            parameters={"duration": "how much later, e.g. '5 minutes', optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_snooze_handler,
        ),
        Tool(
            name="focus_start",
            description="Start a focus session, e.g. for 25 minutes, optionally on a task.",
            parameters={"duration": "the duration, e.g. '25 minutes'; empty means 25 minutes", "what": "what to focus on, optional"},
            risk=RiskLevel.REVERSIBLE,
            handler=_focus_start_handler,
        ),
        Tool(
            name="focus_status",
            description="Report how much focus time is left.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_focus_status_handler,
        ),
        Tool(
            name="focus_stop",
            description="End the focus session.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_focus_stop_handler,
        ),
    ]
