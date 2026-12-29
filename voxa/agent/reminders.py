"""Timers and reminders: pure Python, no GTK, no host access.

A reminder is a small record (id, due, text, kind) kept in a JSON file next to
the action log, so it survives a restart. ``parse_when`` turns the spoken
phrasings ("in 10 minutes", "at half past six", "Friday evening") into datetimes.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from voxa.agent import dates, durations
from voxa.agent.actionlog import default_path as action_default_path

log = logging.getLogger(__name__)

__all__ = ["ALARM", "REMINDER_ASK_WHEN", "Reminder", "ReminderFlow", "ReminderStore", "answers_alarm", "default_path", "focus_phrase", "new_id", "parse_request", "parse_when", "reminder_phrase", "timer_name", "timer_phrase"]


def default_path() -> Path:
    """Where reminders.json lives: next to the action log."""
    return action_default_path().parent / "reminders.json"


_IN_DURATION = re.compile(r"^in\s+(.+)$", re.IGNORECASE)
_WORDS = {word: number for number, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_TEN_AND_ONE = re.compile(rf"\b({'|'.join(_TENS)})[ -]({'|'.join(list(_WORDS)[:9])})\b")
_NUMBER = re.compile(rf"\b({'|'.join([*_TENS, *sorted(_WORDS, key=len, reverse=True)])})\b")
_WEEKDAY = "(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_MONTH = "(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_DAY = re.compile(
    rf"(?:\b(?:on|this|coming) )*\b(today|tomorrow|(?:next )?{_WEEKDAY}|in (?:a|\w+) (?:weeks?|days?)"
    rf"|the \w+(?: of {_MONTH})?|{_MONTH} (?:the )?\w+|\d{{1,2}}(?:st|nd|rd|th)? (?:of )?{_MONTH})\b"
)
# What a part of the day means without a clock time.
_PARTS = {"morning": 9, "afternoon": 15, "evening": 19, "night": 21, "tonight": 20}
_PART = re.compile(r"(?:\b(?:in the|this|at) )?\b(morning|afternoon|evening|night|tonight)\b")
_CLOCK = re.compile(r"(?:(?:at|by|around|about|for) )*(\d{1,2})(?:[: ](?:oh )?(\d{1,2}))?(?: ?(am|pm))?")
_PAST = re.compile(r"(?:(?:at|by|around|about|for) )*(half|quarter|\d{1,2})(?: minutes?)? (past|after|to|before) (\d{1,2})(?: ?(am|pm))?")
_NOON = re.compile(r"(?:(?:at|by|around|about|for) )*(noon|midday|lunch ?time|midnight)")


def _digits(text: str) -> str:
    """ "seven thirty" is "7 30", "twenty five to six" is "25 to 6"."""
    text = _TEN_AND_ONE.sub(lambda two: str(_TENS[two[1]] + _WORDS[two[2]]), text)
    return _NUMBER.sub(lambda one: str(_TENS.get(one[1]) or _WORDS[one[1]]), text)


def _clock(text: str) -> tuple[int, int, str] | None:
    """(hour, minute, "am"/"pm"/"24"/"") when the whole text is a clock time."""
    if (word := _NOON.fullmatch(text)) is not None:
        return (0, 0, "24") if word[1] == "midnight" else (12, 0, "24")
    if (past := _PAST.fullmatch(text)) is not None:
        minutes = {"half": 30, "quarter": 15}.get(past[1]) or int(past[1])
        hour, half = int(past[3]), past[4] or ""
        if past[2] in ("to", "before"):
            hour, minutes = hour - 1 or 12, 60 - minutes
    elif (clock := _CLOCK.fullmatch(text)) is not None:
        hour, minutes, half = int(clock[1]), int(clock[2] or 0), clock[3] or ""
    else:
        return None
    if not (0 <= hour <= 23 and 0 <= minutes <= 59) or (half and hour > 12):
        return None
    return hour, minutes, half or ("24" if hour == 0 or hour > 12 else "")


def parse_when(text: str, now: datetime) -> datetime | None:
    """Turn a spoken when-phrase into a datetime, or None when it is not one.

    "At seven" means the next seven o'clock, morning or evening, but not in the night. With a day, one to six is the afternoon and seven
    to eleven the morning, unless the words say otherwise.
    """
    s = " ".join(re.sub(r"[,;]", " ", text.lower().replace("\u2019", "'")).split()).strip(".!?")
    s = re.sub(r"\s*o'?clock\b", "", re.sub(r"\b([ap])\.? ?m\b\.?", r"\1m", s))
    if not s:
        return None

    duration = _IN_DURATION.match(s)
    # The router hands over "two hours" with the "in" already taken off.
    length = durations.seconds(duration.group(1) if duration else s)
    if length:
        return now + timedelta(seconds=length)

    day, part, rest = None, "", s
    if rest in ("later", "later today", "today"):
        return now + timedelta(hours=1)
    if (named := re.search(r"\bthe day after tomorrow\b", rest)) is not None:
        day = now.date() + timedelta(days=2)
    else:
        for named in _DAY.finditer(rest):
            spoken = re.sub(r"^in a ", "in one ", named[1])
            if (found := dates.parse_day(re.sub(r"^(\w+) the ", r"\1 ", spoken) if not spoken.startswith("the ") else spoken, now.date())) is not None:
                year, month, number = found
                day = date(year or now.year, month, number)
                if year is None and day < now.date():
                    day = date(now.year + 1, month, number)
                break
    if day is not None:
        rest = f"{rest[: named.start()]} {rest[named.end():]}"
    if (named := _PART.search(rest)) is not None:
        part = named[1]
        rest = f"{rest[: named.start()]} {rest[named.end():]}"
    rest = " ".join(_digits(" ".join(rest.split())).split())
    clock = _clock(rest) if rest else None
    if (rest and clock is None) or (day is None and not part and clock is None):
        return None

    hour, minute, half = clock or (_PARTS.get(part, 9), 0, "24")
    if half == "pm" or (not half and part in ("afternoon", "evening", "tonight")) or (not half and part == "night" and hour > 4):
        hour = hour % 12 + 12 if not (part in ("night", "tonight") and hour == 12) else 0
    elif half == "am" or part == "morning":
        hour %= 12 if half != "24" else 24
    elif not half and day is not None and day != now.date():
        hour += 12 if hour < 7 else 0
    elif not half:
        # The next seven o'clock, whichever half of the day it is in. Nobody means the middle of the night, except in it.
        first = datetime.combine(now.date(), time(hour % 12, minute))
        coming = (first + timedelta(hours=12 * n) for n in range(6))
        return next(at for at in coming if at > now and (at.hour > 5 or now.hour < 5))
    after_midnight = hour < 5 and (part in ("night", "tonight") or (day is None and rest == "midnight"))
    target = datetime.combine(day or now.date(), time(hour, minute))
    if after_midnight and day is not None:
        target += timedelta(days=1)
    if day is None or day == now.date():
        while target <= now:
            target += timedelta(days=1)
    return target


ALARM = "wake up"  # the text of a reminder that rings (#240)
REMINDER_ASK_WHEN = "reminder-ask-when"  # ToolResult.detail: Voxa asked "When?" and is waiting for the time (#252)
_ANSWERS_ALARM = re.compile(
    r"(?:(?:okay|ok|yes|yeah|alright|all right|thanks|thank you|i'm (?:up|awake)|i am (?:up|awake)|stop(?: it| ringing)?|enough|good morning|quiet"
    r"|(?:stop|turn off|switch off|cancel) (?:the |my |that )?alarm)[ ,.!]*)+", re.IGNORECASE)
_ASK = re.compile(r"(?:remind me|(?:set|make|create|add|give me) (?:me )?a reminder|don't let me forget) ?(.+)", re.IGNORECASE)
_ALARM = re.compile(
    r"(?:(?:set|make|put|give me|create|add) (?:an |the |my )?alarm(?: clock)?(?: (?:for|to|on))?|(?P<up>(?:wake me(?: up)?|get me up|i (?:need|have|want) to (?:wake|get) up))) (?P<when>.+?)(?: up)?",
    re.IGNORECASE,
)
_ALARM_OFF = re.compile(r"(?:cancel|delete|remove|stop|turn off|switch off) (?:my |the |that )?alarm", re.IGNORECASE)
_ALARM_LIST = re.compile(r"(?:what|which) alarms? (?:do i have|are set|have i set)|(?:do i have|is there) an alarm(?: set)?|is (?:my|the) alarm (?:set|on)|when is my alarm", re.IGNORECASE)
# Bare requests with no time: "Wake me up", "Set an alarm", "Remind me" (#252)
_BARE_WAKE = re.compile(r"(?:wake me(?: up)?|get me up|i (?:need|have|want) to (?:wake|get) up)", re.IGNORECASE)
_BARE_ALARM_SET = re.compile(r"(?:(?:set|make|put|give me|create|add) (?:an |the |my )?alarm(?: clock)?)", re.IGNORECASE)
_BARE_REMIND = re.compile(r"(?:remind me|(?:set|make|create|add|give me) (?:me )?a reminder|don'?t let me forget)", re.IGNORECASE)
_TIME_BEGINS = re.compile(
    rf"(?:at|by|in|on|around|today|tomorrow|tonight|this|next|the day after|later|noon|midnight|half past|quarter (?:past|to)|{_WEEKDAY})\b|\d{{1,2}}(?::\d\d)? ?(?:[ap]\.?m)\b", re.IGNORECASE
)
_HALF_SAID = re.compile(r"\b(?:[ap]\.?m|noon|midday|midnight|morning|afternoon|evening|night|tonight|minutes?|hours?|seconds?|1[3-9]|2[0-3])\b", re.IGNORECASE)


_AGAIN = re.compile(rf"\s*\b(?:every|each) (?:day|morning|afternoon|evening|night|week|month|year|hour|{_WEEKDAY})\b(?: (?:at|in|on) (?:(?!to\b|about\b)\S+ ?){{1,4}})?|\s*\bdaily\b(?: at \S+)?", re.IGNORECASE)

_FLOW_CANCEL = re.compile(r"^(?:cancel|never ?mind|forget it|stop|don'?t (?:remind|wake|set) me|no(?:,? thanks)?)[.!]?$", re.IGNORECASE)


class ReminderFlow:
    """Asking "When?" for a reminder that has no time yet (#252).

    ``feed`` returns ``(speech, action)`` where action is ``"set"`` (the answer was a time,
    set the reminder), ``"cancel"`` (the user gave up), or ``None`` (not a time — the window
    routes the text as a new sentence and forgets the question).
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.state = "when"

    @property
    def active(self) -> bool:
        return self.state != "done"

    @property
    def caption(self) -> str:
        return "When?"

    def feed(self, text: str) -> tuple[str, str | None]:
        said = text.strip()
        if _FLOW_CANCEL.match(said):
            self.state = "done"
            return "Okay, no reminder.", "cancel"
        if parse_when(said, datetime.now()) is not None:
            self.state = "done"
            return "", "set"
        self.state = "done"
        return "", None


def answers_alarm(text: str) -> bool:
    """While it rings: these words only end it."""
    return _ANSWERS_ALARM.fullmatch(text.replace("\u2019", "'").strip()) is not None


def _time_first(words: list[str], now: datetime) -> tuple[str, str] | None:
    """("friday at ten", "to call mum") from "friday at ten to call mum"."""
    for cut in range(len(words) - 1, 0, -1):
        if words[cut].lower() in ("to", "about", "that") and parse_when(" ".join(words[:cut]), now) is not None:
            return " ".join(words[:cut]), " ".join(words[cut:])
    return None


def _time_last(words: list[str], now: datetime) -> tuple[str, str] | None:
    """("tomorrow at ten", "to call mum") from "to call mum tomorrow at ten"."""
    for cut in range(1, len(words)):
        when = " ".join(words[cut:])
        if _TIME_BEGINS.match(when) and parse_when(when, now) is not None:
            return when, " ".join(words[:cut])
    return None


def parse_request(text: str, now: datetime) -> tuple[str, dict[str, str]] | None:
    """The tool and its arguments when somebody asks for a reminder or an alarm at a time she understands."""
    if (alarm := _ALARM.fullmatch(text)) is not None:
        when = alarm["when"]
        if parse_when(when, now) is None:
            return "ask_when", {"text": ALARM}
        # People get up in the morning, and "tomorrow at six" is about getting up too.
        if (alarm["up"] or _DAY.search(when.lower())) and not _HALF_SAID.search(when):
            morning = f"{when} in the morning"
            when = morning if parse_when(morning, now) is not None else when
        return "set_reminder", {"when": when, "text": ALARM}
    if _ALARM_OFF.fullmatch(text) is not None:
        return "cancel_reminder", {"name": ALARM}
    if _ALARM_LIST.fullmatch(text) is not None:
        return "list_reminders", {}
    if (asked := _ASK.fullmatch(text)) is not None:
        words = asked[1].split()
        if words[0].lower() == "for":
            words = words[1:]
        again = _AGAIN.search(asked[1])  # a reminder rings once: the tool says so, and does not promise "every day"
        found = (again[0], _AGAIN.sub("", asked[1])) if again is not None else _time_first(words, now) or _time_last(words, now)
        if found is None:
            what = re.sub(r"^(?:to|that|about)\s+", "", asked[1].strip(), flags=re.IGNORECASE)
            return "ask_when", {"text": what}
        what = re.sub(r"^(?:to|that|about)\s+", "", found[1].strip(), flags=re.IGNORECASE)
        return ("set_reminder", {"when": found[0].strip(), "text": what}) if what else None
    if _BARE_WAKE.fullmatch(text):
        return "ask_when", {"text": ALARM}
    if _BARE_ALARM_SET.fullmatch(text):
        return "ask_when", {"text": ALARM}
    if _BARE_REMIND.fullmatch(text):
        return "ask_when", {"text": ""}
    return None


@dataclass(frozen=True, slots=True)
class Reminder:
    """One timer or reminder waiting for its moment."""

    id: str
    due: datetime
    text: str
    kind: str = "reminder"
    label: str = ""  # what a timer was called: "pasta"


def new_id(prefix: str) -> str:
    """An id of its own for every entry: two reminders may share a moment (#190)."""
    return f"{prefix}{uuid.uuid4().hex}"


def reminder_phrase(text: str) -> str:
    """What Voxa says when a reminder comes due."""
    return f"Reminder: {text}."


def timer_name(duration: str, label: str = "") -> str:
    """What to call a timer: "pasta timer", or "10 minute timer" when it has no name."""
    if label:
        return f"{label} timer"
    label = duration.replace(" seconds", " second").replace(" minutes", " minute").replace(" hours", " hour").replace(" days", " day")
    return f"{label} timer"


def timer_phrase(duration: str, label: str = "") -> str:
    """What Voxa says when a timer comes due."""
    return f"Your {timer_name(duration, label)} is done."


def focus_phrase(text: str) -> str:
    """What Voxa says when a focus session comes due."""
    if text.strip():
        return f"Your focus time for {text} is over. Well done."
    return "Your focus time is over. Well done."


class ReminderStore:
    """The reminders.json file: survives a restart.

    The window keeps one store for delivering reminders while each voice command opens its
    own, so every change locks the file, reads it again and replaces it in one step (#190).
    A change that cannot be saved raises OSError and leaves the old file as it was.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.Lock()
        self._items: dict[str, Reminder] = {}
        self._unknown: list[object] = []  # entries this version cannot read: written back unchanged
        self._delivered: set[Reminder] = set()  # said out loud, but the file could not be updated
        self._read_error: OSError | None = None
        self._damaged = False
        self._seen: tuple[int, int, int] | None = None
        self._load()

    @property
    def damaged(self) -> bool:
        """True when the file is there but its contents make no sense."""
        return self._damaged

    def _stamp(self) -> tuple[int, int, int] | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def _refresh(self) -> None:
        """Pick up what another store wrote to the same file."""
        if self._stamp() != self._seen:
            self._load()

    def _load(self) -> None:
        self._seen = self._stamp()
        self._items, self._unknown, self._read_error, self._damaged = {}, [], None, False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except OSError as exc:
            log.warning("could not read reminders: %s", exc)
            self._read_error = exc
            return
        except ValueError:
            data = None
        if not isinstance(data, list):
            log.warning("the reminders file is damaged: %s", self.path)
            self._damaged = True
            return
        for entry in data:
            try:
                reminder = Reminder(
                    id=str(entry["id"]),
                    due=datetime.fromisoformat(str(entry["due"])),
                    text=str(entry["text"]),
                    kind=str(entry.get("kind", "reminder")),
                    label=str(entry.get("label", "")),
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                self._unknown.append(entry)
                continue
            if reminder not in self._delivered:
                self._items[reminder.id] = reminder

    def _save(self) -> None:
        data: list[object] = [
            {
                "id": r.id,
                "due": r.due.isoformat(timespec="seconds"),
                "text": r.text,
                "kind": r.kind,
            }
            | ({"label": r.label} if r.label else {})
            for r in self._items.values()
        ]
        temp_path = self.path.with_name(self.path.name + ".tmp")
        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                json.dump(data + self._unknown, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            if self._damaged:
                kept = self.path.with_name(f"{self.path.stem}.damaged-{datetime.now():%Y%m%d-%H%M%S-%f}.json")
                os.replace(self.path, kept)
                log.warning("kept the damaged reminders file as %s", kept)
            os.replace(temp_path, self.path)
        except OSError:
            temp_path.unlink(missing_ok=True)
            raise
        self._damaged = False
        self._seen = self._stamp()

    @contextmanager
    def _change(self) -> Iterator[None]:
        """Read, change and save as one step, across every store on this file."""
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.with_name(self.path.name + ".lock").open("a") as lock_file:
                    fcntl.flock(lock_file, fcntl.LOCK_EX)
                    self._load()
                    if self._read_error is not None:
                        raise self._read_error
                    before = dict(self._items)
                    try:
                        yield
                        if self._items != before:
                            self._save()
                    except OSError:
                        self._items = before
                        raise
            except OSError as exc:
                log.warning("could not write reminders: %s", exc)
                raise

    def add(self, reminder: Reminder) -> None:
        with self._change():
            self._items[reminder.id] = reminder

    def remove(self, reminder_id: str) -> bool:
        with self._change():
            return self._items.pop(reminder_id, None) is not None

    def due(self, now: datetime) -> list[Reminder]:
        """Reminders whose time has come; they are removed from the store."""

        def ready() -> list[Reminder]:
            return sorted((r for r in self._items.values() if r.due <= now), key=lambda r: r.due)

        with self._lock:
            self._refresh()
            waiting = ready()
        if not waiting:
            return []
        try:
            with self._change():
                waiting = ready()
                for r in waiting:
                    del self._items[r.id]
        except OSError:
            # Still say them, once: a full disk must not silence a reminder or repeat it every second.
            with self._lock:
                self._delivered.update(waiting)
                for r in waiting:
                    self._items.pop(r.id, None)
        return waiting

    def upcoming(self) -> list[Reminder]:
        with self._lock:
            self._refresh()
            return sorted(self._items.values(), key=lambda r: r.due)
