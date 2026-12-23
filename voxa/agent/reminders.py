"""Timers and reminders: pure Python, no GTK, no host access.

A reminder is a small record (id, due, text, kind) kept in a JSON file next to
the action log, so it survives a restart. ``parse_when`` turns the spoken
phrasings ("in 10 minutes", "at 3pm", "tomorrow at 9") into datetimes.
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
from datetime import datetime, time, timedelta
from pathlib import Path

from voxa.agent.actionlog import default_path as action_default_path

log = logging.getLogger(__name__)

__all__ = ["Reminder", "ReminderStore", "default_path", "focus_phrase", "new_id", "parse_when", "reminder_phrase", "timer_phrase"]


def default_path() -> Path:
    """Where reminders.json lives: next to the action log."""
    return action_default_path().parent / "reminders.json"


_IN_DURATION = re.compile(r"^in\s+(.+)$", re.IGNORECASE)
_BARE_DURATION = re.compile(
    r"(?:(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s*"
    r"(?:minutes?|hours?|days?)(?:\s*(?:and|,)?\s*)?)+",
    re.IGNORECASE,
)
_AT_TIME = re.compile(r"^(?:(tomorrow|tonight)\s+)?at\s+(.+)$", re.IGNORECASE)
_UNIT = re.compile(r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s*(minutes?|hours?|days?)", re.IGNORECASE)
_NUM = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
}
_CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$")


def _duration_seconds(text: str) -> int | None:
    """Seconds for "10 minutes", "an hour", "2 hours and 15 minutes"; None if junk."""
    total = 0
    found = False
    for match in _UNIT.finditer(text):
        raw, unit = match.group(1).lower(), match.group(2).lower()
        count = int(raw) if raw.isdigit() else _NUM.get(raw)
        if count is None:
            return None
        if unit.startswith("min"):
            total += count * 60
        elif unit.startswith("hour"):
            total += count * 3600
        else:
            total += count * 86400
        found = True
    return total if found else None


def parse_when(text: str, now: datetime) -> datetime | None:
    """Turn a spoken when-phrase into a datetime, or None when it is not one."""
    s = text.strip().strip(".!?,;").lower()
    if not s:
        return None

    duration = _IN_DURATION.match(s)
    if duration:
        seconds = _duration_seconds(duration.group(1))
        if seconds is None:
            return None
        return now + timedelta(seconds=seconds)
    # The router hands over "two hours" with the "in" already taken off.
    if _BARE_DURATION.fullmatch(s):
        seconds = _duration_seconds(s)
        if seconds:
            return now + timedelta(seconds=seconds)

    at_match = _AT_TIME.match(s)
    if at_match:
        dayword, clock_text = at_match.group(1), at_match.group(2)
    else:
        dayword = None
        clock_text = s  # a bare "3pm" also counts
    clock = _CLOCK.match(clock_text)
    if not clock:
        return None
    hour = int(clock.group(1))
    minute = int(clock.group(2) or 0)
    ampm = (clock.group(3) or "").lower()
    if minute > 59 or hour > 23:
        return None
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    elif dayword == "tonight" and hour <= 12:
        hour += 12

    if dayword == "tomorrow":
        base = now + timedelta(days=1)
        return datetime.combine(base.date(), time(hour, minute))
    target = datetime.combine(now.date(), time(hour, minute))
    while target <= now:
        target += timedelta(days=1)
    return target


@dataclass(frozen=True, slots=True)
class Reminder:
    """One timer or reminder waiting for its moment."""

    id: str
    due: datetime
    text: str
    kind: str = "reminder"


def new_id(prefix: str) -> str:
    """An id of its own for every entry: two reminders may share a moment (#190)."""
    return f"{prefix}{uuid.uuid4().hex}"


def reminder_phrase(text: str) -> str:
    """What Voxa says when a reminder comes due."""
    return f"Reminder: {text}."


def timer_phrase(duration: str) -> str:
    """What Voxa says when a timer set for ``duration`` comes due."""
    label = duration.replace(" minutes", " minute").replace(" hours", " hour").replace(" days", " day")
    return f"Your {label} timer is done."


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
