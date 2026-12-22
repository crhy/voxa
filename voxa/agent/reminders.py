"""Timers and reminders: pure Python, no GTK, no host access.

A reminder is a small record (id, due, text, kind) kept in a JSON file next to
the action log, so it survives a restart. ``parse_when`` turns the spoken
phrasings ("in 10 minutes", "at 3pm", "tomorrow at 9") into datetimes.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from voxa.agent.actionlog import default_path as action_default_path

log = logging.getLogger(__name__)

__all__ = [
    "Reminder",
    "ReminderSaveError",
    "ReminderStore",
    "default_path",
    "focus_phrase",
    "new_reminder_id",
    "parse_when",
    "reminder_phrase",
    "timer_phrase",
]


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


def new_reminder_id(prefix: str, due: datetime) -> str:
    """An id of its own for every reminder, also for two that come due in the same second."""
    return f"{prefix}{int(due.timestamp())}-{uuid.uuid4().hex[:8]}"


class ReminderSaveError(OSError):
    """The change could not be saved, so it did not happen: the file and the store are as before."""


class ReminderStore:
    """The reminders.json file: survives a restart and is shared by several stores.

    Issue #190: every change reads, edits and saves the file under one lock that other stores
    (and other Voxa processes) respect, and the new file replaces the old one in one step. A
    change that cannot be saved raises :class:`ReminderSaveError`, so nobody is told that a
    reminder is set when it would be gone after a restart. Nothing in the file is thrown away
    because this version cannot read it: a damaged file is moved aside and a single entry that
    makes no sense is written back as it was.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.Lock()
        self._items: dict[str, Reminder] = {}
        self._unread: list[object] = []
        self._delivered: set[str] = set()
        self._seen: tuple[int, int, int] | None = None
        self._load_error: OSError | None = None
        with self._lock:
            self._refresh()

    def _signature(self) -> tuple[int, int, int] | None:
        """What changes when another store saves: each save is a new file."""
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def _refresh(self) -> None:
        """Pick up what another store wrote to the same file.

        The window keeps one store for delivering reminders while each voice command opens
        its own to add or cancel one; without this the window never saw a new reminder and
        nothing was said when it came due.
        """
        signature = self._signature()
        if signature != self._seen or self._load_error is not None:
            self._load()
            self._seen = signature

    def _load(self) -> None:
        earlier, self._load_error = self._load_error, None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("not a list")
        except FileNotFoundError:
            self._items, self._unread = {}, []
            return
        except ValueError as exc:
            self._items, self._unread = {}, []
            self._set_aside(exc, earlier)
            return
        except OSError as exc:
            self._load_error = exc  # not readable now: keep what is known, and save nothing over it
            if str(exc) != str(earlier):  # the window asks every second
                log.warning("could not read reminders: %s", exc)
            return
        self._items, self._unread = {}, []
        for entry in data:
            try:
                item = Reminder(
                    id=str(entry["id"]),
                    due=datetime.fromisoformat(str(entry["due"])),
                    text=str(entry["text"]),
                    kind=str(entry.get("kind", "reminder")),
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                self._unread.append(entry)
                continue
            self._items[item.id] = item

    def _set_aside(self, reason: Exception, earlier: OSError | None) -> None:
        """Keep a file that is not a reminder list, under another name, for recovery."""
        kept = self.path.with_name(f"{self.path.name}.damaged-{datetime.now():%Y%m%d-%H%M%S-%f}")
        try:
            os.replace(self.path, kept)
        except OSError as exc:
            self._load_error = exc
            if earlier is None:
                log.error("the reminders file is damaged (%s) and could not be set aside: %s", reason, exc)
        else:
            log.error("the reminders file was damaged (%s); it is kept as %s", reason, kept)

    def _save(self) -> None:
        data = [
            {
                "id": r.id,
                "due": r.due.isoformat(timespec="seconds"),
                "text": r.text,
                "kind": r.kind,
            }
            for r in self._items.values()
        ]
        handle, name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                json.dump([*data, *self._unread], out, ensure_ascii=False)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._seen = self._signature()

    @contextlib.contextmanager
    def _changing(self) -> Iterator[None]:
        """Read, change and save as one step no other store can come between."""
        with self._lock:
            before = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.with_name(f"{self.path.name}.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)  # released when the file closes
                    self._refresh()
                    if self._load_error is not None:
                        raise self._load_error
                    before = dict(self._items)
                    yield
                    if self._items != before:
                        self._save()
            except OSError as exc:
                if before is not None:
                    self._items = before
                log.warning("could not save reminders: %s", exc)
                raise ReminderSaveError(str(exc)) from exc

    def add(self, reminder: Reminder, *, instead_of: Callable[[Reminder], bool] | None = None) -> None:
        """Save ``reminder``, in one step with dropping the ones ``instead_of`` picks."""
        with self._changing():
            if instead_of is not None:
                self._items = {key: r for key, r in self._items.items() if not instead_of(r)}
            self._items[reminder.id] = reminder

    def remove(self, reminder_id: str) -> bool:
        return self.remove_where(lambda r: r.id == reminder_id) > 0

    def remove_where(self, picked: Callable[[Reminder], bool]) -> int:
        """Drop every reminder ``picked`` says yes to; how many there were."""
        with self._changing():
            kept = {key: r for key, r in self._items.items() if not picked(r)}
            count = len(self._items) - len(kept)
            self._items = kept
        return count

    def due(self, now: datetime) -> list[Reminder]:
        """Reminders whose time has come; they are removed from the store.

        Never raises: when the removal cannot be saved the reminder is still delivered, once.
        """
        with self._lock:
            self._refresh()
            if not any(r.due <= now and r.id not in self._delivered for r in self._items.values()):
                return []
        ready: list[Reminder] = []
        try:
            with self._changing():
                ready = [r for r in self._items.values() if r.due <= now]
                for r in ready:
                    del self._items[r.id]
        except ReminderSaveError:
            ready = ready or [r for r in self._items.values() if r.due <= now]
        fresh = sorted((r for r in ready if r.id not in self._delivered), key=lambda r: r.due)
        self._delivered.update(r.id for r in fresh)
        return fresh

    def upcoming(self) -> list[Reminder]:
        with self._lock:
            self._refresh()
            return sorted(self._items.values(), key=lambda r: r.due)
