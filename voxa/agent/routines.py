"""Routines: one phrase runs several commands, and a schedule can run them too. Pure Python, no GTK, no host.

A routine is a small record (name, phrases, steps, and optionally a weekday and a time) kept
in ``routines.json`` next to the action log, so it survives a restart. Each step is a spoken
command string that goes through the normal router/planner, so anything Voxa can do can be a
step. ``parse_create`` turns the spoken phrasings ("when I say <phrase>, <step> and <step>"
and "create a routine called <name> that <step> and <step>") into a routine; ``match`` finds
a routine from a phrase or its name. ``parse_schedule`` and ``parse_unschedule`` set and clear
its schedule ("put the movie time routine on thursday at 4pm"), and ``RoutineRuns`` picks the routine
whose weekday and time say now; the window runs those through the same path a spoken trigger
uses, so the steps run in order and are logged like any other command.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

from voxa.agent.actionlog import default_path as action_default_path
from voxa.agent.calendar_local import parse_time
from voxa.agent.dates import WEEKDAY_NAMES, WEEKDAYS
from voxa.agent.hearing import normalize
from voxa.agent.planner import COMMAND_VERBS

log = logging.getLogger(__name__)

__all__ = ["Due", "Routine", "RoutineRuns", "RoutineStore", "create_reply", "default_path", "delete_reply", "list_reply", "missed_reply", "parse_create", "parse_delete", "parse_list", "parse_schedule", "parse_unschedule", "schedule_reply", "schedule_text", "uncertain_reply", "unschedule_reply"]


def default_path() -> Path:
    """Where routines.json lives: next to the action log."""
    return action_default_path().parent / "routines.json"


@dataclass(frozen=True, slots=True)
class Routine:
    """One routine: a name, the phrases that trigger it, its steps, and an optional schedule."""

    name: str
    phrases: tuple[str, ...]
    steps: tuple[str, ...]
    # ``weekday`` is 0 = Monday .. 6 = Sunday, None when the routine is not on a schedule;
    # ``at`` is (hour, minute), None for "that weekday, any time".
    weekday: int | None = None
    at: tuple[int, int] | None = None


def _starts_with_verb(text: str) -> bool:
    """True when the text begins with a known command verb."""
    first = re.match(r"[a-z]+", text.strip().casefold())
    return first is not None and first.group(0) in COMMAND_VERBS


def _split_ambiguous(part: str) -> list[str]:
    """Split one stretch of text on ", " and " and " only when both sides are commands."""
    segments = [part]
    for sep in (", ", " and "):
        nxt: list[str] = []
        for seg in segments:
            pieces = seg.split(sep)
            if len(pieces) >= 2 and all(_starts_with_verb(p) for p in pieces):
                nxt.extend(pieces)
            else:
                nxt.append(seg)
        segments = nxt
    return segments


def split_steps(text: str) -> list[str]:
    """Split a run of spoken steps on the strong separators, then the ambiguous ones."""
    parts = re.split(r"\s+and then\s+|\s+then\s+|,\s+and\s+", text)
    out: list[str] = []
    for part in parts:
        out.extend(_split_ambiguous(part))
    return [p.strip().strip(".!?,;") for p in out if p.strip()]


_WHEN = re.compile(r"^when\s+i\s+say\s+(.+?),\s*(.+)$", re.IGNORECASE | re.DOTALL)
_CALLED = re.compile(r"^create a routine called (.+?) that (.+)$", re.IGNORECASE | re.DOTALL)
_LIST = re.compile(r"^(?:list|show)(?:\s+(?:my|the|all))? routines?$", re.IGNORECASE)
_DELETE = re.compile(r"^(?:delete|remove|forget) (?:the |a )?(.+?) routine$", re.IGNORECASE)
_TRIGGER_PREFIX = re.compile(r"^(?:run|start|do|it's|time for)\s+", re.IGNORECASE)


def parse_create(text: str) -> tuple[str, list[str]] | None:
    """Turn a spoken "make a routine" into (name, steps), or None when it is not one."""
    s = normalize(text).strip()
    match = _WHEN.match(s) or _CALLED.match(s)
    if not match:
        return None
    name = match.group(1).strip().strip(".!?,;")
    steps = split_steps(match.group(2))
    if not name or not steps:
        return None
    return name, steps


def parse_list(text: str) -> bool:
    """True for "list my routines" / "show routines"."""
    return bool(_LIST.match(normalize(text).strip()))


def parse_delete(text: str) -> str | None:
    """The routine name in "delete the <name> routine", or None when it is not one."""
    match = _DELETE.match(normalize(text).strip())
    return match.group(1).strip() if match else None


_WEEKDAY_WORD = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
# The when-part both forms end with: a weekday word, then an optional spoken time.
_WHEN_PART = rf"(?P<when>(?P<day>{_WEEKDAY_WORD})(?:\s+at\s+(?P<time>.+?))?)\s*[.!?,;]*$"
# "schedule/put the <name> routine for|on|at|every <weekday> at <time>", and the same without
# the word "routine"; the weekday words and the spoken hours come from calendar_local.
_SCHEDULE_ROUTINE = re.compile(
    rf"^(?:schedule|reschedule|put|set)\s+(?:the |my |a |this )?(?P<name>.+?)\s+routine\s+(?:for|on|at|to|every)\s+{_WHEN_PART}",
    re.IGNORECASE,
)
_SCHEDULE_BARE = re.compile(
    rf"^(?:schedule|reschedule)\s+(?:the |my |a |this )?(?P<name>.+?)\s+(?:for|on|at|to|every)\s+{_WHEN_PART}",
    re.IGNORECASE,
)
# The issue's own line: "every friday at five, send me my weekly spending".
_EVERY_ROUTINE = re.compile(
    rf"^every\s+(?P<day>{_WEEKDAY_WORD})(?:\s+at\s+(?P<time>[^,.]+))?\s*[,.]\s*(?P<name>.+)$",
    re.IGNORECASE,
)
# "stop the <name> routine running ..." only counts when it says running; plain "stop the
# <name> routine" is not a scheduling phrase.
_UNSCHEDULE_STOP = re.compile(
    r"^(?:stop|cancel|clear)\s+(?:the |my |a |this )?(?P<name>.+?)\s+routine\s+running\b.*$",
    re.IGNORECASE,
)
_UNSCHEDULE_WORD = re.compile(
    r"^unschedule\s+(?:the |my |a |this )?(?P<name>.+?)(?:\s+routine)?\s*[.!?,;]*$",
    re.IGNORECASE,
)


def _when_pair(day: str, time_text: str | None) -> tuple[int, int | None] | None:
    """(weekday, (hour, minute) or None) from a weekday word and an optional spoken time.

    A weekday with no time means "that weekday, any time"; an unparsable time is not a schedule.
    """
    weekday = WEEKDAYS.get(day.lower())
    if weekday is None:
        return None
    if not (time_text or "").strip():
        return (weekday, None)
    at = parse_time(time_text)
    return (weekday, at) if at is not None else None


def parse_schedule(text: str) -> tuple[str, int | None, tuple[int, int] | None] | None:
    """(routine name, weekday, (hour, minute)) from a spoken schedule, or None when it is not one.

    Covers "schedule the movie time routine for friday at seven", "put the morning routine on
    thursday at 4pm" and the issue's own "every friday at five, send me my weekly spending". HH:MM,
    a bare hour and spoken hours ("five", "noon", "midnight") all work; a weekday with no time
    means that weekday, any time, which comes back as None for the time.
    """
    s = normalize(text).strip()
    for pattern in (_SCHEDULE_ROUTINE, _SCHEDULE_BARE, _EVERY_ROUTINE):
        match = pattern.match(s)
        if match is None:
            continue
        name = (match.group("name") or "").strip().strip(".!?,;")
        when = _when_pair(match.group("day"), match.group("time"))
        if not name or when is None:
            continue
        return name, when[0], when[1]
    return None


def parse_unschedule(text: str) -> str | None:
    """The routine name in "unschedule the <name> routine" or "stop the <name> routine running every friday"."""
    s = normalize(text).strip()
    for pattern in (_UNSCHEDULE_STOP, _UNSCHEDULE_WORD):
        match = pattern.match(s)
        if match is None:
            continue
        name = (match.group("name") or "").strip().strip(".!?,;")
        if name:
            return name
    return None


def create_reply(name: str, steps: list[str]) -> str:
    """The spoken confirmation after creating a routine."""
    joined = ", then ".join(steps)
    return f"Okay. When you say \u201c{name}\u201c I'll {joined}."


def list_reply(items: list, notes: dict[str, str] | None = None) -> str:
    """The spoken reply to "list my routines"; each item is a Routine or a plain name.

    A routine on a schedule says so: "movie time \u2014 every friday 17:00". ``notes`` adds what
    went wrong last time, by routine name.
    """
    if not items:
        return "No routines yet."
    return "Routines: " + ", ".join(_spoken_item(item) + (notes or {}).get(_name(item), "") for item in items)


def _name(item) -> str:
    return getattr(item, "name", None) or str(item)


def _spoken_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def missed_reply(missed: list[Due]) -> str:
    """What to say about routines whose time passed while Voxa was off or the computer slept."""
    if len(missed) == 1:
        routine = missed[0].routine
        when = schedule_text(routine).removeprefix("every ")
        return (
            f"The {routine.name} routine was due on {when}, but I was off or the computer was asleep. "
            f"Say \u201c{routine.name}\u201d to run it now."
        )
    names = _spoken_names([due.routine.name for due in missed])
    return f"I was off or the computer was asleep when these routines were due: {names}. Say a name to run it now."


def uncertain_reply(names: list[str]) -> str:
    """What to say after a restart in the middle of a scheduled routine."""
    return f"I was cut off while running {_spoken_names(names)}, so some steps may not have run."


def _spoken_item(item) -> str:
    """One entry of the routine list: the name, plus its schedule when it has one."""
    name = getattr(item, "name", None)
    if name is None:
        return str(item)
    when = schedule_text(item)
    return f"{name} \u2014 {when}" if when else name


def schedule_text(routine: Routine) -> str:
    """A routine's schedule as words: "every friday 17:00", "every friday" for a weekday with
    no time, "" when the routine has no schedule."""
    if routine.weekday is None:
        return ""
    when = f"every {WEEKDAY_NAMES[routine.weekday].lower()}"
    if routine.at is not None:
        when += f" {routine.at[0]:02d}:{routine.at[1]:02d}"
    return when


def schedule_reply(name: str, weekday: int | None, at: tuple[int, int] | None) -> str:
    """The spoken confirmation after scheduling a routine; no weekday means nothing was scheduled."""
    if weekday is None:
        return unschedule_reply(name, False)
    when = f"every {WEEKDAY_NAMES[weekday].lower()}"
    if at is not None:
        when += f" at {at[0]:02d}:{at[1]:02d}"
    return f"Scheduled the {name} routine for {when}."


def unschedule_reply(name: str, ok: bool) -> str:
    """The spoken reply to "unschedule the <name> routine"."""
    return f"Stopped the {name} routine from running on its schedule." if ok else f"The {name} routine has no schedule."


def _read_weekday(value: object) -> int | None:
    """A stored weekday (0 = Monday .. 6 = Sunday), or None when it is absent or out of range."""
    return value if isinstance(value, int) and 0 <= value <= 6 else None


def _read_at(value: object) -> tuple[int, int] | None:
    """(hour, minute) from a stored schedule, or None when it is absent or out of range."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    hour, minute = value
    if not isinstance(hour, int) or not isinstance(minute, int):
        return None
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    return (hour, minute)


_DUE_WINDOW_MINUTES = 1  # the window's clock ticks every 5 s; a minute of drift still counts


def delete_reply(name: str, ok: bool) -> str:
    """The spoken reply to "delete the <name> routine"."""
    return f"Deleted the {name} routine." if ok else f"There is no {name} routine."


def _replace_json(path: Path, data: object) -> None:
    """Write the whole file beside the old one, then swap: a crash or full disk leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class Due:
    """One routine at one intended moment: "2026-12-25 17:00", or "2026-12-25" for any time that day."""

    routine: Routine
    occurrence: str


def _last_occurrence(routine: Routine, now: datetime) -> datetime:
    """The latest moment, not after now, at which this routine was meant to run."""
    day: date = now.date() - timedelta(days=(now.weekday() - (routine.weekday or 0)) % 7)
    moment = datetime.combine(day, time(*(routine.at or (0, 0))))
    return moment if moment <= now else moment - timedelta(days=7)


class RoutineRuns:
    """What the clock already started, kept in routine-runs.json (#194).

    Each scheduled moment is claimed on disk before its first step, so a restart inside the same
    minute, or on the same day for a routine without a time, cannot run it twice. A moment that
    passed while Voxa was off is reported once and never replayed by itself.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._waiting: set[Due] = set()  # due while another routine was running: started when that one ends
        self._runs: dict[str, dict[str, str]] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            for name, entry in data.items():
                if isinstance(entry, dict):
                    self._runs[name] = {str(key): str(value) for key, value in entry.items()}

    def _save(self) -> None:
        try:
            _replace_json(self.path, self._runs)
        except OSError as exc:
            log.warning("could not write the routine runs: %s", exc)  # still remembered until a restart

    def cut_off(self) -> list[str]:
        """Routines that were in the middle of a run when Voxa last ended; each is named once."""
        names = [name for name, entry in self._runs.items() if entry.get("state") == "running"]
        for name in names:
            self._runs[name]["state"] = "cut off"
        if names:
            self._save()
        return names

    def check(self, routines: list[Routine], now: datetime, busy: bool) -> tuple[Due | None, list[Due]]:
        """(the routine to start now, the ones that were missed); both are claimed before returning."""
        scheduled = [routine for routine in routines if routine.weekday is not None]
        changed = self._forget_old_schedules(scheduled, now)
        ready: list[Due] = []
        missed: list[Due] = []
        for routine in scheduled:
            entry = self._runs[routine.name]
            moment = _last_occurrence(routine, now)
            due = Due(routine, moment.strftime("%Y-%m-%d %H:%M" if routine.at else "%Y-%m-%d"))
            claimed = entry.get("occurrence", "")
            if claimed >= due.occurrence and claimed <= f"{now + timedelta(days=1):%Y-%m-%d %H:%M}":
                continue  # done already; a claim from the far future is a clock that was wrong
            if routine.at is None:
                in_time = moment.date() == now.date()
            else:
                in_time = now - moment < timedelta(minutes=_DUE_WINDOW_MINUTES + 1)
            if in_time or due in self._waiting:
                ready.append(due)
            elif moment.isoformat() > entry["since"]:
                missed.append(due)
                self._runs[routine.name] = entry | {"occurrence": due.occurrence, "state": "missed"}
                changed = True
        start = None
        if busy:
            self._waiting.update(ready)
        elif ready:
            start = min(ready, key=lambda due: (due.occurrence, due.routine.name))
            self._waiting.update(ready)
            self._waiting.discard(start)
            name = start.routine.name
            self._runs[name] = self._runs[name] | {"occurrence": start.occurrence, "state": "running"}
            changed = True
        if changed:
            self._save()
        return start, missed

    def _forget_old_schedules(self, scheduled: list[Routine], now: datetime) -> bool:
        before = {name: entry.get("schedule") for name, entry in self._runs.items()}
        wanted = {routine.name: schedule_text(routine) for routine in scheduled}
        if before == wanted and all("since" in entry for entry in self._runs.values()):
            return False
        for name in set(before) - set(wanted):
            del self._runs[name]
        for name, schedule in wanted.items():
            if before.get(name) != schedule or "since" not in self._runs[name]:
                self._runs[name] = {"schedule": schedule, "since": now.isoformat(timespec="seconds")}
        self._waiting = {due for due in self._waiting if wanted.get(due.routine.name) == schedule_text(due.routine)}
        return True

    def finished(self, name: str, state: str) -> None:
        """How the scheduled run ended: "done", "failed" or "stopped"."""
        if name in self._runs:
            self._runs[name]["state"] = state
            self._save()

    def notes(self) -> dict[str, str]:
        """For the spoken list: what went wrong the last time, by routine name."""
        words = {
            "missed": " (missed last time)",
            "cut off": " (cut off last time)",
            "failed": " (some steps failed last time)",
            "stopped": " (stopped last time)",
        }
        return {name: words[entry["state"]] for name, entry in self._runs.items() if entry.get("state") in words}


class RoutineStore:
    """The routines.json file: survives a restart, never raises on save.

    A file written before routines had schedules (name, phrases and steps only) still loads: the
    missing keys come back as "not on a schedule".
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.Lock()
        self._items: dict[str, Routine] = {}
        self._load()

    def _load(self) -> None:
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(data, list):
            return
        for entry in data:
            try:
                self._items[str(entry["name"])] = Routine(
                    name=str(entry["name"]),
                    phrases=tuple(str(p) for p in entry.get("phrases", [])),
                    steps=tuple(str(s) for s in entry.get("steps", [])),
                    weekday=_read_weekday(entry.get("weekday")),
                    at=_read_at(entry.get("at")),
                )
            except (KeyError, TypeError):
                continue

    def _save(self) -> None:
        data = [
            {
                "name": r.name,
                "phrases": list(r.phrases),
                "steps": list(r.steps),
                "weekday": r.weekday,
                "at": list(r.at) if r.at is not None else None,
            }
            for r in self._items.values()
        ]
        try:
            _replace_json(self.path, data)
        except OSError as exc:
            log.warning("could not write routines: %s", exc)

    def add(self, routine: Routine) -> None:
        with self._lock:
            self._items[routine.name] = routine
            self._save()

    def remove(self, name: str) -> bool:
        with self._lock:
            if name not in self._items:
                return False
            del self._items[name]
            self._save()
            return True

    def all(self) -> list[Routine]:
        with self._lock:
            return list(self._items.values())

    def find(self, text: str) -> Routine | None:
        """The routine a schedule phrasing points at.

        Exact name or phrase first (``match``), then the most specific routine whose name the
        text contains, so "send me my weekly spending" finds a routine called "weekly spending".
        """
        exact = self.match(text)
        if exact is not None:
            return exact
        s = normalize(text).strip().lower()
        if not s:
            return None
        best: Routine | None = None
        best_len = 0
        for routine in self.all():
            for candidate in (routine.name.lower(), *(p.lower() for p in routine.phrases)):
                if candidate and (candidate in s or s in candidate) and len(candidate) > best_len:
                    best, best_len = routine, len(candidate)
        return best

    def set_schedule(self, name: str, weekday: int | None, at: tuple[int, int] | None) -> bool:
        """Put the named routine on that schedule; False when there is no such routine."""
        with self._lock:
            routine = self._items.get(name)
            if routine is None:
                return False
            self._items[name] = replace(routine, weekday=weekday, at=at)
            self._save()
            return True

    def clear_schedule(self, name: str) -> bool:
        """Take the named routine off its schedule; False when it has none to clear."""
        with self._lock:
            routine = self._items.get(name)
            if routine is None or routine.weekday is None:
                return False
            self._items[name] = replace(routine, weekday=None, at=None)
            self._save()
            return True

    def match(self, text: str) -> Routine | None:
        """The routine whose name or phrase the text says, optionally after run/start/do."""
        s = normalize(text).strip().lower()
        if not s:
            return None
        stripped = _TRIGGER_PREFIX.sub("", s).strip()
        with self._lock:
            for routine in self._items.values():
                candidates = {routine.name.lower(), *(p.lower() for p in routine.phrases)}
                if s in candidates or stripped in candidates:
                    return routine
        return None
