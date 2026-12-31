"""Commands answer from the sandbox itself: no outside program per command (#226).

Each replaced command is checked two ways: the sentences that reach it (and their spoken
answer), and a count of every program subprocess starts. A test fails the moment the old
host program comes back.
"""

from __future__ import annotations

import subprocess
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from voxa.agent.dates import FILE_NAME as DATES_FILE
from voxa.agent.intents import route_spoken
from voxa.agent.lists import FILE_NAME as LISTS_FILE
from voxa.agent.notes import FILE_NAME as NOTES_FILE
from voxa.agent.sysinfo import parse_meminfo, spoken_date, spoken_disk, spoken_memory, spoken_time
from voxa.agent.tools import dates as dates_mod
from voxa.agent.tools import default_registry, filemanage, readfile, system
from voxa.agent.tools import notes as notes_mod

_GIGA = 1024**3

_CLOCK_TOOLS = {"tell_time", "tell_date", "memory_free", "disk_space", "read_notes", "take_note", "list_add", "list_read", "list_done", "read_text_file", "date_remember", "date_when"}


def _launches(monkeypatch) -> list[list[str]]:
    """Every argv subprocess.Popen starts while the test runs; subprocess.run goes through Popen too."""
    seen: list[list[str]] = []
    real_popen = subprocess.Popen

    def popen(argv, *args, **kwargs):
        seen.append(list(argv))
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    return seen


class _FixedClock(datetime):
    @classmethod
    def now(cls) -> datetime:
        return datetime(2026, 12, 28, 9, 5)


class _FixedDate(date):
    @classmethod
    def today(cls) -> date:
        return date(2026, 12, 28)


def _handler(tool: str):
    return default_registry().get(tool).handler


@pytest.mark.parametrize(("said", "tool"), [
    # The issue's commands stay routed; their programs (gio launch, wmctrl) keep running, so they remain host programs.
    ("open Firefox", "open_app"), ("close Firefox", "close_app"), ("switch to Firefox", "switch_to"),
])
def test_the_issue_sentences_still_route(said, tool) -> None:
    calls = route_spoken(said)
    assert calls and calls[0] is not None and calls[0].tool == tool


@pytest.mark.parametrize("said", [
    "what time is it", "what's the time", "what is the time", "what time is it now",
    "what time is it right now", "do you have the time", "tell me the time",
    "what's the date", "what is the date", "what's today's date", "what is today's date",
    "what's the date today", "what day is it", "what day is it today", "what's today",
    "what is today", "what day of the week is it",
])
def test_time_and_date_come_from_the_clock(monkeypatch, said) -> None:
    calls = route_spoken(said)
    assert calls and calls[0] is not None
    tool = calls[0].tool
    assert tool in ("tell_time", "tell_date")
    monkeypatch.setattr(system, "datetime", _FixedClock)
    seen = _launches(monkeypatch)
    result = _handler(tool)(calls[0].args)
    assert seen == [], f"{said} started outside programs: {seen}"
    if tool == "tell_time":
        assert result.speech == spoken_time(9, 5)
    else:
        assert result.speech == spoken_date("Monday", 28, "December", 2026)


@pytest.mark.parametrize("said", [
    "how much memory is free", "how much memory is left", "how much memory is available",
    "how much memory do I have", "how much memory do I have free", "how much ram is free",
    "how much ram is left", "how much ram is available", "how much ram do I have", "how much ram do I have free",
])
def test_memory_comes_from_proc(monkeypatch, said) -> None:
    calls = route_spoken(said)
    assert calls and calls[0] is not None and calls[0].tool == "memory_free"
    seen = _launches(monkeypatch)
    result = _handler("memory_free")({})
    assert seen == [], f"{said} started outside programs: {seen}"
    available, total = parse_meminfo(open("/proc/meminfo", encoding="utf-8").read())
    assert result.speech == spoken_memory(available, total)


@pytest.mark.parametrize("said", [
    "how much space do I have", "how much disk space is left", "how much space is left on my computer",
    "how much drive space do I have", "how much storage space is free",
])
def test_disk_space_comes_from_the_sandbox(monkeypatch, said) -> None:
    calls = route_spoken(said)
    assert calls and calls[0] is not None and calls[0].tool == "disk_space"
    monkeypatch.setattr(system, "_home", lambda: "/home/me")
    monkeypatch.setattr(system.shutil, "disk_usage", lambda path: SimpleNamespace(free=120 * _GIGA, total=500 * _GIGA))
    seen = _launches(monkeypatch)
    result = _handler("disk_space")({})
    assert seen == [], f"{said} started outside programs: {seen}"
    assert result.speech == spoken_disk(120 * _GIGA, 500 * _GIGA)


def test_health_and_cpu_keep_only_what_the_sandbox_cannot_see(monkeypatch) -> None:
    # sensors and the GPU tool stay host programs: the sandbox has no sensor chips config
    # and picks its card the host way. The numbers themselves come from /proc directly.
    seen = _launches(monkeypatch)
    cpu = _handler("cpu_status")({})
    assert cpu.ok
    assert [command[0] for command in seen] == ["sensors"]
    seen.clear()
    health = _handler("system_health")({})
    assert health.ok
    assert not any(command[0] in {"cat", "df", "sh", "nproc", "date"} for command in seen)


@pytest.fixture
def docs(monkeypatch, tmp_path):
    monkeypatch.setattr(notes_mod, "datetime", _FixedClock)
    monkeypatch.setattr(dates_mod, "date", _FixedDate)
    monkeypatch.setattr(filemanage, "_folder", lambda spoken: str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DOCUMENTS_DIR", str(tmp_path))
    (tmp_path / NOTES_FILE).write_text("# My Notes\n\n- 2026-12-12 11:43 — Buy milk.\n", encoding="utf-8")
    (tmp_path / LISTS_FILE).write_text("## Shopping\n- [ ] Milk\n", encoding="utf-8")
    (tmp_path / DATES_FILE).write_text("- 2026-12-25 | deadline | Pay the rent\n", encoding="utf-8")
    return tmp_path


def test_notes_lists_and_dates_need_no_outside_program(monkeypatch, docs) -> None:
    seen = _launches(monkeypatch)
    noted = _handler("take_note")({"text": "call the vet"})
    assert noted.ok and noted.speech == "I made a note: call the vet."
    read = _handler("read_notes")({})
    assert read.speech == "You have 2 notes. The latest are: Call the vet. Buy milk."
    deleted = _handler("delete_last_note")({})
    assert deleted.speech == "Deleted the note: Call the vet."
    assert (docs / NOTES_FILE).read_text(encoding="utf-8") == "# My Notes\n\n- 2026-12-12 11:43 — Buy milk.\n"

    added = _handler("list_add")({"item": "eggs", "list": "shopping"})
    assert added.ok and added.speech == "I added Eggs to your shopping list."
    assert (docs / LISTS_FILE).read_text(encoding="utf-8") == "## Shopping\n- [ ] Milk\n- [ ] Eggs\n"
    listed = _handler("list_read")({"list": "shopping"})
    assert listed.speech == "You have 2 things on your shopping list: Milk and Eggs."
    done = _handler("list_done")({"item": "milk", "list": "shopping"})
    assert done.ok and done.speech == "Done: Milk."

    when = _handler("date_when")({"name": "pay the rent"})
    assert when.ok
    remembered = _handler("date_remember")({"kind": "deadline", "name": "file taxes", "when": "15 january"})
    assert remembered.ok
    assert (docs / DATES_FILE).read_text(encoding="utf-8").count("\n") == 2
    assert seen == [], f"notes, lists and dates started outside programs: {seen}"


def test_reading_a_documents_file_needs_no_outside_program(monkeypatch, docs) -> None:
    seen = _launches(monkeypatch)
    result = readfile.read_text_file({"name": "notes"})
    assert seen == [], f"reading a file started outside programs: {seen}"
    assert result.ok
    assert result.speech == "My Notes. 2026-12-12 11:43 — Buy milk."


@pytest.mark.parametrize("said", [
    "do you have the time to talk", "do you know the time", "what day is your birthday",
    "how much memory does a computer need", "read my mind", "what's on the list of complaints",
    "remember when we went to the beach", "tell me the time you spent", "time flies",
    "the date was lovely", "what's the matter with you", "how much is left of the cake",
    "the time is running out", "what is the date of the party",
])
def test_ordinary_talk_triggers_none_of_them(said) -> None:
    calls = route_spoken(said)
    tool = calls[0].tool if calls and calls[0] else None
    assert tool not in _CLOCK_TOOLS, f"{said} reached {tool}"


def test_simulated_clock_answers_without_a_program(monkeypatch) -> None:
    # Regression: the simulated date lookup must use the "+fmt" key the canned answers are stored under.
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    seen = _launches(monkeypatch)
    time_result = _handler("tell_time")({})
    date_result = _handler("tell_date")({})
    assert time_result.ok and time_result.speech == spoken_time(12, 0)
    assert date_result.ok and date_result.speech == spoken_date("Monday", 1, "January", 2024)
    assert seen == [], f"simulated commands started outside programs: {seen}"

def test_cpu_and_health_answer_without_lm_sensors(monkeypatch) -> None:
    # A computer (or CI container) without the `sensors` program, or without an NVIDIA
    # card's nvidia-smi, still gets the load and the rest of the health report; only the
    # temperature and the graphics card are left out.
    def missing(command, *args, **kwargs):
        if command[0] in ("sensors", "nvidia-smi"):  # no lm-sensors, no NVIDIA card
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(system, "run_on_host", missing)
    cpu = _handler("cpu_status")({})
    assert cpu.ok and "degrees" not in cpu.speech and "percent busy" in cpu.speech
    assert _handler("system_health")({}).ok
