"""Calendar sync (f646, crhy/voxa#55): pull a .ics calendar URL into the local calendar.

The fetch is monkeypatched at the open_url seam voxa.agent.calendar_sync uses (no network), the
calendar store is patched the way tests/test_calendar_local.py patches it, and the synced-UID
sidecar lives wherever VOXA_ACTION_LOG points. Pinned here:

- a fixture with three VEVENTs - one duplicating a local entry by UID, one duplicating by
  SUMMARY+DTSTART, one genuinely new - adds only the new event, leaves the local lines untouched,
  records the new UID, and speaks the right read-back counts;
- the unset-config path speaks the guidance line and touches nothing;
- malformed or empty content speaks a plain failure line and leaves the store unchanged;
- an unreachable URL speaks the reach failure and leaves the store unchanged;
- a UID-less event still dedupes by SUMMARY+DTSTART;
- CRLF line endings, unfolded continuation lines, TZID parameters, Zulu times and iCalendar
  escapes parse; simulation speaks the simulated line and fetches nothing.
"""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import date

import pytest

from voxa.agent import calendar_sync
from voxa.agent.calendar_sync import CalendarSyncError, parse_events
from voxa.agent.tools import calendar_sync as sync_tools
from voxa.agent.tools.calendar_local import REACH_ERROR
from voxa.config import ConfigStore, Settings

URL = "https://calendar.example.invalid/feed.ics"

# Three VEVENTs: uid-dentist duplicates the local Dentist line by UID (the sidecar says it was
# synced before), uid-gym duplicates the hand-added Gym line by SUMMARY+DTSTART (never synced, no
# UID recorded), uid-bookclub is genuinely new. CRLF endings, a TZID parameter and Zulu times.
FIXTURE = (
    "BEGIN:VCALENDAR\r\n"
    "VERSION:2.0\r\n"
    "PRODID:-//crhy//voxa test//EN\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-dentist\r\n"
    "SUMMARY:Dentist\r\n"
    "DTSTART:20261012T140000Z\r\n"
    "DTEND:20261012T143000Z\r\n"
    "END:VEVENT\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-gym\r\n"
    "SUMMARY:Gym\r\n"
    "DTSTART;TZID=Europe/London:20261012T100000\r\n"
    "END:VEVENT\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-bookclub\r\n"
    "SUMMARY:Book club\r\n"
    "DTSTART:20261012T160000\r\n"
    "DTEND:20261012T170000\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)

LOCAL_STORE = "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n"


class FakeResponse(io.BytesIO):
    pass


def _serve(body: str, seen: list[str] | None = None, error: Exception | None = None):
    def fake_open(request, timeout=None):
        if seen is not None:
            seen.append(getattr(request, "full_url", str(request)))
        if error is not None:
            raise error
        return FakeResponse(body.encode("utf-8"))

    return fake_open


def _patch(monkeypatch, tmp_path, body: str, *, store: str = LOCAL_STORE, uids: list[str] | None = None,
            url: str = URL, error: Exception | None = None) -> tuple[dict, list, list[str]]:
    """Wire the seams: settings, fetch, store, and a fresh sidecar under tmp_path."""
    monkeypatch.setattr(ConfigStore, "load", lambda self, **_kwargs: Settings(calendar_sync_url=url))
    seen: list[str] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve(body, seen, error))
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    sidecar = tmp_path / "calendar_sync.json"
    if uids is not None:
        sidecar.write_text(json.dumps({"uids": uids}), encoding="utf-8")
    contents = {"value": store}
    writes: list[str] = []

    def write(new: str) -> None:
        writes.append(new)
        contents["value"] = new

    monkeypatch.setattr(sync_tools, "_read", lambda: contents["value"])
    monkeypatch.setattr(sync_tools, "_write", write)
    return contents, writes, seen


def _sidecar_uids(tmp_path) -> set[str]:
    path = tmp_path / "calendar_sync.json"
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {uid for uid in payload.get("uids", [])}


def test_sync_adds_only_the_new_event_and_counts_right(monkeypatch, tmp_path) -> None:
    contents, writes, seen = _patch(monkeypatch, tmp_path, FIXTURE, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 3 events, 1 new."
    assert result.detail == "Book club"
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 16:00 | Book club\n"
    assert len(writes) == 1
    assert seen == [URL]
    assert _sidecar_uids(tmp_path) == {"uid-dentist", "uid-bookclub"}


def test_unset_config_speaks_guidance_and_touches_nothing(monkeypatch, tmp_path) -> None:
    contents, writes, seen = _patch(monkeypatch, tmp_path, FIXTURE, url="")
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.NOT_CONFIGURED
    assert seen == []
    assert writes == []
    assert contents["value"] == LOCAL_STORE
    assert not (tmp_path / "calendar_sync.json").exists()


@pytest.mark.parametrize("body", ["", "   ", "this is not a calendar", "BEGIN:VTODO\r\nSUMMARY:x\r\nEND:VTODO\r\n"])
def test_malformed_or_empty_content_speaks_failure_and_leaves_store_unchanged(
    monkeypatch, tmp_path, body: str
) -> None:
    contents, writes, seen = _patch(monkeypatch, tmp_path, body, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.READ_ERROR
    assert seen == [URL]
    assert writes == []
    assert contents["value"] == LOCAL_STORE


def test_unreachable_url_speaks_reach_failure_and_leaves_store_unchanged(monkeypatch, tmp_path) -> None:
    contents, writes, seen = _patch(monkeypatch, tmp_path, "", uids=["uid-dentist"],
                                    error=urllib.error.URLError("down"))
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == REACH_ERROR
    assert writes == []
    assert contents["value"] == LOCAL_STORE


def test_uid_less_event_still_dedupes_by_summary_and_dtstart(monkeypatch, tmp_path) -> None:
    fixture = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "SUMMARY:Dentist\r\n"
        "DTSTART:20261012T140000\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "SUMMARY:Picnic\r\n"
        "DTSTART:20261012T180000\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    contents, writes, _seen = _patch(monkeypatch, tmp_path, fixture)
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 2 events, 1 new."
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 18:00 | Picnic\n"
    assert len(writes) == 1
    assert _sidecar_uids(tmp_path) == set()


def test_uid_of_a_synced_event_is_never_re_added_even_when_the_title_drifted(monkeypatch, tmp_path) -> None:
    fixture = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-dentist\r\n"
        "SUMMARY:Dentist appointment\r\n"
        "DTSTART:20261012T140000\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    contents, writes, _seen = _patch(monkeypatch, tmp_path, fixture, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 1 event, 0 new."
    assert writes == []
    assert contents["value"] == LOCAL_STORE


def test_simulation_speaks_the_simulated_line_and_fetches_nothing(monkeypatch, tmp_path) -> None:
    contents, writes, seen = _patch(monkeypatch, tmp_path, FIXTURE, uids=["uid-dentist"])
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == sync_tools.SIMULATED
    assert seen == []
    assert writes == []


def test_parse_events_reads_uid_summary_dtstart_dtend_and_unfolds_lines() -> None:
    text = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-1\r\n"
        "SUMMARY:Team \r\n"
        " standup\\, coffee\r\n"
        "DTSTART;TZID=Europe/London:20261013T090000\r\n"
        "DTEND:20261013T093000Z\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "SUMMARY:No start\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-3\r\n"
        "SUMMARY:All day\r\n"
        "DTSTART;VALUE=DATE:20261014\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events = parse_events(text)
    assert len(events) == 3
    first, missing, all_day = events
    assert (first.uid, first.title) == ("uid-1", "Team standup, coffee")
    assert first.day == date(2026, 10, 13)
    assert first.time == (9, 0)
    assert first.end == (9, 30)
    assert missing.day is None
    assert (all_day.day, all_day.time) == (date(2026, 10, 14), None)


def test_parse_events_rejects_non_calendar_content() -> None:
    with pytest.raises(CalendarSyncError):
        parse_events("")
    with pytest.raises(CalendarSyncError):
        parse_events("just some text")


def test_registry_has_calendar_sync() -> None:
    from voxa.agent.tools import default_registry

    assert "calendar_sync" in default_registry().names()