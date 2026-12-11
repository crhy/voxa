"""Calendar sync over CalDAV (f649, crhy/voxa#55): one-way pull by REPORT into the local calendar.

A configured URL whose path does not end in .ics addresses a CalDAV collection: the handler
REPORTs a calendar-query to it (Depth 1, calendar-multistatus response), the VEVENTs are parsed
and merged through the same UID / SUMMARY+DTSTART dedupe as the plain .ics path, and Basic auth
comes from the URL's userinfo when present - the request URL never carries the credentials. A
plain .ics URL keeps f646's GET path byte-for-byte. Pinned here:

- three VEVENTs in the multistatus fixture - one duplicating a local entry by UID, one duplicating
  by SUMMARY+DTSTART, one genuinely new - add only the new event, leave the local lines untouched,
  record the new UID and speak the right read-back counts;
- the REPORT carries the calendar-query body, an XML Content-Type and Depth: 1;
- the Basic auth header appears only when the URL carries userinfo, and never in the request URL;
- a plain .ics URL still takes the GET path;
- unset config speaks the guidance line and touches nothing; malformed XML or an unreachable URL
  speak a plain failure and leave the store unchanged.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from datetime import date

import pytest

from voxa.agent import calendar_sync
from voxa.agent.calendar_sync import CalendarSyncError, parse_multistatus
from voxa.agent.tools import calendar_sync as sync_tools
from voxa.agent.tools.calendar_local import REACH_ERROR
from voxa.config import ConfigStore, Settings

CALDAV_URL = "https://calendar.example.invalid/dav/rhy/cal"
ICS_URL = "https://calendar.example.invalid/feed.ics"
AUTH_URL = "https://user:secret@calendar.example.invalid/dav/rhy/cal"
CLEAN_AUTH_URL = "https://calendar.example.invalid/dav/rhy/cal"

# The multistatus fixture mirrors the .ics one of test_f646: uid-dentist duplicates the local
# Dentist line by UID (the sidecar says it was synced before), uid-gym duplicates the hand-added
# Gym line by SUMMARY+DTSTART, uid-bookclub is genuinely new. Book club's SUMMARY is folded over
# two lines to pin unfolding through the XML path; the CRLF endings are normalised to LF by the
# XML parser and parse_events' splitlines/unfold handles both.
DENTIST_DATA = (
    "BEGIN:VCALENDAR\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-dentist\r\n"
    "SUMMARY:Dentist\r\n"
    "DTSTART:20261012T140000Z\r\n"
    "DTEND:20261012T143000Z\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)
GYM_DATA = (
    "BEGIN:VCALENDAR\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-gym\r\n"
    "SUMMARY:Gym\r\n"
    "DTSTART;TZID=Europe/London:20261012T100000\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)
BOOKCLUB_DATA = (
    "BEGIN:VCALENDAR\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:uid-bookclub\r\n"
    "SUMMARY:Book \r\n"
    " club\r\n"
    "DTSTART:20261012T160000\r\n"
    "DTEND:20261012T170000\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)


def _response(href: str, data: str) -> str:
    return (
        "  <D:response>\n"
        f"    <D:href>{href}</D:href>\n"
        "    <D:propstat>\n"
        "      <D:prop>\n"
        f"        <C:calendar-data>{data}</C:calendar-data>\n"
        "      </D:prop>\n"
        "      <D:status>HTTP/1.1 200 OK</D:status>\n"
        "    </D:propstat>\n"
        "  </D:response>\n"
    )


MULTISTATUS = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">\n'
    + _response("/dav/rhy/cal/uid-dentist.ics", DENTIST_DATA)
    + _response("/dav/rhy/cal/uid-gym.ics", GYM_DATA)
    + _response("/dav/rhy/cal/uid-bookclub.ics", BOOKCLUB_DATA)
    + "</D:multistatus>\n"
)

LOCAL_STORE = "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n"


class FakeResponse(io.BytesIO):
    pass


def _serve(body: str, records: list[dict], error: Exception | None = None):
    def fake_open(request, timeout=None):
        records.append(
            {
                "method": request.get_method(),
                "url": request.full_url,
                "headers": {key.lower(): value for key, value in request.headers.items()},
                "body": request.data,
            }
        )
        if error is not None:
            raise error
        return FakeResponse(body.encode("utf-8"))

    return fake_open


def _patch(monkeypatch, tmp_path, body: str, *, store: str = LOCAL_STORE, uids: list[str] | None = None,
            url: str = CALDAV_URL, error: Exception | None = None):
    """Wire the seams the way tests/test_f646_calendar_sync.py does: settings, the open_url seam,
    the calendar store and a fresh synced-UID sidecar under tmp_path."""
    monkeypatch.setattr(ConfigStore, "load", lambda self, **_kwargs: Settings(calendar_sync_url=url))
    records: list[dict] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve(body, records, error))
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
    return contents, writes, records


def _sidecar_uids(tmp_path) -> set[str]:
    path = tmp_path / "calendar_sync.json"
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {uid for uid in payload.get("uids", [])}


def test_caldav_report_adds_only_the_new_event_and_counts_right(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, MULTISTATUS, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 3 events, 1 new."
    assert result.detail == "Book club"
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 16:00 | Book club\n"
    assert len(writes) == 1
    assert len(records) == 1
    request = records[0]
    assert request["method"] == "REPORT"
    assert request["url"] == CALDAV_URL
    assert request["headers"]["content-type"] == "application/xml; charset=utf-8"
    assert request["headers"]["depth"] == "1"
    assert "authorization" not in request["headers"]
    assert b"calendar-query" in request["body"]
    assert b"VEVENT" in request["body"]
    assert _sidecar_uids(tmp_path) == {"uid-dentist", "uid-bookclub"}


def test_basic_auth_header_only_when_the_url_carries_userinfo(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, MULTISTATUS, url=AUTH_URL, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 3 events, 1 new."
    request = records[0]
    expected = base64.b64encode(b"user:secret").decode("ascii")
    assert request["headers"]["authorization"] == f"Basic {expected}"
    assert request["url"] == CLEAN_AUTH_URL
    assert "secret" not in request["url"]
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 16:00 | Book club\n"


def test_plain_ics_url_still_takes_the_get_path(monkeypatch, tmp_path) -> None:
    fixture = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-gym\r\n"
        "SUMMARY:Gym\r\n"
        "DTSTART:20261012T100000\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-picnic\r\n"
        "SUMMARY:Picnic\r\n"
        "DTSTART:20261012T180000\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    contents, writes, records = _patch(monkeypatch, tmp_path, fixture, url=ICS_URL)
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 2 events, 1 new."
    request = records[0]
    assert request["method"] == "GET"
    assert request["url"] == ICS_URL
    assert "depth" not in request["headers"]
    assert "authorization" not in request["headers"]
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 18:00 | Picnic\n"


def test_unset_config_speaks_guidance_and_touches_nothing(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, MULTISTATUS, url="")
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.NOT_CONFIGURED
    assert records == []
    assert writes == []
    assert contents["value"] == LOCAL_STORE
    assert not (tmp_path / "calendar_sync.json").exists()


@pytest.mark.parametrize("body", ["", "   ", "not xml at all", "<D:response><D:propstat>"])
def test_malformed_xml_speaks_plain_failure_and_leaves_store_unchanged(
    monkeypatch, tmp_path, body: str
) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, body, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.READ_ERROR
    assert len(records) == 1
    assert records[0]["method"] == "REPORT"
    assert writes == []
    assert contents["value"] == LOCAL_STORE


def test_unreachable_url_speaks_reach_failure_and_leaves_store_unchanged(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, "", uids=["uid-dentist"],
                                       error=urllib.error.URLError("down"))
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == REACH_ERROR
    assert writes == []
    assert contents["value"] == LOCAL_STORE


def test_dispatch_convention_takes_only_a_non_ics_path_to_caldav() -> None:
    assert not calendar_sync.is_caldav_url(ICS_URL)
    assert not calendar_sync.is_caldav_url("https://calendar.example.invalid/feed.ICS")
    assert not calendar_sync.is_caldav_url("https://calendar.example.invalid/feed.ics?view=1")
    assert calendar_sync.is_caldav_url(CALDAV_URL)
    assert calendar_sync.is_caldav_url("https://calendar.example.invalid/dav/rhy/cal/")
    assert calendar_sync.is_caldav_url("https://calendar.example.invalid")
    assert calendar_sync.is_caldav_url(AUTH_URL)


def test_parse_multistatus_reads_every_response_and_unfolds_lines() -> None:
    events = parse_multistatus(MULTISTATUS)
    assert len(events) == 3
    by_uid = {event.uid: event for event in events}
    assert by_uid["uid-dentist"].title == "Dentist"
    assert by_uid["uid-dentist"].day == date(2026, 10, 12)
    assert by_uid["uid-dentist"].time == (14, 0)
    assert by_uid["uid-gym"].title == "Gym"
    assert by_uid["uid-bookclub"].title == "Book club"
    assert by_uid["uid-bookclub"].time == (16, 0)


def test_parse_multistatus_rejects_non_multistatus_content() -> None:
    with pytest.raises(CalendarSyncError):
        parse_multistatus("")
    with pytest.raises(CalendarSyncError):
        parse_multistatus("<D:response><D:propstat>")