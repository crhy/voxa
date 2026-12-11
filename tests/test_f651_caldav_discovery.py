"""Calendar sync PROPFIND discovery (f651, crhy/voxa#55): find the collections behind a server root.

When the configured calendar_sync_url is a CalDAV server root - a path that is empty or ends in
"/" - the calendar_sync tool PROPFINDs it with Depth 1 (Basic auth from the URL's userinfo when
present, the request URL never carrying the credentials), parses the DAV:multistatus for
resourcetype collection entries, picks the only collection (or the first of several) and speaks the
choice back, then pulls that collection through the unchanged REPORT path so the events still merge.
A URL that already names a collection (a non-empty path not ending in "/") keeps f649's REPORT path
byte for byte; a plain .ics URL keeps f646's GET path. Pinned here:

- the PROPFIND goes to the root URL with Depth 1, an XML content type and a resourcetype/displayname
  prop request;
- the Basic auth header appears only when the URL carries userinfo, and never in the request URL;
- non-collection entries are ignored and the spoken read-back names the chosen collection;
- the chosen collection is then REPORTed through the existing path so the events still merge;
- a URL that already names a collection takes f649's path untouched (one REPORT, no PROPFIND);
- an empty/unconfigured URL speaks the guidance line and touches nothing;
- a malformed multistatus speaks a plain failure and leaves the local store unchanged;
- discover raises CalendarSyncError on an unreachable root or a malformed reply, and resolves each
  collection href against the root so it is ready for fetch_caldav.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error

import pytest

from voxa.agent import calendar_sync
from voxa.agent.calendar_sync import CalendarSyncError
from voxa.agent.tools import calendar_sync as sync_tools
from voxa.agent.tools.calendar_local import REACH_ERROR
from voxa.config import ConfigStore, Settings

ROOT_URL = "https://calendar.example.invalid/dav/rhy/"
AUTH_ROOT_URL = "https://user:secret@calendar.example.invalid/dav/rhy/"
CLEAN_AUTH_ROOT_URL = "https://calendar.example.invalid/dav/rhy/"
BARE_ROOT_URL = "https://calendar.example.invalid"
# A URL that already names a collection: a non-empty path that does not end in "/".
COLLECTION_URL = "https://calendar.example.invalid/dav/rhy/cal"
ICS_URL = "https://calendar.example.invalid/feed.ics"

# The PROPFIND fixture: two resourcetype collection entries (Work with a displayname, secondary
# without) plus a non-collection entry (an empty resourcetype) that must be ignored.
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


def _collection(href: str, displayname: str | None = None) -> str:
    name = f"<D:displayname>{displayname}</D:displayname>\n" if displayname else ""
    return (
        "  <D:response>\n"
        f"    <D:href>{href}</D:href>\n"
        "    <D:propstat>\n"
        "      <D:prop>\n"
        "        <D:resourcetype><D:collection/></D:resourcetype>\n"
        f"        {name}"
        "      </D:prop>\n"
        "      <D:status>HTTP/1.1 200 OK</D:status>\n"
        "    </D:propstat>\n"
        "  </D:response>\n"
    )


def _non_collection(href: str) -> str:
    return (
        "  <D:response>\n"
        f"    <D:href>{href}</D:href>\n"
        "    <D:propstat>\n"
        "      <D:prop>\n"
        "        <D:resourcetype/>\n"
        "      </D:prop>\n"
        "      <D:status>HTTP/1.1 200 OK</D:status>\n"
        "    </D:propstat>\n"
        "  </D:response>\n"
    )


PROPFIND_REPLY = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">\n'
    + _collection("/dav/rhy/work/", "Work")
    + _collection("/dav/rhy/secondary/")
    + _non_collection("/dav/rhy/inbox/")
    + "</D:multistatus>\n"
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


def _serve(propfind_body: str, report_body: str, records: list[dict], error: Exception | None = None):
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
        body = propfind_body if request.get_method() == "PROPFIND" else report_body
        return FakeResponse(body.encode("utf-8"))

    return fake_open


def _patch(monkeypatch, tmp_path, propfind_body: str, report_body: str, *, store: str = LOCAL_STORE,
           uids: list[str] | None = None, url: str = ROOT_URL, error: Exception | None = None):
    """Wire the seams the way tests/test_f649_caldav_sync.py does: settings, the open_url seam,
    the calendar store and a fresh synced-UID sidecar under tmp_path."""
    monkeypatch.setattr(ConfigStore, "load", lambda self, **_kwargs: Settings(calendar_sync_url=url))
    records: list[dict] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve(propfind_body, report_body, records, error))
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


def test_root_url_propfinds_and_syncs_the_chosen_collection(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, PROPFIND_REPLY, MULTISTATUS, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Using Work. Synced 3 events, 1 new."
    assert result.detail == "Book club"
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 16:00 | Book club\n"
    assert len(writes) == 1
    assert len(records) == 2
    propfind, report = records
    assert propfind["method"] == "PROPFIND"
    assert propfind["url"] == ROOT_URL
    assert propfind["headers"]["depth"] == "1"
    assert propfind["headers"]["content-type"] == "application/xml; charset=utf-8"
    assert "authorization" not in propfind["headers"]
    assert b"resourcetype" in propfind["body"]
    assert b"displayname" in propfind["body"]
    assert report["method"] == "REPORT"
    assert report["url"] == "https://calendar.example.invalid/dav/rhy/work/"
    assert report["headers"]["depth"] == "1"
    assert b"calendar-query" in report["body"]
    assert _sidecar_uids(tmp_path) == {"uid-dentist", "uid-bookclub"}


def test_basic_auth_header_only_when_the_url_carries_userinfo(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(
        monkeypatch, tmp_path, PROPFIND_REPLY, MULTISTATUS, url=AUTH_ROOT_URL, uids=["uid-dentist"]
    )
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    propfind, report = records
    expected = base64.b64encode(b"user:secret").decode("ascii")
    assert propfind["headers"]["authorization"] == f"Basic {expected}"
    assert propfind["url"] == CLEAN_AUTH_ROOT_URL
    assert "secret" not in propfind["url"]
    assert report["headers"]["authorization"] == f"Basic {expected}"
    assert "secret" not in report["url"]


def test_collection_url_takes_the_f649_path_untouched(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, PROPFIND_REPLY, MULTISTATUS, url=COLLECTION_URL, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 3 events, 1 new."
    assert len(records) == 1
    assert records[0]["method"] == "REPORT"
    assert records[0]["url"] == COLLECTION_URL
    assert "depth" not in records[0]["headers"] or records[0]["headers"]["depth"] == "1"
    assert contents["value"] == "- 2026-10-12 10:00 | Gym\n- 2026-10-12 14:00 | Dentist\n- 2026-10-12 16:00 | Book club\n"


def test_plain_ics_url_still_takes_the_get_path(monkeypatch, tmp_path) -> None:
    fixture = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:uid-picnic\r\n"
        "SUMMARY:Picnic\r\n"
        "DTSTART:20261012T180000\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    contents, writes, records = _patch(monkeypatch, tmp_path, PROPFIND_REPLY, fixture, url=ICS_URL)
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech == "Synced 1 event, 1 new."
    assert len(records) == 1
    assert records[0]["method"] == "GET"
    assert records[0]["url"] == ICS_URL


def test_unset_config_speaks_guidance_and_touches_nothing(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, PROPFIND_REPLY, MULTISTATUS, url="")
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.NOT_CONFIGURED
    assert records == []
    assert writes == []
    assert contents["value"] == LOCAL_STORE
    assert not (tmp_path / "calendar_sync.json").exists()


@pytest.mark.parametrize("body", ["", "   ", "not xml at all", "<D:multistatus><D:response>"])
def test_malformed_propfind_reply_speaks_plain_failure_and_leaves_store_unchanged(
    monkeypatch, tmp_path, body: str
) -> None:
    contents, writes, records = _patch(monkeypatch, tmp_path, body, MULTISTATUS, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == sync_tools.READ_ERROR
    assert len(records) == 1
    assert records[0]["method"] == "PROPFIND"
    assert writes == []
    assert contents["value"] == LOCAL_STORE
    assert _sidecar_uids(tmp_path) == {"uid-dentist"}


def test_unreachable_root_speaks_reach_failure_and_leaves_store_unchanged(monkeypatch, tmp_path) -> None:
    contents, writes, records = _patch(
        monkeypatch, tmp_path, PROPFIND_REPLY, MULTISTATUS, uids=["uid-dentist"], error=urllib.error.URLError("down")
    )
    result = sync_tools.calendar_sync_handler({})
    assert not result.ok
    assert result.speech == REACH_ERROR
    assert writes == []
    assert contents["value"] == LOCAL_STORE
    assert _sidecar_uids(tmp_path) == {"uid-dentist"}


def test_is_server_root_marks_empty_or_trailing_slash_paths() -> None:
    assert calendar_sync.is_server_root(BARE_ROOT_URL)
    assert calendar_sync.is_server_root("https://calendar.example.invalid/")
    assert calendar_sync.is_server_root(ROOT_URL)
    assert not calendar_sync.is_server_root(COLLECTION_URL)
    assert not calendar_sync.is_server_root(ICS_URL)


def test_parse_propfind_returns_only_collections_with_their_displayname() -> None:
    collections = calendar_sync.parse_propfind(PROPFIND_REPLY)
    assert len(collections) == 2
    assert collections[0].href == "/dav/rhy/work/"
    assert collections[0].displayname == "Work"
    assert collections[1].href == "/dav/rhy/secondary/"
    assert collections[1].displayname == ""


def test_discover_resolves_each_href_against_the_root(monkeypatch) -> None:
    records: list[dict] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve(PROPFIND_REPLY, MULTISTATUS, records))
    collections = calendar_sync.discover(ROOT_URL)
    assert [c.href for c in collections] == [
        "https://calendar.example.invalid/dav/rhy/work/",
        "https://calendar.example.invalid/dav/rhy/secondary/",
    ]
    assert collections[0].displayname == "Work"


def test_discover_raises_on_an_unreachable_root(monkeypatch) -> None:
    records: list[dict] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve("", "", records, error=urllib.error.URLError("down")))
    with pytest.raises(CalendarSyncError):
        calendar_sync.discover(ROOT_URL)


def test_discover_raises_on_a_malformed_reply(monkeypatch) -> None:
    records: list[dict] = []
    monkeypatch.setattr(calendar_sync, "open_url", _serve("not xml at all", "", records))
    with pytest.raises(CalendarSyncError):
        calendar_sync.discover(ROOT_URL)


def test_read_back_falls_back_to_the_href_segment_when_no_displayname(monkeypatch, tmp_path) -> None:
    reply = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<D:multistatus xmlns:D="DAV:">\n'
        + _collection("/dav/rhy/secondary/")
        + "</D:multistatus>\n"
    )
    contents, writes, records = _patch(monkeypatch, tmp_path, reply, MULTISTATUS, uids=["uid-dentist"])
    result = sync_tools.calendar_sync_handler({})
    assert result.ok
    assert result.speech.startswith("Using secondary.")