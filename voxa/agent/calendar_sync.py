"""Pull a calendar over HTTP(S) and merge its events into the local calendar.

The first slice of calendar sync (crhy/voxa#55) GETs a plain .ics VCALENDAR document; a URL whose
path does not end in .ics addresses a CalDAV collection and is pulled by an HTTP REPORT of a
calendar-query (Depth 1, Basic auth from the URL's userinfo when present). A URL that addresses a
server root - an empty path or one ending in "/" - is first PROPFIND-discovered (Depth 1) into its
collections and the chosen one is pulled through that same REPORT path. Either way the VEVENTs
are parsed (SUMMARY, DTSTART, DTEND, UID; CRLF line endings with unfolded continuation lines) and
new events are added onto the local calendar through calendar_local.add. Dedupe is by UID, falling
back to SUMMARY+DTSTART; a local entry is never overwritten or removed. Two-way sync, periodic sync
and push stay open.
"""

from __future__ import annotations

import base64
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from xml.etree import ElementTree

from voxa.agent import calendar_local
from voxa.agent.homeassistant import open_url

__all__ = [
    "CalendarSyncError",
    "Collection",
    "Event",
    "SyncPlan",
    "discover",
    "fetch",
    "fetch_caldav",
    "is_caldav_url",
    "is_server_root",
    "merge",
    "parse_events",
    "parse_multistatus",
    "parse_propfind",
    "propfind",
]

# The same 4 s default the Home Assistant client uses; loopback URLs bypass proxies through
# homeassistant.open_url, exactly like every other Voxa fetch.
DEFAULT_TIMEOUT = 4.0

_ESCAPES = {"n": " ", "N": " ", "\\": "\\", ";": ";", ",": ","}

_DT = re.compile(r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})(?:T(?P<hour>\d{2})(?P<minute>\d{2})(?:\d{2})?Z?)?")


class CalendarSyncError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Event:
    """One VEVENT: UID and SUMMARY as stored, DTSTART as day plus wall time, DTEND as its time."""

    uid: str = ""
    title: str = ""
    day: date | None = None
    time: tuple[int, int] | None = None
    end: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class Collection:
    """One calendar collection a PROPFIND found: its href and display name (empty when the
    server gave none)."""

    href: str = ""
    displayname: str = ""


@dataclass(frozen=True, slots=True)
class SyncPlan:
    """What a merge would do: the new content, the read-back counts, and the added titles/UIDs."""

    new_content: str
    added_count: int
    total_seen: int
    added_titles: list[str]
    added_uids: list[str]


def fetch(url: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    """GET the .ics document; CalendarSyncError when it cannot be reached."""
    request = urllib.request.Request(url, method="GET")
    try:
        with open_url(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise CalendarSyncError(f"calendar fetch failed: {exc}") from exc
    return raw.decode("utf-8", errors="replace")


def is_caldav_url(url: str) -> bool:
    """True when the configured URL addresses a CalDAV collection: a path that does not end in
    .ics is REPORTed; a plain .ics path keeps the GET path of the first slice."""
    return not urllib.parse.urlparse(url).path.lower().endswith(".ics")


def is_server_root(url: str) -> bool:
    """True when a CalDAV URL addresses a server root rather than one collection: a path that is
    empty or ends in "/". Such a root is PROPFIND-discovered into its collections first; any other
    non-.ics path already names a single collection and is REPORTed directly."""
    path = urllib.parse.urlparse(url).path
    return path == "" or path.endswith("/")


CALDAV_QUERY = """<?xml version="1.0" encoding="utf-8"?>
<C:calendar-query xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
  <D:prop>
    <C:calendar-data/>
  </D:prop>
  <C:filter>
    <C:comp-filter name="VCALENDAR">
      <C:comp-filter name="VEVENT"/>
    </C:comp-filter>
  </C:filter>
</C:calendar-query>
"""

PROPFIND_BODY = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:">
  <D:prop>
    <D:resourcetype/>
    <D:displayname/>
  </D:prop>
</D:propfind>
"""


def fetch_caldav(url: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    """REPORT the CalDAV collection and return the calendar-multistatus body.

    Basic auth comes from the URL's userinfo when present (stdlib base64); the request URL itself
    never carries the credentials. CalendarSyncError when the collection cannot be reached.
    """
    parsed = urllib.parse.urlparse(url)
    try:
        netloc = parsed.hostname or ""
        if parsed.port:
            netloc = f"{netloc}:{parsed.port}"
        request = urllib.request.Request(
            urllib.parse.urlunparse(parsed._replace(netloc=netloc)),
            data=CALDAV_QUERY.encode("utf-8"),
            method="REPORT",
        )
        request.add_header("Content-Type", "application/xml; charset=utf-8")
        request.add_header("Depth", "1")
        if parsed.username is not None:
            credentials = f"{parsed.username}:{parsed.password or ''}".encode()
            request.add_header("Authorization", "Basic " + base64.b64encode(credentials).decode("ascii"))
        with open_url(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise CalendarSyncError(f"calendar fetch failed: {exc}") from exc
    return raw.decode("utf-8", errors="replace")


def propfind(url: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    """PROPFIND the URL with Depth 1 and return the multistatus body.

    Basic auth comes from the URL's userinfo when present (stdlib base64); the request URL itself
    never carries the credentials. CalendarSyncError when the root cannot be reached.
    """
    parsed = urllib.parse.urlparse(url)
    try:
        netloc = parsed.hostname or ""
        if parsed.port:
            netloc = f"{netloc}:{parsed.port}"
        request = urllib.request.Request(
            urllib.parse.urlunparse(parsed._replace(netloc=netloc)),
            data=PROPFIND_BODY.encode("utf-8"),
            method="PROPFIND",
        )
        request.add_header("Content-Type", "application/xml; charset=utf-8")
        request.add_header("Depth", "1")
        if parsed.username is not None:
            credentials = f"{parsed.username}:{parsed.password or ''}".encode()
            request.add_header("Authorization", "Basic " + base64.b64encode(credentials).decode("ascii"))
        with open_url(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise CalendarSyncError(f"calendar fetch failed: {exc}") from exc
    return raw.decode("utf-8", errors="replace")


def _unfold(lines: list[str]) -> list[str]:
    """Join RFC 5545 continuation lines: a line starting with a space or tab continues the last."""
    out: list[str] = []
    for line in lines:
        if out and line[:1] in (" ", "\t"):
            out[-1] += line[1:]
        else:
            out.append(line)
    return out


def _field(line: str, name: str) -> str | None:
    """The value of a content line's property, or None when it is not that property."""
    head, sep, value = line.partition(":")
    if not sep:
        return None
    if head.split(";", 1)[0].strip().upper() != name:
        return None
    return value


def _unescape(value: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), value)


def _parse_dt(value: str) -> tuple[date, tuple[int, int] | None] | None:
    """(day, wall time or None) from an iCalendar DATE or DATE-TIME; None when unparsable."""
    m = _DT.fullmatch(value.strip())
    if m is None:
        return None
    try:
        day = date(int(m.group("year")), int(m.group("month")), int(m.group("day")))
    except ValueError:
        return None
    if m.group("hour") is None:
        return (day, None)
    hour, minute = int(m.group("hour")), int(m.group("minute"))
    if hour > 23 or minute > 59:
        return None
    return (day, (hour, minute))


def _event_from(block: list[str]) -> Event:
    """One BEGIN:VEVENT block; an event without SUMMARY or a parsable DTSTART comes back empty."""
    uid = ""
    title: str | None = None
    start: tuple[date, tuple[int, int] | None] | None = None
    end: tuple[int, int] | None = None
    for line in block:
        if not uid:
            value = _field(line, "UID")
            if value is not None:
                uid = _unescape(value).strip()
        if title is None:
            value = _field(line, "SUMMARY")
            if value is not None:
                title = _unescape(value).strip()
        if start is None:
            value = _field(line, "DTSTART")
            if value is not None:
                start = _parse_dt(value)
        if end is None:
            value = _field(line, "DTEND")
            if value is not None:
                parsed = _parse_dt(value)
                if parsed is not None:
                    end = parsed[1]
    if title is None or start is None:
        return Event()
    day, time = start
    return Event(uid=uid, title=title, day=day, time=time, end=end)


def parse_events(text: str) -> list[Event]:
    """The VEVENTs of a VCALENDAR document; CalendarSyncError when the content is not one."""
    if not text.strip():
        raise CalendarSyncError("calendar content is empty")
    lines = _unfold(text.splitlines())
    if not any(line.strip().upper() == "BEGIN:VCALENDAR" for line in lines):
        raise CalendarSyncError("calendar content is not a VCALENDAR")
    events: list[Event] = []
    block: list[str] | None = None
    for line in lines:
        stripped = line.strip().upper()
        if stripped == "BEGIN:VEVENT":
            block = []
        elif stripped == "END:VEVENT" and block is not None:
            events.append(_event_from(block))
            block = None
        elif block is not None:
            block.append(line)
    return events


def _local_name(tag: str) -> str:
    """An element's name without its namespace: {urn:...}calendar-data -> calendar-data."""
    return tag.rsplit("}", 1)[-1]


def parse_multistatus(text: str) -> list[Event]:
    """The VEVENTs of a calendar-multistatus REPORT response; CalendarSyncError when it is not one.

    Every <calendar-data> property carries one VCALENDAR document whose CRLF endings and folded
    lines parse_events handles; a response carrying several <response> elements is fine.
    """
    if not text.strip():
        raise CalendarSyncError("calendar response is empty")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise CalendarSyncError("calendar response is not valid XML") from exc
    events: list[Event] = []
    for element in root.iter():
        tag = element.tag
        if not isinstance(tag, str) or _local_name(tag) != "calendar-data":
            continue
        chunk = (element.text or "").strip()
        if chunk:
            events.extend(parse_events(chunk))
    return events


def parse_propfind(text: str) -> list[Collection]:
    """The calendar collections of a PROPFIND multistatus response; CalendarSyncError when it is not one.

    A <response> is a collection when its <resourcetype> carries a <collection> child; its
    <displayname> is read when present and left empty when the server gave none. Entries that are
    not collections (an empty or absent <resourcetype>) are skipped, and so are responses without
    an href.
    """
    if not text.strip():
        raise CalendarSyncError("calendar response is empty")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise CalendarSyncError("calendar response is not valid XML") from exc
    collections: list[Collection] = []
    for response in root.iter():
        tag = response.tag
        if not isinstance(tag, str) or _local_name(tag) != "response":
            continue
        href = ""
        displayname = ""
        is_collection = False
        for element in response.iter():
            name = _local_name(element.tag) if isinstance(element.tag, str) else ""
            if name == "href" and not href:
                href = (element.text or "").strip()
            elif name == "resourcetype":
                for child in element:
                    if isinstance(child.tag, str) and _local_name(child.tag) == "collection":
                        is_collection = True
            elif name == "displayname" and not displayname:
                displayname = (element.text or "").strip()
        if is_collection and href:
            collections.append(Collection(href=href, displayname=displayname))
    return collections


def discover(url: str, timeout: float = DEFAULT_TIMEOUT) -> list[Collection]:
    """PROPFIND the server root and return its calendar collections with absolute hrefs.

    Each response href is resolved against the root URL so it is ready for fetch_caldav. The first
    collection is the one to sync when there are several. CalendarSyncError when the root cannot be
    reached or the reply is not a valid multistatus.
    """
    return [
        Collection(href=urllib.parse.urljoin(url, found.href), displayname=found.displayname)
        for found in parse_propfind(propfind(url, timeout))
    ]


def merge(content: str, events: list[Event], synced_uids: set[str] | None = None) -> SyncPlan:
    """Add the feed's events onto the local calendar content; nothing already there is touched.

    Dedupe: an event whose UID was already synced, or that appears twice in this feed, is skipped;
    so is any event whose SUMMARY+DTSTART already has a local line - the fallback that catches
    entries added by hand and events without a UID.
    """
    seen_uids = set(synced_uids or ())
    planned = {(title.casefold(), day, time) for day, time, title in calendar_local.entries(content)}
    new_content = content
    added_titles: list[str] = []
    added_uids: list[str] = []
    for event in events:
        if not event.title or event.day is None:
            continue
        if event.uid and event.uid in seen_uids:
            continue
        key = (event.title.casefold(), event.day, event.time)
        if key in planned:
            continue
        new_content = calendar_local.add(new_content, event.day, event.time, event.title)
        planned.add(key)
        added_titles.append(event.title)
        if event.uid:
            seen_uids.add(event.uid)
            added_uids.append(event.uid)
    return SyncPlan(
        new_content=new_content,
        added_count=len(added_titles),
        total_seen=len(events),
        added_titles=added_titles,
        added_uids=added_uids,
    )