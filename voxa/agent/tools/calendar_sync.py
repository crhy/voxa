"""The calendar_sync tool: pull the configured calendar URL into the local calendar (crhy/voxa#55).

A plain .ics URL is GET; a URL whose path does not end in .ics addresses a CalDAV collection and is
pulled by an HTTP REPORT with Basic auth from the URL's userinfo when present. A URL that addresses a
server root - an empty path or one ending in "/" - is first PROPFIND-discovered into its collections;
the chosen one (the only one, or the first of several) is named back and then pulled by that same
REPORT. Read-only from the calendar's point of view: it fetches the configured URL and adds only new
events to the local store, never overwriting or removing a local entry. The synced-UID list lives in
a small sidecar next to reminders.json so an event is not re-added when its title drifts.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import urllib.parse

from voxa.agent import actionlog
from voxa.agent.calendar_sync import (
    CalendarSyncError,
    fetch,
    fetch_caldav,
    is_caldav_url,
    is_server_root,
    merge,
    parse_events,
    parse_multistatus,
    parse_propfind,
    propfind,
)
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.tools.calendar_local import REACH_ERROR, _read, _write
from voxa.simulation import actions_simulated

log = logging.getLogger(__name__)

NOT_CONFIGURED = "Calendar sync isn't set up yet. Add your calendar URL in Preferences."
READ_ERROR = "I couldn't read that calendar file."
SIMULATED = "Calendar sync is simulated: nothing was fetched from your calendar."

SIDE_NAME = "calendar_sync.json"


def _settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _sidecar_path() -> str:
    """Where the synced-UID list lives: next to reminders.json in the state dir."""
    return os.path.join(str(actionlog.default_path().parent), SIDE_NAME)


def _load_uids() -> set[str]:
    try:
        with open(_sidecar_path(), encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return set()
    if not isinstance(payload, dict) or not isinstance(payload.get("uids"), list):
        return set()
    return {uid for uid in payload["uids"] if isinstance(uid, str)}


def _save_uids(uids: set[str]) -> None:
    path = _sidecar_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"uids": sorted(uids)}, handle)
            handle.write("\n")
    except OSError as exc:
        log.warning("could not save the calendar sync state: %s", exc)


def _collection_label(href: str, displayname: str) -> str:
    """The name to speak back for a chosen collection: its display name, or the last segment of its
    path when the server gave none, or "calendar" as a last resort. The URL itself is never used, so
    credentials it may carry are never spoken."""
    if displayname:
        return displayname
    segments = [segment for segment in urllib.parse.urlparse(href).path.split("/") if segment]
    return segments[-1] if segments else "calendar"


def calendar_sync_handler(args: dict[str, str]) -> ToolResult:
    url = _settings().calendar_sync_url.strip()
    if not url:
        return ToolResult.failure(NOT_CONFIGURED)
    if actions_simulated():
        return ToolResult.success(SIMULATED)
    label = ""
    if is_caldav_url(url) and is_server_root(url):
        try:
            body = propfind(url)
        except CalendarSyncError:
            return ToolResult.failure(REACH_ERROR)
        try:
            collections = parse_propfind(body)
        except CalendarSyncError:
            return ToolResult.failure(READ_ERROR)
        if not collections:
            return ToolResult.failure(READ_ERROR)
        chosen = collections[0]
        label = _collection_label(chosen.href, chosen.displayname)
        url = urllib.parse.urljoin(url, chosen.href)
    caldav = is_caldav_url(url)
    try:
        text = fetch_caldav(url) if caldav else fetch(url)
    except CalendarSyncError:
        return ToolResult.failure(REACH_ERROR)
    try:
        events = parse_multistatus(text) if caldav else parse_events(text)
    except CalendarSyncError:
        return ToolResult.failure(READ_ERROR)
    try:
        content = _read()
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    plan = merge(content, events, _load_uids())
    if plan.added_count:
        try:
            _write(plan.new_content)
        except (OSError, subprocess.SubprocessError):
            return ToolResult.failure(REACH_ERROR)
        _save_uids(_load_uids() | set(plan.added_uids))
    noun = "event" if plan.total_seen == 1 else "events"
    speech = f"Synced {plan.total_seen} {noun}, {plan.added_count} new."
    if label:
        speech = f"Using {label}. {speech}"
    return ToolResult.success(speech, detail=", ".join(plan.added_titles))


def calendar_sync_tools() -> list[Tool]:
    return [
        Tool(
            name="calendar_sync",
            description="Pull events from the configured calendar URL into the local calendar, adding only what is new.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=calendar_sync_handler,
            required=(),
        ),
    ]