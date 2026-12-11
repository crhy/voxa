"""Capability help and read-only health for the filming demo (vdemo04).

Grounded in the 2026-12-10 audit's filming additions: contextual spoken capability
help and a read-only preflight with available/missing/unverified distinctions, plus
"what happened?" receipts and redacted local rehearsal timings.

Two spoken questions are answered without touching the desktop:

- "what can you do on this desktop?" (``desktop_capabilities``): what the registry
  actually holds right now, with runtime availability for the tools that need
  something installed (the theme catalog, xdotool, VLC). A registered tool is
  available; one whose dependency is missing says so with the fix; one that can
  only be known by touching the desktop stays unverified. Nothing is ever claimed
  that the registry does not have.
- "check the demo setup" (``demo_health`` action=check): the read-only preflight.
  It reuses vdemo03's dependency probes (``demosession.tool_problems``) and adds
  the session/display, brain, voice, dictation and search-provider checks. No
  engine is launched, nothing is downloaded, no setting is changed and no GTK call
  is made on the caller's thread: every check runs bounded, and a slow or hung
  check is reported unverified instead of freezing anyone.

Also: "what happened?" (action=what_happened) reads the last action-log record —
elapsed time, cancellation and the observed outcome — and never retries anything;
and "show the rehearsal report" (action=report) exports the demo's measured cue
timings with dictated text, credentials and URLs redacted by default.

Audit A07 (registry timeouts are declarations, not enforced deadlines) is why the
checks bound themselves here instead of relying on ``Tool.timeout_seconds``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

log = logging.getLogger("voxa.agent.tools.demohealth")

AVAILABLE = "available"
UNAVAILABLE = "unavailable"
UNVERIFIED = "unverified"

# How long a cached probe result stays fresh, and how long one probe may take before
# it is abandoned and reported unverified. Read-only probes are safe to abandon:
# none of them can change the desktop (unlike a mutating tool, which must never be
# abandoned mid-action — audit A07).
PROBE_CACHE_TTL_SECONDS = 300.0
PROBE_TIMEOUT_SECONDS = 5.0
SUBPROCESS_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True, slots=True)
class Probe:
    """One check's result: a status, what was observed, and how to fix a gap."""

    status: str
    detail: str
    fix: str = ""


_clock: Callable[[], float] = time.monotonic
_probe_cache: dict[str, tuple[float, Probe]] = {}


def invalidate_probes() -> None:
    """Drop every cached probe result; the next help re-probes from scratch."""
    _probe_cache.clear()


def probe(key: str, run: Callable[[], Probe]) -> Probe:
    """A cached, bounded probe result.

    Cheap checks repeat from cache until the TTL expires (help never re-runs them on
    every question). A slow or hung probe is reported unverified after the timeout
    instead of blocking the caller; the result is cached like any other.
    """
    now = _clock()
    hit = _probe_cache.get(key)
    if hit is not None and now - hit[0] < PROBE_CACHE_TTL_SECONDS:
        return hit[1]
    result = _bounded(run)
    if result is None:
        result = Probe(UNVERIFIED, f"the {key.replace('_', ' ')} check did not finish in time")
    _probe_cache[key] = (now, result)
    return result


def _bounded(run: Callable[[], Probe], timeout: float | None = None) -> Probe | None:
    """Run one read-only probe on its own thread and join it within the timeout.

    None means the probe did not finish in time. The thread is a daemon and is left
    behind: the probe is read-only, so abandoning it cannot change the desktop, and
    no unbounded worker is kept (the lesson of audit A07/A03).
    """
    limit = PROBE_TIMEOUT_SECONDS if timeout is None else timeout
    box: dict[str, Probe] = {}

    def target() -> None:
        try:
            box["value"] = run()
        except Exception as exc:  # a broken check is unverified, never a crash
            log.warning("demo health check failed: %s", exc)
            box["value"] = Probe(UNVERIFIED, f"the check could not run ({type(exc).__name__})")

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(limit)
    return box.get("value")


# --- the individual checks (all read-only, all bounded) ------------------------------------


def _probe_session() -> Probe:
    if os.environ.get("WAYLAND_DISPLAY"):
        return Probe(AVAILABLE, "a Wayland session is running")
    if os.environ.get("DISPLAY"):
        kind = "Wayland" if os.environ.get("XDG_SESSION_TYPE") == "wayland" else "X11"
        return Probe(AVAILABLE, f"a {kind} session is running")
    return Probe(
        UNAVAILABLE,
        "no display session is running, so nothing on the desktop can be driven",
        "run Voxa inside a desktop session (X11 or Wayland)",
    )


def _probe_theme_catalog() -> Probe:
    from voxa.agent.tools.desktoptheme import load_catalog  # vdemo03's own catalog read

    catalog = load_catalog()
    if catalog is None:
        return Probe(
            UNAVAILABLE,
            "the theme catalog is missing (not Spaced Linux, or unreadable)",
            "install the Spaced themes package",
        )
    if not catalog:
        return Probe(UNAVAILABLE, "the theme catalog is empty", "install at least one Spaced theme")
    return Probe(AVAILABLE, f"the theme catalog holds {len(catalog)} themes")


def _probe_theme_switcher() -> Probe:
    from voxa.agent.host import host_command
    from voxa.agent.tools.themetour import SWITCHER

    try:
        proc = subprocess.run(
            [*host_command(["test", "-x", SWITCHER])],
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return Probe(UNVERIFIED, "the theme switcher could not be checked")
    if proc.returncode == 0:
        return Probe(AVAILABLE, f"the Spaced switcher is installed at {SWITCHER}")
    return Probe(
        UNAVAILABLE,
        "the Spaced switcher is not installed, so themes cannot actually be applied",
        "install Spaced Linux (spaced-switch-theme ships with it)",
    )


def _probe_dictation() -> Probe:
    from voxa.agent.tools.typing import xdotool_available

    if xdotool_available():
        return Probe(AVAILABLE, "typed text can reach the focused window (xdotool)")
    return Probe(
        UNAVAILABLE,
        "xdotool is missing, so dictation cannot type into any window",
        "install xdotool",
    )


def _probe_search() -> Probe:
    from voxa.agent.tools import default_registry

    if "web_search" not in default_registry().names():
        return Probe(UNAVAILABLE, "the web search tool is not registered")
    return Probe(
        AVAILABLE,
        "searches go to DuckDuckGo through Voxa's own browser window; "
        "network reachability is not probed here (that would touch the network)",
    )


def _probe_brain() -> Probe:
    from voxa.config import ConfigStore

    settings = ConfigStore().load(migrate=False)  # read-only: no migration writes
    backend = settings.ai_backend.strip() or "llamacpp"
    lines = [f"the small brain runs on {backend}"]
    if backend == "ollama":
        lines.append(f"model {settings.ollama_model}; server liveness is not probed here")
        return Probe(AVAILABLE, "; ".join(lines))
    from voxa import smallbrain

    current = settings.llamacpp_model.strip()
    if current:
        path = Path(current)
    else:
        path = smallbrain.path_for(smallbrain.SPACED_BRAIN)  # the default brain, unchanged
    if path.exists():
        lines.append(f"the model file {path.name} is downloaded")
    else:
        return Probe(
            UNAVAILABLE,
            "; ".join(lines) + f"; the model file {path.name} is not on this machine",
            "pick an installed model in Voxa's settings, or download the small brain",
        )
    if settings.big_brain_enabled:
        lines.append(
            f"the big brain is {settings.big_brain_provider} "
            f"({settings.big_brain_model or 'the default model'}); its server is not probed here"
        )
    else:
        lines.append("the big brain is off")
    return Probe(AVAILABLE, "; ".join(lines))


def _probe_voice() -> Probe:
    from voxa.config import ConfigStore

    settings = ConfigStore().load(migrate=False)
    if importlib.util.find_spec("edge_tts") is None:
        return Probe(
            UNAVAILABLE,
            f"the voice is set to {settings.tts_voice} but edge-tts is not installed, so nothing can be spoken",
            "install edge-tts (pip install edge-tts)",
        )
    return Probe(AVAILABLE, f"speech uses {settings.tts_voice} (edge-tts)")


def _probe_vlc() -> Probe:
    from voxa.agent.player import vlc_variant  # vdemo03's own variant check

    variant = vlc_variant()
    if variant == "flatpak":
        return Probe(AVAILABLE, "VLC is installed as the Flatpak org.videolan.VLC (the filmed path)")
    if variant == "native":
        return Probe(AVAILABLE, "VLC is installed as a native binary")
    return Probe(
        UNAVAILABLE,
        "VLC is not installed, so the verified finale cannot play in VLC",
        "install VLC: flatpak install flathub org.videolan.VLC, or the native vlc package",
    )


def _probe_ytdlp() -> Probe:
    if importlib.util.find_spec("yt_dlp") is None:
        return Probe(
            UNAVAILABLE,
            "yt-dlp is not installed, so a YouTube URL cannot be resolved to a stream",
            "install yt-dlp (pip install yt-dlp)",
        )
    return Probe(AVAILABLE, "yt-dlp can resolve YouTube URLs to direct streams")


# The checks in reporting order. Tests replace this table to inject fake availability.
HEALTH_CHECKS: tuple[tuple[str, str, Callable[[], Probe]], ...] = (
    ("session", "Session and display", _probe_session),
    ("theme_catalog", "Theme catalog", _probe_theme_catalog),
    ("theme_switcher", "Theme switcher", _probe_theme_switcher),
    ("dictation", "Dictation target", _probe_dictation),
    ("search", "Browser and search", _probe_search),
    ("brain", "Brain", _probe_brain),
    ("voice", "Voice", _probe_voice),
    ("vlc", "VLC", _probe_vlc),
    ("ytdlp", "yt-dlp", _probe_ytdlp),
)

PROBE_RUNNERS: dict[str, Callable[[], Probe]] = {key: run for key, _, run in HEALTH_CHECKS}

# Tools whose availability depends on a check above: when the check is unavailable the
# tool is unavailable too, with the check's fix.
CAPABILITY_BLOCKERS: dict[str, str] = {
    "theme_tour": "theme_catalog",
    "change_theme": "theme_catalog",
    "type_text": "dictation",
    "web_search": "search",
}

# Tools that still work but lose something without a dependency: a note, not a downgrade.
CAPABILITY_NOTES: dict[str, str] = {
    "play_video": "vlc",
}


# --- the capability check ------------------------------------------------------------------


def capability_check() -> ToolResult:
    """"What can you do on this desktop?": the registry as it is, plus runtime availability."""
    from voxa.agent.tools import default_registry

    registry = default_registry()
    names = registry.names()
    lines: list[str] = []
    unavailable: list[str] = []
    unverified: list[str] = []
    notes: list[str] = []
    for name in names:
        tool = registry.get(name)
        blocker_key = CAPABILITY_BLOCKERS.get(name)
        note_key = CAPABILITY_NOTES.get(name)
        if blocker_key is not None:
            result = probe(blocker_key, PROBE_RUNNERS[blocker_key])
            if result.status == UNAVAILABLE:
                unavailable.append(name)
                lines.append(f"{name}: unavailable — {result.detail} Fix: {result.fix}")
                continue
            if result.status == UNVERIFIED:
                unverified.append(name)
                lines.append(f"{name}: unverified — {result.detail}")
                continue
        if note_key is not None:
            result = probe(note_key, PROBE_RUNNERS[note_key])
            if result.status != AVAILABLE:
                notes.append(f"{name}: {result.detail}")
        lines.append(f"{name}: available — {tool.description}")
    available = len(names) - len(unavailable) - len(unverified)
    speech = (
        f"On this desktop I have {len(names)} tools: {available} available right now."
    )
    if unavailable:
        speech += f" {len(unavailable)} need something installed: {', '.join(unavailable[:4])}."
    if unverified:
        speech += f" {len(unverified)} could not be verified: {', '.join(unverified[:4])}."
    speech += " Ask me to check the demo setup for the full report."
    return ToolResult.success(speech, detail="\n".join(lines + notes))


# --- the read-only health preflight ----------------------------------------------------------


def check_demo_setup(refresh: bool = False) -> ToolResult:
    """The bounded, read-only preflight: every dependency the demo and its help need.

    Reuses vdemo03's cue preflight for the demo's own tools and adds the system
    checks. Nothing is launched, downloaded, switched or written; the report says
    how to fix each actionable gap and keeps what cannot be known offline
    unverified.
    """
    if refresh:
        invalidate_probes()
    lines: list[str] = []
    fixes: list[str] = []
    counts = {AVAILABLE: 0, UNAVAILABLE: 0, UNVERIFIED: 0}
    for key, label, run in HEALTH_CHECKS:
        result = probe(key, run)
        counts[result.status] = counts.get(result.status, 0) + 1
        lines.append(f"{label}: {result.status} — {result.detail}")
        if result.fix:
            fixes.append(f"{label}: {result.fix}")
    from voxa.agent.tools import demosession

    demo_problems = demosession.demo_cue_problems()
    demo_line = (
        "Demo chapters: ready"
        if not demo_problems
        else "Demo chapters: missing — " + "; ".join(demo_problems)
    )
    lines.append(demo_line)
    total = sum(counts.values())
    speech = f"Demo setup checked, read-only — nothing was touched. {counts[AVAILABLE]} of {total} checks are available."
    if counts[UNAVAILABLE]:
        speech += f" {counts[UNAVAILABLE]} are missing and can be fixed."
    if counts[UNVERIFIED]:
        speech += f" {counts[UNVERIFIED]} are unverified."
    detail = "\n".join(lines)
    if fixes:
        detail += "\n\nFixes:\n" + "\n".join(fixes)
    return ToolResult.success(speech, detail=detail)


# --- "what happened?" — the last action, from the existing action log -----------------------


def what_happened() -> ToolResult:
    """The concise last-action receipt: elapsed time, cancellation, observed outcome.

    Reads the action log vdemo03 and the query controller already write; it never
    invokes a tool and never retries anything, mutating or not.
    """
    from voxa.agent.actionlog import ActionLog

    records = ActionLog().read(limit=20)
    if not records:
        return ToolResult.success("Nothing has happened yet — the action log is empty.")
    last = records[-1]
    heard = str(last.get("heard", "") or "").strip()
    ok = last.get("ok")
    detail = str(last.get("detail", "") or "").strip()
    speech = str(last.get("speech", "") or "").strip()
    try:
        ms = int(last.get("ms", 0) or 0)
    except (TypeError, ValueError):
        ms = 0
    elapsed = f"{ms / 1000:.1f} seconds" if ms else "no timing was recorded"
    if ok is None:
        outcome = "no result was recorded yet"
    elif detail == "cancelled":
        outcome = "it was cancelled"
    elif not ok:
        outcome = f"it failed ({(detail or speech or 'no detail').rstrip('.')})"
    else:
        outcome = speech.rstrip(".") or "it finished"
    what = f"'{heard}'" if heard else "the last command"
    spoken = f"The last thing I did: {what} — {outcome}. It took {elapsed}. Nothing was retried."
    return ToolResult.success(spoken, detail=f"route: {last.get('route', '')}, tool: {last.get('tool', '')}, ok: {ok}")


# --- the redacted rehearsal report ------------------------------------------------------------

# Argument values that can carry dictated text, credentials, private URLs or account
# data are replaced by default. Structural values (action, dwell, player, name) stay.
SECRET_ARG_KEYS = frozenset(
    {
        "url",
        "query",
        "text",
        "content",
        "path",
        "file",
        "dir",
        "email",
        "phone",
        "token",
        "password",
        "secret",
        "key",
        "api_key",
        "apikey",
        "account",
        "user",
        "username",
    }
)
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)


def _redact_value(key: str, value: object) -> str:
    text = str(value)
    if key in SECRET_ARG_KEYS or _URL_PATTERN.search(text):
        return "[redacted]"
    return text


def redact_export(payload: dict) -> dict:
    """The demo's measured timings without dictated text, credentials, URLs or account data.

    The finale URL is dropped entirely (it is a URL); record speech and narration are
    dropped (they can carry dictated or searched text); argument values in sensitive
    keys — and any value containing a URL — become [redacted]. Timings, chapter ids,
    tool names and ok flags stay, which is what editing and troubleshooting need.
    """
    chapters = [
        {
            "id": chapter.get("id", ""),
            "title": chapter.get("title", ""),
            "cues": [
                {"tool": cue.get("tool", ""), "args": {k: _redact_value(k, v) for k, v in (cue.get("args") or {}).items()}}
                for cue in chapter.get("cues", [])
            ],
        }
        for chapter in payload.get("chapters", [])
    ]
    records = [
        {
            "chapter": record.get("chapter", ""),
            "kind": record.get("kind", ""),
            "tool": record.get("tool", ""),
            "at": record.get("at", 0),
            "ok": record.get("ok"),
            "args": {k: _redact_value(k, v) for k, v in (record.get("args") or {}).items()},
        }
        for record in payload.get("records", [])
    ]
    return {
        "note": "dictated text, credentials and URLs are redacted by default",
        "chapters": chapters,
        "records": records,
    }


def rehearsal_report(path: str = "") -> ToolResult:
    """The redacted local rehearsal timing/cue report, for editing and troubleshooting."""
    from voxa.agent.tools import demosession

    payload = demosession.session.export()
    redacted = redact_export(payload)
    text = json.dumps(redacted, indent=2)
    if path:
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as exc:
            return ToolResult.failure(f"I couldn't write the rehearsal report to {path}.", detail=str(exc))
        return ToolResult.success(f"Rehearsal report written to {path}.", detail=f"path: {path}")
    chapters = len(redacted["chapters"])
    records = len(redacted["records"])
    return ToolResult.success(
        f"Here is the redacted rehearsal report: {chapters} chapters, {records} recorded steps, "
        f"timings in seconds from the start. Dictated text, credentials and URLs are redacted.",
        detail=text,
    )


# --- the handlers and tools -------------------------------------------------------------------


def demo_health(args: dict[str, str]) -> ToolResult:
    action = args.get("action", "").strip().lower()
    refresh = (args.get("refresh") or "").strip().lower() in ("1", "true", "yes", "on")
    if action in ("", "check", "health", "preflight"):
        return check_demo_setup(refresh=refresh)
    if action == "what_happened":
        return what_happened()
    if action == "report":
        return rehearsal_report((args.get("path") or "").strip())
    if action == "invalidate":
        invalidate_probes()
        return ToolResult.success("The cached checks are cleared; the next check re-probes.")
    return ToolResult.failure("I don't know that health action.")


def demohealth_tools() -> list[Tool]:
    return [
        Tool(
            name="desktop_capabilities",
            description=(
                "What Voxa can do on this desktop right now: every registered tool, with "
                "runtime availability for the ones that need something installed."
            ),
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=capability_check,
            required=(),
        ),
        Tool(
            name="demo_health",
            description=(
                "Read-only demo health: check the setup (session, theme catalog and switcher, "
                "dictation, search, brain, voice, VLC, yt-dlp), report what happened last, "
                "export the redacted rehearsal timings, or clear the cached checks."
            ),
            parameters={
                "action": "check (default), what_happened, report or invalidate",
                "refresh": "for check: 1 to re-run the cached checks instead of using the cache",
                "path": "for report: a file path to write the redacted JSON to",
            },
            risk=RiskLevel.READ_ONLY,
            handler=demo_health,
            required=(),
        ),
    ]