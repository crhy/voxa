"""Demo capability help and health (vdemo04): availability truth, bounded probes,
cache freshness, redaction, action receipts and routing.

Every test injects fake probes, a fake action log or a fake demo session; nothing
here touches the real desktop, the real dependency probes, real speech or the
network. The production singleton and the probe cache are reset per test.
"""

from __future__ import annotations

import json
import time

import pytest

from voxa.agent import intents
from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import demohealth, demosession
from voxa.agent.tools.demohealth import (
    AVAILABLE,
    UNAVAILABLE,
    UNVERIFIED,
    Probe,
    demo_health,
    demohealth_tools,
)


class DemoSessionStub:
    """Stand-in for demosession.session so report tests never touch the real cut."""

    def __init__(self, chapters: list[dict], records: list[dict]) -> None:
        self._payload = {"finale_url": "https://youtu.be/private", "chapters": chapters, "records": records}

    def export(self) -> dict:
        return dict(self._payload)


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    demohealth.invalidate_probes()
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "actions.jsonl"))
    monkeypatch.delenv(demosession.FINALE_URL_ENV, raising=False)
    monkeypatch.setattr(demosession, "session", DemoSessionStub(chapters=[], records=[]))
    yield
    demohealth.invalidate_probes()


def _hermetic_demo_line(monkeypatch) -> None:
    """Keep the demo-cue preflight (vdemo03's, reused by health) off the real host."""
    monkeypatch.setattr("voxa.agent.player.vlc_variant", lambda: "flatpak")
    monkeypatch.setattr(
        "voxa.agent.tools.desktoptheme.load_catalog", lambda: [{"id": "linux-dark", "name": "Dark"}]
    )


# --- mixed availability ------------------------------------------------------------------


def test_health_separates_available_unavailable_and_unverified(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(
        demohealth,
        "HEALTH_CHECKS",
        (
            ("ok", "Good check", lambda: Probe(AVAILABLE, "all good")),
            ("gap", "Missing check", lambda: Probe(UNAVAILABLE, "not installed", "install it")),
            ("unknown", "Unclear check", lambda: Probe(UNVERIFIED, "cannot be known offline")),
        ),
    )
    result = demo_health({"action": "check"})
    assert result.ok
    assert "Good check: available — all good" in result.detail
    assert "Missing check: unavailable — not installed" in result.detail
    assert "Unclear check: unverified — cannot be known offline" in result.detail
    assert "install it" in result.detail
    assert "1 of 3 checks are available" in result.speech
    assert "1 are missing and can be fixed" in result.speech
    assert "1 are unverified" in result.speech


def test_health_says_nothing_was_touched_and_lists_fixes(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(
        demohealth,
        "HEALTH_CHECKS",
        (("gap", "Missing check", lambda: Probe(UNAVAILABLE, "gone", "reinstall it")),),
    )
    result = demo_health({"action": "check"})
    assert "read-only — nothing was touched" in result.speech
    assert "Fixes:" in result.detail
    assert "Missing check: reinstall it" in result.detail


def test_a_broken_check_is_unverified_and_never_a_crash(monkeypatch):
    _hermetic_demo_line(monkeypatch)

    def explode() -> Probe:
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(demohealth, "HEALTH_CHECKS", (("boom", "Broken check", explode),))
    result = demo_health({"action": "check"})
    assert result.ok
    assert "Broken check: unverified" in result.detail
    assert "could not run" in result.detail
    assert "available" not in result.detail.split("Broken check")[1].split("\n")[0]


# --- offline and slow probes: bounded timing -------------------------------------------------


def test_a_slow_check_is_abandoned_bounded_and_reported_unverified(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(demohealth, "PROBE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(
        demohealth,
        "HEALTH_CHECKS",
        (("slow", "Slow check", lambda: (time.sleep(2), Probe(AVAILABLE, "late"))[1]),),
    )
    started = time.monotonic()
    result = demo_health({"action": "check"})
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert "Slow check: unverified" in result.detail
    assert "did not finish in time" in result.detail


def test_the_whole_health_report_stays_bounded_with_a_hung_check(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(demohealth, "PROBE_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(
        demohealth,
        "HEALTH_CHECKS",
        tuple(
            (f"c{i}", f"Check {i}", lambda: (time.sleep(2), Probe(AVAILABLE, "x"))[1]) for i in range(3)
        ),
    )
    started = time.monotonic()
    result = demo_health({"action": "check"})
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert result.ok


# --- cache freshness and invalidation --------------------------------------------------------


def test_probe_results_are_cached_until_the_ttl_expires(monkeypatch):
    calls = {"n": 0}

    def run() -> Probe:
        calls["n"] += 1
        return Probe(AVAILABLE, f"run {calls['n']}")

    monkeypatch.setattr(demohealth, "PROBE_CACHE_TTL_SECONDS", 10.0)
    now = [1000.0]
    monkeypatch.setattr(demohealth, "_clock", lambda: now[0])
    first = demohealth.probe("k", run)
    second = demohealth.probe("k", run)
    assert calls["n"] == 1
    assert first.detail == "run 1" and second.detail == "run 1"
    now[0] += 11.0
    third = demohealth.probe("k", run)
    assert calls["n"] == 2
    assert third.detail == "run 2"


def test_refresh_reprobes_instead_of_using_the_cache(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    calls = {"n": 0}

    def run() -> Probe:
        calls["n"] += 1
        return Probe(AVAILABLE, f"run {calls['n']}")

    monkeypatch.setattr(demohealth, "HEALTH_CHECKS", (("c", "Check", run),))
    demo_health({"action": "check"})
    demo_health({"action": "check"})
    assert calls["n"] == 1
    demo_health({"action": "check", "refresh": "1"})
    assert calls["n"] == 2


def test_invalidate_action_clears_the_cache(monkeypatch):
    calls = {"n": 0}

    def run() -> Probe:
        calls["n"] += 1
        return Probe(AVAILABLE, "fresh")

    demohealth.probe("k", run)
    result = demo_health({"action": "invalidate"})
    assert result.ok
    assert "cleared" in result.speech
    demohealth.probe("k", run)
    assert calls["n"] == 2


# --- secret redaction ------------------------------------------------------------------------


def test_the_rehearsal_report_redacts_text_credentials_and_urls():
    payload = {
        "finale_url": "https://youtu.be/private?token=abc123",
        "chapters": [
            {
                "id": "finale",
                "title": "Finale",
                "cues": [{"tool": "play_video", "args": {"query": "https://youtu.be/private", "player": "vlc"}}],
            },
            {
                "id": "dictation",
                "title": "Dictation",
                "cues": [{"tool": "type_text", "args": {"text": "my dictated secret", "action": "start"}}],
            },
        ],
        "records": [
            {
                "chapter": "dictation",
                "title": "Dictation",
                "kind": "cue",
                "tool": "type_text",
                "args": {"text": "my dictated secret", "url": "https://example.com/private"},
                "at": 3.2,
                "ok": True,
                "speech": "typed my dictated secret",
            }
        ],
    }
    redacted = demohealth.redact_export(payload)
    text = json.dumps(redacted)
    assert "private" not in text
    assert "my dictated secret" not in text
    assert "token=abc123" not in text
    assert "finale_url" not in redacted
    record = redacted["records"][0]
    assert record["args"]["text"] == "[redacted]"
    assert record["args"]["url"] == "[redacted]"
    assert "speech" not in record
    assert record["at"] == 3.2
    assert record["ok"] is True
    assert record["tool"] == "type_text"
    assert redacted["chapters"][0]["cues"][0]["args"]["player"] == "vlc"
    assert redacted["chapters"][1]["cues"][0]["args"]["action"] == "start"


def test_rehearsal_report_says_what_is_redacted(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(
        demosession,
        "session",
        DemoSessionStub(chapters=[{"id": "c", "title": "C", "cues": []}], records=[]),
    )
    result = demo_health({"action": "report"})
    assert result.ok
    assert "redacted" in result.speech
    payload = json.loads(result.detail)
    assert payload["note"]


def test_rehearsal_report_can_be_written_to_a_path(tmp_path, monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(
        demosession,
        "session",
        DemoSessionStub(chapters=[{"id": "c", "title": "C", "cues": []}], records=[]),
    )
    out = tmp_path / "report.json"
    result = demo_health({"action": "report", "path": str(out)})
    assert result.ok
    assert result.speech == f"Rehearsal report written to {out}."
    assert json.loads(out.read_text(encoding="utf-8"))["chapters"][0]["id"] == "c"


def test_rehearsal_report_reports_an_unwritable_path(tmp_path, monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(
        demosession,
        "session",
        DemoSessionStub(chapters=[], records=[]),
    )
    result = demo_health({"action": "report", "path": str(tmp_path / "missing" / "r.json")})
    assert not result.ok
    assert "couldn't write" in result.speech


# --- accurate tool help ------------------------------------------------------------------------


def test_capabilities_list_every_registered_tool(monkeypatch):
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "theme_catalog", lambda: Probe(AVAILABLE, "14 themes"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "dictation", lambda: Probe(AVAILABLE, "xdotool"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "search", lambda: Probe(AVAILABLE, "duckduckgo"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "vlc", lambda: Probe(AVAILABLE, "VLC flatpak"))
    from voxa.agent.tools import default_registry

    names = default_registry().names()
    result = demohealth.capability_check()
    assert result.ok
    listed = {line.split(":", 1)[0] for line in result.detail.splitlines() if ":" in line}
    assert set(names) <= listed
    assert f"desktop_capabilities: available" in result.detail
    assert "voxa_help: available" in result.detail


def test_capabilities_mark_a_blocked_tool_unavailable_with_its_fix(monkeypatch):
    monkeypatch.setitem(
        demohealth.PROBE_RUNNERS,
        "theme_catalog",
        lambda: Probe(UNAVAILABLE, "the theme catalog is missing", "install the Spaced themes package"),
    )
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "dictation", lambda: Probe(AVAILABLE, "xdotool"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "search", lambda: Probe(AVAILABLE, "duckduckgo"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "vlc", lambda: Probe(AVAILABLE, "VLC flatpak"))
    result = demohealth.capability_check()
    assert result.ok
    assert "theme_tour: unavailable — the theme catalog is missing" in result.detail
    assert "change_theme: unavailable — the theme catalog is missing" in result.detail
    assert "Fix: install the Spaced themes package" in result.detail
    assert "2 need something installed: change_theme, theme_tour" in result.speech
    assert "type_text: available" in result.detail


def test_capabilities_note_a_partial_loss_instead_of_a_false_unavailable(monkeypatch):
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "theme_catalog", lambda: Probe(AVAILABLE, "x"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "dictation", lambda: Probe(AVAILABLE, "xdotool"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "search", lambda: Probe(AVAILABLE, "duckduckgo"))
    monkeypatch.setitem(
        demohealth.PROBE_RUNNERS,
        "vlc",
        lambda: Probe(UNAVAILABLE, "VLC is not installed, so the verified finale cannot play in VLC"),
    )
    result = demohealth.capability_check()
    assert result.ok
    # play_video still works through the browser: a note, never a false "unavailable".
    assert "play_video: available" in result.detail
    assert "play_video: unavailable" not in result.detail
    assert "VLC is not installed" in result.detail


def test_capabilities_never_claim_available_when_a_dependency_is_missing(monkeypatch):
    monkeypatch.setitem(
        demohealth.PROBE_RUNNERS, "theme_catalog", lambda: Probe(UNAVAILABLE, "missing", "fix")
    )
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "dictation", lambda: Probe(UNAVAILABLE, "missing", "fix"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "search", lambda: Probe(AVAILABLE, "ok"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "vlc", lambda: Probe(AVAILABLE, "ok"))
    result = demohealth.capability_check()
    lines = [line for line in result.detail.splitlines() if line.startswith(("theme_tour:", "change_theme:", "type_text:"))]
    assert lines
    assert all("unavailable" in line for line in lines)
    assert "3 need something installed" in result.speech


def test_unverified_dependency_status_stays_unverified(monkeypatch):
    monkeypatch.setitem(
        demohealth.PROBE_RUNNERS, "theme_catalog", lambda: Probe(UNVERIFIED, "could not be checked")
    )
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "dictation", lambda: Probe(AVAILABLE, "xdotool"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "search", lambda: Probe(AVAILABLE, "ok"))
    monkeypatch.setitem(demohealth.PROBE_RUNNERS, "vlc", lambda: Probe(AVAILABLE, "ok"))
    result = demohealth.capability_check()
    assert "theme_tour: unverified — could not be checked" in result.detail
    assert "change_theme: unverified" in result.detail
    assert "theme_tour: available" not in result.detail


# --- "what happened?" receipts -------------------------------------------------------------------


def test_what_happened_reports_the_last_action_with_elapsed_and_outcome():
    ActionLog().append(
        ActionRecord(time="t", heard="play music", route="tool", tool="play_music", ok=True, speech="Playing.", ms=2500)
    )
    result = demo_health({"action": "what_happened"})
    assert result.ok
    assert "play music" in result.speech
    assert "Playing." in result.speech
    assert "2.5 seconds" in result.speech
    assert "Nothing was retried" in result.speech


def test_what_happened_reports_cancellation():
    ActionLog().append(
        ActionRecord(time="t", heard="stop the demo", route="tool", tool="demo_session", ok=False, detail="cancelled", ms=100)
    )
    result = demo_health({"action": "what_happened"})
    assert result.ok
    assert "cancelled" in result.speech


def test_what_happened_reports_an_unfinished_record_honestly():
    ActionLog().append(ActionRecord(time="t", heard="open app", route="model", ok=None, ms=0))
    result = demo_health({"action": "what_happened"})
    assert result.ok
    assert "no result was recorded yet" in result.speech


def test_what_happened_on_an_empty_log_says_so():
    result = demo_health({"action": "what_happened"})
    assert result.ok
    assert "empty" in result.speech


def test_what_happened_never_writes_and_never_retries(tmp_path):
    path = tmp_path / "actions.jsonl"
    log = ActionLog(path=path)
    log.append(ActionRecord(time="t", heard="delete file", route="tool", tool="trash_file", ok=False, detail="nope", ms=50))
    before = path.read_text(encoding="utf-8")
    demo_health({"action": "what_happened"})
    assert path.read_text(encoding="utf-8") == before


# --- health reuses vdemo03's preflight -------------------------------------------------------------


def test_health_reuses_the_demo_preflight_and_reports_its_gaps(monkeypatch):
    monkeypatch.setattr("voxa.agent.player.vlc_variant", lambda: None)
    monkeypatch.setattr(
        "voxa.agent.tools.desktoptheme.load_catalog", lambda: [{"id": "linux-dark", "name": "Dark"}]
    )
    monkeypatch.setattr(demohealth, "HEALTH_CHECKS", ())
    result = demo_health({"action": "check"})
    assert result.ok
    assert "Demo chapters:" in result.detail
    assert "VLC isn't installed" in result.detail


def test_health_reports_the_demo_ready_when_everything_is_there(monkeypatch):
    _hermetic_demo_line(monkeypatch)
    monkeypatch.setattr(demohealth, "HEALTH_CHECKS", ())
    result = demo_health({"action": "check"})
    assert result.ok
    assert "Demo chapters: ready" in result.detail


# --- handler dispatch, registration and routing ------------------------------------------------------


def test_unknown_health_action_is_refused():
    result = demo_health({"action": "explode"})
    assert not result.ok
    assert "don't know" in result.speech


def test_health_tools_are_registered_and_read_only():
    from voxa.agent.tools import default_registry

    registry = default_registry()
    assert "desktop_capabilities" in registry.names()
    assert "demo_health" in registry.names()
    assert registry.get("desktop_capabilities").risk == RiskLevel.READ_ONLY
    assert registry.get("demo_health").risk == RiskLevel.READ_ONLY
    assert len(demohealth_tools()) == 2


@pytest.mark.parametrize(
    ("cue", "tool", "action"),
    [
        ("what can you do on this desktop", "desktop_capabilities", ""),
        ("what can you do on this machine", "desktop_capabilities", ""),
        ("what are you able to do on this computer", "desktop_capabilities", ""),
        ("what do you do in this system", "desktop_capabilities", ""),
        ("check the demo setup", "demo_health", "check"),
        ("check the setup", "demo_health", "check"),
        ("demo health", "demo_health", "check"),
        ("demo preflight", "demo_health", "check"),
        ("is the demo setup ready", "demo_health", "check"),
        ("verify the demo setup", "demo_health", "check"),
        ("check the demo setup again", "demo_health", "check"),
        ("re-check the demo setup", "demo_health", "check"),
        ("clear the checks", "demo_health", "invalidate"),
        ("forget the cached checks", "demo_health", "invalidate"),
        ("what happened", "demo_health", "what_happened"),
        ("what just happened", "demo_health", "what_happened"),
        ("what did you do", "demo_health", "what_happened"),
        ("what did you just do", "demo_health", "what_happened"),
        ("what happened with the demo", "demo_health", "what_happened"),
        ("show the rehearsal report", "demo_health", "report"),
        ("rehearsal report", "demo_health", "report"),
        ("cue report", "demo_health", "report"),
        ("show the cue timings", "demo_health", "report"),
        ("rehearsal timings", "demo_health", "report"),
    ],
)
def test_router_sends_help_cues_to_the_right_tools(cue, tool, action):
    result = intents.route(cue)
    assert result is not None and result.tool == tool, f"{cue!r} did not reach {tool}"
    if action:
        assert result.args.get("action") == action


def test_recheck_cues_force_a_refresh_and_clear_cues_invalidate():
    result = intents.route("check the demo setup again")
    assert result is not None and result.tool == "demo_health"
    assert result.args.get("action") == "check" and result.args.get("refresh") == "1"
    result = intents.route("clear the checks")
    assert result is not None and result.tool == "demo_health"
    assert result.args.get("action") == "invalidate"


def test_bare_help_still_goes_to_the_fixed_overview():
    result = intents.route("what can you do")
    assert result is not None and result.tool == "voxa_help"


def test_rehearse_the_demo_still_goes_to_the_demo_runner():
    result = intents.route("rehearse the demo")
    assert result is not None and result.tool == "demo_session"
    assert result.args.get("action") == "rehearse"


def test_a_health_cue_never_launches_anything(monkeypatch):
    """The preflight is read-only: no demo cue, no tool call, no desktop change."""
    _hermetic_demo_line(monkeypatch)
    launched: list[str] = []
    monkeypatch.setattr(demosession, "INVOKE", lambda name, args: launched.append(name))
    demo_health({"action": "check"})
    demo_health({"action": "report"})
    assert launched == []