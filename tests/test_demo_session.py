"""Demo chapter runner (vdemo03): pacing, honest failure, cancellation, rehearsal.

Every test drives a DemoSession built from custom chapters and a fake invoker that records
tool calls; nothing here touches the real desktop, the real registry or real speech. The
module-level session and SPEAK/INVOKE hooks are replaced per test so the production singleton
is never left half-run.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from voxa.agent import intents
from voxa.agent.result import ToolResult
from voxa.agent.tools import demosession
from voxa.agent.tools.demosession import (
    Cue,
    DemoSession,
    _rehearse,
    default_chapters,
    demo_session,
)


class FakeInvoker:
    """Records (tool, args) and answers from a per-tool table; default is an empty success."""

    def __init__(self, results: dict[str, ToolResult] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.results = dict(results or {})

    def __call__(self, name: str, args: dict[str, str]) -> ToolResult:
        self.calls.append((name, dict(args)))
        return self.results.get(name, ToolResult.success(f"{name} ran."))


@pytest.fixture(autouse=True)
def _clean_session(monkeypatch):
    monkeypatch.setattr(demosession, "SPEAK", None)
    monkeypatch.setattr(demosession, "INVOKE", None)
    monkeypatch.setattr(demosession, "session", DemoSession(chapters=[]))
    monkeypatch.delenv(demosession.FINALE_URL_ENV, raising=False)
    yield


def _simple_chapters() -> list[demosession.Chapter]:
    return [
        demosession.Chapter("one", "One", narration="First line.", cues=(Cue("open_app", {"name": "Pluma"}),)),
        demosession.Chapter("two", "Two", narration="Second line."),
        demosession.Chapter("three", "Three", narration="Last line."),
    ]


# --- manual pacing --------------------------------------------------------------------------------


def test_manual_start_runs_the_first_chapter():
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    result = session.start()
    assert result.ok
    assert result.speech == "First line. open_app ran."
    assert session.started and session.active and not session.timed
    assert session.position == 0
    assert invoker.calls == [("open_app", {"name": "Pluma"})]
    kinds = [(r["kind"], r["chapter"], r["ok"]) for r in session.records]
    assert kinds == [("narration", "one", True), ("cue", "one", True)]


def test_next_and_back_walk_the_chapters():
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    assert session.start().ok
    result = session.next()
    assert result.ok and result.speech == "Second line."
    assert session.position == 1
    result = session.back()
    assert result.ok and result.speech == "First line. open_app ran."
    assert session.position == 0
    result = session.back()
    assert result.ok
    assert result.speech == "That's the first chapter."
    assert session.position == 0


def test_next_past_the_last_chapter_ends_the_demo():
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    session.start()
    session.next()
    session.next()
    assert session.position == 2
    result = session.next()
    assert result.ok
    assert result.speech == "That's the whole demo."
    assert not session.started
    assert session.finished


def test_a_failed_cue_ends_the_session_and_nothing_advances():
    invoker = FakeInvoker({"open_app": ToolResult.failure("Pluma could not open.")})
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    result = session.start()
    assert not result.ok
    assert result.speech == "Pluma could not open."
    assert not session.started
    assert session.finished
    assert session.records[-1]["ok"] is False


def test_a_guard_refuses_the_chapter_before_any_cue_runs():
    chapters = [
        demosession.Chapter("guarded", "Guarded", narration="Never spoken.",
                            cues=(Cue("open_app", {"name": "Pluma"}),),
                            guard=lambda: "No finale video URL is set."),
    ]
    invoker = FakeInvoker()
    session = DemoSession(chapters=chapters, invoke=invoker)
    result = session.start()
    assert not result.ok
    assert result.speech == "No finale video URL is set."
    assert invoker.calls == []
    assert session.records == []  # nothing was narrated as done
    assert not session.started and session.finished


def test_manual_next_refuses_while_the_chapter_work_has_not_settled():
    settled = {"value": False}
    chapters = [
        demosession.Chapter("one", "One", narration="First.", completion=lambda: settled["value"]),
        demosession.Chapter("two", "Two", narration="Second."),
    ]
    session = DemoSession(chapters=chapters, invoke=FakeInvoker())
    session.start()
    result = session.next()
    assert result.ok
    assert "still running" in result.speech
    assert session.position == 0  # did not move
    settled["value"] = True
    result = session.next()
    assert result.ok and result.speech == "Second."
    assert session.position == 1


def test_repeat_reruns_the_current_chapter():
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    session.start()
    result = session.repeat()
    assert result.ok
    assert result.speech == "First line. open_app ran."
    assert invoker.calls == [("open_app", {"name": "Pluma"}), ("open_app", {"name": "Pluma"})]


def test_pause_holds_manual_pacing_and_resume_releases_it():
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    session.start()
    assert session.pause().speech == "Demo paused."
    assert session.pause().speech == "The demo is already paused."
    result = session.next()
    assert result.ok
    assert result.speech == "The demo is paused. Say resume the demo."
    assert session.position == 0
    assert invoker.calls == [("open_app", {"name": "Pluma"})]  # nothing moved while paused
    assert session.resume().speech == "Demo resumed."
    assert session.next().ok
    assert session.position == 1


def test_controls_before_start_are_refused():
    session = DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker())
    assert session.next().speech == "The demo isn't running. Say start the demo."
    assert session.pause().speech == "The demo isn't running."
    assert session.resume().speech == "The demo isn't running."
    assert session.stop().speech == "The demo isn't running."
    assert session.status().speech == "The demo isn't running."


def test_status_reports_position_and_state():
    session = DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker())
    session.start()
    result = session.status()
    assert result.ok
    assert result.speech == "Chapter 1 of 3: One. waiting for you."
    session.pause()
    assert session.status().speech == "Chapter 1 of 3: One. paused."


# --- the theme tour the demo may have started ------------------------------------------------------


def test_stop_restores_the_theme_when_the_demo_started_the_tour():
    invoker = FakeInvoker({"theme_tour": ToolResult.success("Back to the theme you started with.")})
    chapters = [
        demosession.Chapter("tour", "Tour", narration="Themes.",
                            cues=(Cue("theme_tour", {"action": "start", "dwell": "13"}),)),
        demosession.Chapter("after", "After", narration="After."),
    ]
    session = DemoSession(chapters=chapters, invoke=invoker)
    session.start()
    assert session._tour_started
    result = session.stop()
    assert result.ok
    assert result.speech == "Demo stopped. Back to the theme you started with."
    assert ("theme_tour", {"action": "restore"}) in invoker.calls
    assert not session.started and session.finished


def test_restore_without_the_tour_says_nothing_changed():
    session = DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker())
    result = session.restore()
    assert result.ok
    assert "nothing to put back" in result.speech
    session.start()
    result = session.restore()
    assert result.ok
    assert result.speech == "The demo's desktop changes are back."


def test_a_restore_failure_is_reported_but_still_ends_the_demo():
    calls: list[tuple[str, dict[str, str]]] = []

    def invoke(name: str, args: dict[str, str]) -> ToolResult:
        calls.append((name, dict(args)))
        if args.get("action") == "restore":
            return ToolResult.failure("I didn't record a starting theme to go back to.")
        return ToolResult.success(f"{name} ran.")

    chapters = [
        demosession.Chapter("tour", "Tour", narration="Themes.",
                            cues=(Cue("theme_tour", {"action": "start", "dwell": "13"}),)),
    ]
    session = DemoSession(chapters=chapters, invoke=invoke)
    session.start()
    result = session.stop()
    assert result.ok  # the demo ends honestly even when the restore line complains
    assert "I didn't record" in result.speech
    assert not session.started and session.finished
    assert calls[-1] == ("theme_tour", {"action": "restore"})


# --- timed mode ------------------------------------------------------------------------------------


def _spooled_speak(spoken: list[str]) -> callable:
    def speak(text: str) -> threading.Event:
        spoken.append(text)
        done = threading.Event()
        done.set()
        return done

    return speak


def test_timed_run_walks_every_chapter_by_itself(monkeypatch):
    spoken: list[str] = []
    monkeypatch.setattr(demosession, "SPEAK", _spooled_speak(spoken))
    invoker = FakeInvoker()
    chapters = [
        demosession.Chapter("one", "One", narration="First.", cues=(Cue("open_app", {"name": "Pluma"}),)),
        demosession.Chapter("two", "Two", narration="Second."),
    ]
    session = DemoSession(chapters=chapters, invoke=invoker)
    result = session.start(auto=True)
    assert result.ok
    assert result.speech == "The demo: 2 chapters, running by itself. Starting with One."
    deadline = time.monotonic() + 5.0
    while session._thread is not None and session._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.finished
    assert not session.started
    assert invoker.calls == [("open_app", {"name": "Pluma"})]
    assert spoken == ["First.", "open_app ran.", "Second.", "That's the whole demo."]


def test_timed_mode_waits_for_a_chapter_to_settle_before_advancing(monkeypatch):
    monkeypatch.setattr(demosession, "SPEAK", _spooled_speak([]))
    settled = {"value": False}
    chapters = [
        demosession.Chapter("one", "One", narration="First.", completion=lambda: settled["value"]),
        demosession.Chapter("two", "Two", narration="Second."),
    ]
    invoker = FakeInvoker()
    session = DemoSession(chapters=chapters, invoke=invoker)
    session.start(auto=True)
    deadline = time.monotonic() + 2.0
    while session.position == 0 and not settled["value"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.position == 0  # chapter one has not settled; nothing advanced
    settled["value"] = True
    deadline = time.monotonic() + 5.0
    while session._thread is not None and session._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.finished
    assert session.position == 1


def test_timed_pause_holds_the_loop_and_resume_continues(monkeypatch):
    monkeypatch.setattr(demosession, "SPEAK", _spooled_speak([]))
    invoker = FakeInvoker()
    gate = threading.Event()
    chapters = [
        demosession.Chapter("one", "One", narration="First.", completion=lambda: gate.is_set()),
        demosession.Chapter("two", "Two", narration="Second."),
        demosession.Chapter("three", "Three", narration="Third."),
    ]
    session = DemoSession(chapters=chapters, invoke=invoker)
    session.start(auto=True)
    deadline = time.monotonic() + 2.0
    while session.position != 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.position == 0  # chapter one is in its completion wait
    session.pause()  # pause never queues behind the running chapter
    gate.set()  # chapter one settles; the loop must park on the pause flag
    time.sleep(0.2)
    assert session.position == 0  # held: it did not race ahead while paused
    assert session.resume().speech == "Demo resumed."
    deadline = time.monotonic() + 5.0
    while session._thread is not None and session._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.finished


def test_stop_cancels_a_timed_run_mid_narration(monkeypatch):
    never = threading.Event()  # a stopped utterance never fires its completion (voxa/speech.py)

    def speak(text: str) -> threading.Event:
        return never

    monkeypatch.setattr(demosession, "SPEAK", speak)
    chapters = [demosession.Chapter("one", "One", narration="Long line."),
                demosession.Chapter("two", "Two", narration="Never reached.")]
    invoker = FakeInvoker()
    session = DemoSession(chapters=chapters, invoke=invoker)
    session.start(auto=True)
    deadline = time.monotonic() + 2.0
    while session.records == [] and time.monotonic() < deadline:
        time.sleep(0.02)
    session.stop()
    assert session._thread is None or not session._thread.is_alive()
    assert not session.started
    assert session.finished
    assert invoker.calls == []  # the second chapter's cues never ran


def test_a_chapter_that_never_settles_ends_the_session(monkeypatch):
    monkeypatch.setattr(demosession, "SPEAK", _spooled_speak([]))
    monkeypatch.setattr(demosession, "COMPLETION_TIMEOUT_SECONDS", 0.2)
    chapters = [demosession.Chapter("one", "One", narration="First.", completion=lambda: False)]
    session = DemoSession(chapters=chapters, invoke=FakeInvoker())
    session.start(auto=True)
    deadline = time.monotonic() + 5.0
    while session._thread is not None and session._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert session.finished
    assert not session.started
    assert any(r["kind"] == "cue" or r["kind"] == "narration" for r in session.records)


def test_manual_pacing_is_refused_while_the_demo_runs_by_itself():
    session = DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker())
    session.start(auto=True)
    deadline = time.monotonic() + 5.0
    while session._thread is not None and session._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    session.started = True  # the timed flag is what gates the refusal
    result = session.next()
    assert result.ok
    assert "running by itself" in result.speech
    assert session.repeat().speech == result.speech


# --- the handler, export and rehearsal -------------------------------------------------------------


def test_unknown_control_is_refused():
    result = demo_session({"action": "explode"})
    assert not result.ok
    assert result.speech == "I don't know that demo control."


def test_cues_exports_the_measured_timings(monkeypatch):
    invoker = FakeInvoker()
    session = DemoSession(chapters=_simple_chapters(), invoke=invoker)
    monkeypatch.setattr(demosession, "session", session)
    session.start()
    session.next()
    result = demo_session({"action": "cues"})
    assert result.ok
    payload = json.loads(result.detail)
    assert [c["id"] for c in payload["chapters"]] == ["one", "two", "three"]
    assert payload["records"][0]["chapter"] == "one"
    assert payload["records"][0]["kind"] == "narration"


def test_cues_writes_the_timings_to_a_path(tmp_path, monkeypatch):
    monkeypatch.setattr(demosession, "session", DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker()))
    out = tmp_path / "cues.json"
    result = demo_session({"action": "cues", "path": str(out)})
    assert result.ok
    assert result.speech == f"Cue timings written to {out}."
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["chapters"]) == 3


def test_cues_reports_an_unwritable_path(tmp_path, monkeypatch):
    monkeypatch.setattr(demosession, "session", DemoSession(chapters=_simple_chapters(), invoke=FakeInvoker()))
    result = demo_session({"action": "cues", "path": str(tmp_path / "missing" / "cues.json")})
    assert not result.ok
    assert "couldn't write" in result.speech


def test_start_takes_the_finale_url_from_the_environment(monkeypatch):
    monkeypatch.setenv(demosession.FINALE_URL_ENV, "https://youtu.be/finale")
    session = DemoSession()  # not custom: chapters are rebuilt from the url on start
    monkeypatch.setattr(demosession, "session", session)
    result = demo_session({"action": "start"})
    assert result.ok
    assert session.finale_url == "https://youtu.be/finale"
    finale = next(c for c in session.chapters if c.id == "finale")
    assert finale.cues[0].tool == "play_video"
    assert finale.cues[0].args == {"query": "https://youtu.be/finale", "player": "vlc"}


def _finale(finale_url: str) -> demosession.Chapter:
    return next(c for c in default_chapters(finale_url) if c.id == "finale")


def test_the_finale_chapter_never_invents_a_url():
    finale = _finale("")
    assert finale.guard is not None
    assert "No finale video URL" in finale.guard()
    assert finale.cues[0].args["query"] == ""
    with_url = _finale("https://youtu.be/x")
    assert with_url.guard() == ""
    assert with_url.cues[0].args["query"] == "https://youtu.be/x"
    assert with_url.cues[0].args["player"] == "vlc"


def test_rehearse_is_read_only_and_reports_missing_dependencies(monkeypatch):
    monkeypatch.setattr(demosession, "_tool_names", lambda: [
        "theme_tour", "compiz_control", "open_app", "file_dialog", "open_url", "web_search", "play_video",
    ])
    monkeypatch.setattr("voxa.agent.player.vlc_variant", lambda: None)
    monkeypatch.setattr("voxa.agent.tools.desktoptheme.load_catalog", lambda: [{"id": "only"}])
    result = _rehearse("")
    assert result.ok
    assert result.speech.startswith("Rehearsal only — nothing has been touched.")
    assert "10 chapters" in result.speech
    assert "No finale video URL" in result.detail
    assert "VLC isn't installed" in result.detail
    lines = result.detail.splitlines()
    assert lines[0] == "cold-open: ready"
    assert any(line.startswith("finale: missing:") for line in lines)


def test_rehearse_reports_an_everything_ready_cut(monkeypatch):
    monkeypatch.setattr(demosession, "_tool_names", lambda: [
        "theme_tour", "compiz_control", "open_app", "file_dialog", "open_url", "web_search", "play_video",
    ])
    monkeypatch.setattr("voxa.agent.player.vlc_variant", lambda: "flatpak")
    monkeypatch.setattr("voxa.agent.tools.desktoptheme.load_catalog", lambda: [{"id": "only"}])
    result = _rehearse("https://youtu.be/finale")
    assert result.ok
    assert "Everything the demo needs is in place." in result.speech
    assert "missing" not in result.detail


def test_demo_session_is_registered():
    from voxa.agent.tools import default_registry

    assert "demo_session" in default_registry().names()


# --- the production router -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cue", "action", "auto"),
    [
        ("start the demo", "start", ""),
        ("begin the demo", "start", ""),
        ("start the demo by itself", "start", "1"),
        ("start the demo on its own", "start", "1"),
        ("start the demo automatically", "start", "1"),
        ("next scene", "next", None),
        ("next chapter", "next", None),
        ("go back a scene", "back", None),
        ("back a chapter", "back", None),
        ("previous scene", "back", None),
        ("pause the demo", "pause", None),
        ("hold the demo", "pause", None),
        ("resume the demo", "resume", None),
        ("continue the demo", "resume", None),
        ("stop the demo", "stop", None),
        ("end the demo", "stop", None),
        ("cancel the demo", "stop", None),
        ("repeat the scene", "repeat", None),
        ("run that scene again", "repeat", None),
        ("restore the demo", "restore", None),
        ("rehearse the demo", "rehearse", None),
    ],
)
def test_router_sends_demo_cues_to_demo_session(cue, action, auto):
    result = intents.route(cue)
    assert result is not None and result.tool == "demo_session", f"{cue!r} did not reach demo_session"
    assert result.args["action"] == action
    if auto is not None:
        assert result.args["auto"] == auto


@pytest.mark.parametrize(
    ("cue", "tool", "args"),
    [
        ("watch https://youtu.be/x in vlc", "play_video", {"query": "https://youtu.be/x", "player": "vlc"}),
        ("play the video https://youtu.be/x in vlc", "play_video", {"query": "https://youtu.be/x", "player": "vlc"}),
        ("play the movie https://youtu.be/x in vlc", "play_video", {"query": "https://youtu.be/x", "player": "vlc"}),
        ("play https://youtu.be/x in vlc", "play_video", {"query": "https://youtu.be/x", "player": "vlc"}),
    ],
)
def test_router_sends_explicit_vlc_cues_to_play_video(cue, tool, args):
    result = intents.route(cue)
    assert result is not None and result.tool == tool, f"{cue!r} did not reach {tool}"
    assert result.args == args


def test_router_keeps_other_player_cues_out_of_the_explicit_vlc_path():
    result = intents.route("watch https://youtu.be/x")
    assert result is not None and result.tool == "play_video"
    assert "player" not in result.args
    result = intents.route("play the video https://youtu.be/x")
    assert result is not None and result.tool == "play_video"
    assert "player" not in result.args
    result = intents.route("play music in vlc")
    assert result is not None and result.tool == "play_video"
    assert result.args.get("player") == "vlc"