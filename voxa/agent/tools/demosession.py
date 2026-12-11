"""Chapter runner for the Spaced Linux + Voxa filming demo (vdemo03).

A session walks the scenes of ``docs/demo/spaced-linux-youtube.md``. Every chapter narrates a
line and invokes already-registered tools — ``theme_tour``, ``compiz_control``, ``open_app``,
``file_dialog``, ``open_url``, ``web_search``, ``play_video`` — through the router's registry, so
no second planner exists and no capability is claimed that the registry does not have.

Rules kept from the audit:

- Nothing is narrated as done before its tool reports success; a failed cue ends the session,
  so the demo never advances past a step that did not work.
- Cancellation (``stop``/``restore``, and the end of a timed run) abandons pending narration,
  completion waits and the media verification, and puts the desktop theme back when the demo
  started the theme tour.
- ``pause`` and ``stop`` never queue behind a running chapter: they set flags the chapter loop
  checks between cues and inside every wait, so the operator stays responsive during narration.
- ``rehearse`` renders the whole cut read-only — dependency checks and estimated timings, no
  desktop side effects — and ``cues`` exports the measured chapter timings for editing.

Controls: ``start``, ``next``, ``back``, ``pause``, ``resume``, ``stop``, ``repeat``,
``restore``, ``rehearse``, ``status``, ``cues``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import themetour

log = logging.getLogger("voxa.agent.tools.demosession")

# Set by the window so a timed session's narration is actually heard. It returns an Event that
# is set when the spoken line finishes or errors; None means "no completion signal". In tests
# and headless runs SPEAK is None and narration is only logged. Note: a stopped or replaced
# utterance never fires on_done (voxa/speech.py), so every narration wait is bounded.
SPEAK: Callable[[str], threading.Event | None] | None = None
# Set by the window to the registry call, so cues run the real tools. Tests pass an invoke
# straight to DemoSession or patch INVOKE.
INVOKE: Callable[[str, dict[str, str]], ToolResult] | None = None

# Bounded waits. The narration cap exists because speech can be stopped without any signal;
# the completion cap bounds a chapter that never settles (a hung theme tour, for example).
NARRATION_TIMEOUT_SECONDS = 45.0
CHAPTER_POLL_SECONDS = 0.05
COMPLETION_TIMEOUT_SECONDS = 600.0

# The finale URL is the operator's choice and is never invented: it comes from the start cue's
# url argument or this environment variable.
FINALE_URL_ENV = "VOXA_DEMO_YOUTUBE_URL"


@dataclass(frozen=True, slots=True)
class Cue:
    """One registered tool invocation inside a chapter."""

    tool: str
    args: dict[str, str]


@dataclass(frozen=True, slots=True)
class Chapter:
    id: str
    title: str
    narration: str = ""
    cues: tuple[Cue, ...] = ()
    # Timed mode only: wait until this is True before the next chapter starts.
    completion: Callable[[], bool] | None = None
    # Returns a reason to refuse the chapter ("" = fine). Checked before any cue runs.
    guard: Callable[[], str] | None = None


def _invoke_registered(name: str, args: dict[str, str]) -> ToolResult:
    if INVOKE is None:
        return ToolResult.failure("The demo session isn't wired to the tool registry yet.")
    return INVOKE(name, args)


def _tool_names() -> list[str]:
    from voxa.agent.tools import default_registry

    return default_registry().names()


def _narration_seconds(chapter: Chapter) -> float:
    return len(chapter.narration.split()) / 2.5


class DemoSession:
    """The demo state. One module-level instance; tests construct their own."""

    def __init__(
        self,
        chapters: list[Chapter] | None = None,
        invoke: Callable[[str, dict[str, str]], ToolResult] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._resume = threading.Event()
        self._thread: threading.Thread | None = None
        self._custom_chapters = chapters is not None
        self.chapters = list(chapters) if chapters is not None else default_chapters()
        self._invoke = invoke or _invoke_registered
        self.active = False
        self.started = False
        self.paused = False
        self.finished = False
        self.timed = False
        self.position = -1
        self.records: list[dict] = []
        self.finale_url = ""
        self._started_at = 0.0
        self._tour_started = False

    # --- lifecycle ---------------------------------------------------------------

    def halt(self) -> None:
        """Cancel pending waits and wind the timed thread down. No desktop change happens here."""
        self._cancel.set()
        self._resume.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(1.0)
        self._thread = None
        self.active = False

    def _finish(self) -> str:
        """End the session and put the desktop back. Returns the restore line when the demo
        started the theme tour (its recorded snapshot goes back); "" otherwise."""
        self.halt()
        speech = ""
        if self._tour_started:
            self._tour_started = False
            restore = self._invoke("theme_tour", {"action": "restore"})
            speech = restore.speech
            if not restore.ok:
                log.warning("demo restore did not complete: %s", restore.speech)
        return speech

    def start(self, url: str = "", auto: bool = False) -> ToolResult:
        self.halt()
        if not self._custom_chapters:
            self.chapters = default_chapters(url.strip())
        self.finale_url = url.strip()
        self.paused = False
        self.finished = False
        self.position = -1
        self.records = []
        self._tour_started = False
        self.timed = auto
        self.started = True
        self.active = True
        self._started_at = time.monotonic()
        self._cancel.clear()
        self._resume.clear()
        if not self.chapters:
            return ToolResult.failure("The demo has no chapters.")
        if auto:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
            self._thread = threading.Thread(target=self._run_auto, name="demo-session", daemon=True)
            self._thread.start()
            return ToolResult.success(
                f"The demo: {len(self.chapters)} chapters, running by itself. Starting with {self.chapters[0].title}."
            )
        return self._run_chapter(0, timed=False)

    def stop(self) -> ToolResult:
        if not self.started:
            return ToolResult.success("The demo isn't running.")
        self.started = False
        restore_speech = self._finish()
        self.finished = True
        if restore_speech:
            return ToolResult.success(f"Demo stopped. {restore_speech}")
        return ToolResult.success("Demo stopped.")

    def restore(self) -> ToolResult:
        if not self.started and not self._tour_started:
            return ToolResult.success("The demo didn't change the desktop, so there's nothing to put back.")
        self.started = False
        restore_speech = self._finish()
        self.finished = True
        return ToolResult.success(restore_speech or "The demo's desktop changes are back.")

    def pause(self) -> ToolResult:
        if not self.started:
            return ToolResult.failure("The demo isn't running.")
        if self.paused:
            return ToolResult.success("The demo is already paused.")
        self.paused = True
        return ToolResult.success("Demo paused.")

    def resume(self) -> ToolResult:
        if not self.started:
            return ToolResult.failure("The demo isn't running.")
        if not self.paused:
            return ToolResult.success("The demo is already running.")
        self.paused = False
        self._resume.set()
        return ToolResult.success("Demo resumed.")

    # --- pacing (manual mode only) -------------------------------------------------

    def next(self) -> ToolResult:
        return self._user_step(1)

    def back(self) -> ToolResult:
        return self._user_step(-1)

    def repeat(self) -> ToolResult:
        if not self.started:
            return ToolResult.failure("The demo isn't running. Say start the demo.")
        if self.timed:
            return ToolResult.success(
                "The demo is running by itself. Say pause the demo to hold it or stop the demo to end it."
            )
        if self.paused:
            return ToolResult.success("The demo is paused. Say resume the demo.")
        if self.position < 0:
            return ToolResult.success("The demo hasn't started a chapter yet. Say next scene.")
        with self._lock:
            return self._run_chapter(self.position, timed=False)

    def _user_step(self, delta: int) -> ToolResult:
        if not self.started:
            return ToolResult.failure("The demo isn't running. Say start the demo.")
        if self.timed:
            return ToolResult.success(
                "The demo is running by itself. Say pause the demo to hold it or stop the demo to end it."
            )
        if self.paused:
            return ToolResult.success("The demo is paused. Say resume the demo.")
        with self._lock:
            return self._advance(delta)

    def _advance(self, delta: int) -> ToolResult:
        current = self.chapters[self.position]
        if current.completion is not None and not current.completion():
            # Never advance past a chapter whose work has not settled.
            return ToolResult.success(
                f"The {current.title} chapter is still running. Wait for it to finish, "
                f"or say stop the demo to end it."
            )
        index = self.position + delta
        if delta > 0 and index >= len(self.chapters):
            self.started = False
            restore_speech = self._finish()
            self.finished = True
            if restore_speech:
                return ToolResult.success(f"That's the whole demo. {restore_speech}")
            return ToolResult.success("That's the whole demo.")
        if index < 0:
            return ToolResult.success("That's the first chapter.")
        return self._run_chapter(index, timed=False)

    # --- the chapter loop -----------------------------------------------------------

    def _run_chapter(self, index: int, timed: bool) -> ToolResult:
        chapter = self.chapters[index]
        self.position = index
        if chapter.guard is not None:
            reason = chapter.guard()
            if reason:
                self.started = False
                self._finish()
                self.finished = True
                return ToolResult.failure(reason)
        speech_parts: list[str] = []
        if chapter.narration:
            self._record("narration", chapter, True, chapter.narration)
            if timed:
                if not self._narrate(chapter.narration):
                    return ToolResult.success("")  # cancelled while the line was being spoken
            else:
                speech_parts.append(chapter.narration)
        for cue in chapter.cues:
            if self._cancel.is_set():
                return ToolResult.success("")
            result = self._invoke(cue.tool, dict(cue.args))
            self._record("cue", chapter, result.ok, result.speech, cue.tool, dict(cue.args))
            if not result.ok:
                # An honest failure ends the session: never advance past a cue that didn't work.
                self.started = False
                self._finish()
                self.finished = True
                return ToolResult.failure(result.speech or f"The {chapter.title} step didn't work.")
            if cue.tool == "theme_tour" and cue.args.get("action") == "start":
                self._tour_started = True
            if result.speech:
                if timed:
                    if not self._narrate(result.speech):
                        return ToolResult.success("")
                else:
                    speech_parts.append(result.speech)
        if timed and chapter.completion is not None:
            if not self._wait_for_completion(chapter):
                if self._cancel.is_set():
                    return ToolResult.success("")
                self.started = False
                self._finish()
                self.finished = True
                return ToolResult.failure(f"The {chapter.title} chapter did not finish in time.")
        if not timed:
            return ToolResult.success(
                " ".join(part for part in speech_parts if part), detail=f"chapter: {chapter.id}"
            )
        return ToolResult.success("", detail=f"chapter: {chapter.id}")

    def _run_auto(self) -> None:
        index = 0
        while index < len(self.chapters) and not self._cancel.is_set():
            if self.paused:
                if self._resume.wait(0.25):
                    self._resume.clear()
                continue
            result = self._run_chapter(index, timed=True)
            if not result.ok:
                break  # the chapter already ended the session and reported the failure
            index += 1
        if index >= len(self.chapters) and not self._cancel.is_set():
            self.started = False
            self.finished = True
            if SPEAK is not None:
                SPEAK("That's the whole demo.")
            self._finish()

    def _narrate(self, text: str) -> bool:
        """Speak one line and wait (bounded) for it to finish. False only when cancelled.

        A stopped or replaced utterance never fires its completion event, so a line that gets
        no signal still releases the chapter after the bounded wait instead of hanging.
        """
        if SPEAK is None:
            log.info("demo narration: %s", text)
            return not self._cancel.is_set()
        done = SPEAK(text)
        if done is None:
            return not self._cancel.is_set()
        deadline = time.monotonic() + NARRATION_TIMEOUT_SECONDS
        while not done.wait(CHAPTER_POLL_SECONDS):
            if self._cancel.is_set():
                return False
            if time.monotonic() >= deadline:
                log.info("demo narration got no completion signal: %s", text)
                return True
        return not self._cancel.is_set()

    def _wait_for_completion(self, chapter: Chapter) -> bool:
        """Wait (bounded, cancel-aware) until the chapter's work has settled."""
        deadline = time.monotonic() + COMPLETION_TIMEOUT_SECONDS
        while chapter.completion is not None and not chapter.completion():
            if self._cancel.is_set():
                return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(CHAPTER_POLL_SECONDS)
        return True

    def _record(
        self,
        kind: str,
        chapter: Chapter,
        ok: bool,
        speech: str,
        tool: str = "",
        args: dict[str, str] | None = None,
    ) -> None:
        self.records.append(
            {
                "chapter": chapter.id,
                "title": chapter.title,
                "kind": kind,
                "tool": tool,
                "args": args or {},
                "at": round(time.monotonic() - self._started_at, 2),
                "ok": ok,
                "speech": speech,
            }
        )

    # --- reports ---------------------------------------------------------------------

    def status(self) -> ToolResult:
        if not self.started:
            return ToolResult.success("The demo isn't running.")
        if 0 <= self.position < len(self.chapters):
            chapter = self.chapters[self.position]
            where = f"Chapter {self.position + 1} of {len(self.chapters)}: {chapter.title}."
        else:
            where = "The demo is starting."
        state = "paused" if self.paused else ("running by itself" if self.timed else "waiting for you")
        return ToolResult.success(f"{where} {state}.")

    def export(self) -> dict:
        """The measured cue timings and the chapter list, for the editing pass."""
        return {
            "finale_url": self.finale_url,
            "chapters": [
                {
                    "id": chapter.id,
                    "title": chapter.title,
                    "cues": [{"tool": cue.tool, "args": dict(cue.args)} for cue in chapter.cues],
                }
                for chapter in self.chapters
            ],
            "records": list(self.records),
        }


def demo_session(args: dict[str, str]) -> ToolResult:
    action = args.get("action", "").strip().lower()
    if action == "start":
        url = (args.get("url") or os.environ.get(FINALE_URL_ENV, "")).strip()
        auto = (args.get("auto") or "").strip().lower() in ("1", "true", "yes", "on", "by itself", "automatically")
        return session.start(url=url, auto=auto)
    if action == "next":
        return session.next()
    if action == "back":
        return session.back()
    if action == "pause":
        return session.pause()
    if action == "resume":
        return session.resume()
    if action == "stop":
        return session.stop()
    if action == "repeat":
        return session.repeat()
    if action == "restore":
        return session.restore()
    if action == "status":
        return session.status()
    if action == "rehearse":
        return _rehearse((args.get("url") or os.environ.get(FINALE_URL_ENV, "")).strip())
    if action == "cues":
        payload = json.dumps(session.export(), indent=2)
        path = (args.get("path") or "").strip()
        if path:
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(payload)
            except OSError as exc:
                return ToolResult.failure(f"I couldn't write the cue timings to {path}.", detail=str(exc))
            return ToolResult.success(f"Cue timings written to {path}.", detail=f"path: {path}")
        return ToolResult.success("Here are the cue timings.", detail=payload)
    return ToolResult.failure("I don't know that demo control.")


def _rehearse(url: str) -> ToolResult:
    """Render the whole cut read-only: every dependency the chapters need, and estimated
    timings. Nothing on the desktop is touched and no cue runs."""
    chapters = default_chapters(url)
    names = _tool_names()
    lines: list[str] = []
    gaps: list[str] = []
    narration_seconds = 0.0
    tour_seconds = 0.0
    for chapter in chapters:
        problems: list[str] = []
        if chapter.guard is not None:
            reason = chapter.guard()
            if reason:
                problems.append(reason)
        for cue in chapter.cues:
            problems.extend(_cue_dependencies(cue, names))
        narration_seconds += _narration_seconds(chapter)
        for cue in chapter.cues:
            if cue.tool == "theme_tour" and cue.args.get("action") == "start":
                from voxa.agent.tools.desktoptheme import load_catalog

                catalog = load_catalog() or []
                dwell = float(cue.args.get("dwell") or 0)
                tour_seconds += len(catalog) * dwell
        state = "ready" if not problems else "missing: " + "; ".join(problems)
        if problems:
            gaps.append(f"{chapter.title} ({'; '.join(problems)})")
        lines.append(f"{chapter.id}: {state}")
    speech = (
        f"Rehearsal only — nothing has been touched. {len(chapters)} chapters, "
        f"about {narration_seconds / 60:.1f} minutes of narration"
        + (f" plus about {tour_seconds / 60:.1f} minutes of theme tour" if tour_seconds else "")
        + ". "
    )
    if gaps:
        speech += f"Missing: {'; '.join(gaps)}."
    else:
        speech += "Everything the demo needs is in place."
    return ToolResult.success(speech, detail="\n".join(lines))


def tool_problems(tool: str, args: dict[str, str], names: list[str]) -> list[str]:
    """The dependency problems one cue would hit — vdemo03's preflight.

    Public so the health check (demohealth) reuses exactly these dependency checks
    instead of keeping a second copy of them.
    """
    problems: list[str] = []
    if tool not in names:
        return [f"{tool} isn't registered"]
    if tool == "play_video" and args.get("player") == "vlc":
        from voxa.agent.player import vlc_variant

        if vlc_variant() is None:
            problems.append("VLC isn't installed (Flatpak org.videolan.VLC or a native vlc)")
    if tool == "theme_tour" and args.get("action") == "start":
        from voxa.agent.tools.desktoptheme import load_catalog

        catalog = load_catalog()
        if catalog is None:
            problems.append("the theme catalog is missing")
        elif not catalog:
            problems.append("the theme catalog is empty")
    return problems


def demo_cue_problems(finale_url: str = "") -> list[str]:
    """Every dependency problem the demo's own chapters would hit, deduplicated."""
    names = _tool_names()
    problems: set[str] = set()
    for chapter in default_chapters(finale_url):
        for cue in chapter.cues:
            problems.update(tool_problems(cue.tool, dict(cue.args), names))
    return sorted(problems)


def _cue_dependencies(cue: Cue, names: list[str]) -> list[str]:
    return tool_problems(cue.tool, dict(cue.args), names)


def default_chapters(finale_url: str = "") -> list[Chapter]:
    """The filming script's main cut, one chapter per scene (docs/demo/spaced-linux-youtube.md §6).

    Narration is the script's own lines, trimmed to what stays true on screen: no theme count is
    hardcoded (the tour reads the runtime catalog), and no capability label appears that
    docs/CAPABILITIES.md does not carry. Scenes the operator opens by hand (Welcome, Bazaar,
    Update, GPU Manager) are narration-only chapters; dictation itself is a mode the operator
    drives during its chapter, not a cue.
    """

    def finale_guard() -> str:
        if not finale_url:
            return "No finale video URL is set. Start the demo with a url, or set VOXA_DEMO_YOUTUBE_URL."
        return ""

    return [
        Chapter(
            "cold-open",
            "Cold open",
            narration=(
                "This is Spaced Linux. And this is Voxa — for the next eleven minutes she drives "
                "the whole desktop. Speech recognition, the model and your files stay on this machine."
            ),
        ),
        Chapter(
            "about",
            "What Spaced Linux is",
            narration=(
                "A complete desktop built on Devuan, MATE and Compiz. It starts with sysvinit — "
                "there is no systemd anywhere in it. System packages come from a signed APT "
                "repository; desktop apps come from Flatpak."
            ),
        ),
        Chapter(
            "themes",
            "Theme tour",
            narration=(
                "One choice coordinates the whole desktop — the GTK theme, the icons, the window "
                "frames, the cursor, the wallpaper, the panel layout and the dock."
            ),
            cues=(Cue("theme_tour", {"action": "start", "dwell": "13"}),),
            completion=lambda: not themetour.tour.active,
        ),
        Chapter(
            "compiz",
            "Compiz cube and zoom",
            narration=(
                "The cube's faces are the workspaces — four across, one below. Workspace "
                "navigation itself is a keyboard thing here; the cube is the voice-driven part."
            ),
            cues=(
                Cue("compiz_control", {"action": "cube_right"}),
                Cue("compiz_control", {"action": "cube_left"}),
                Cue("compiz_control", {"action": "zoom_in"}),
                Cue("compiz_control", {"action": "zoom_out"}),
                Cue("compiz_control", {"action": "zoom_reset"}),
            ),
        ),
        Chapter(
            "welcome-bazaar",
            "Welcome, Bazaar, catalog",
            narration=(
                "System packages come from the signed APT repository. Apps come from Flatpak — "
                "Bazaar is one window for both, and Voxa can drive it by voice when you want her to."
            ),
            cues=(
                Cue("open_app", {"name": "Spaced Linux Welcome"}),
                Cue("open_app", {"name": "Spaced Bazaar"}),
            ),
        ),
        Chapter(
            "update-gpu",
            "Update, recovery, GPU Manager",
            narration=(
                "One window for the system and every app. A GPU change is a trial: after the "
                "reboot you confirm it within three minutes, and if you do not, a boot service "
                "puts the old configuration back by itself."
            ),
            cues=(
                Cue("open_app", {"name": "Spaced Update"}),
                Cue("open_app", {"name": "GPU Manager"}),
            ),
        ),
        Chapter(
            "dictation",
            "Dictation into a fresh document",
            narration=(
                "Now a document typed by voice: say start dictation, then speak. Punctuation, "
                "corrections and stop are all spoken too."
            ),
            cues=(
                Cue("open_app", {"name": "Pluma"}),
                Cue("file_dialog", {"action": "new"}),
            ),
        ),
        Chapter(
            "browser",
            "The website, a search, a real result",
            narration="She drives her own browser — the same window she reads, clicks and searches in.",
            cues=(
                Cue("open_url", {"url": "https://spacedlinux.com"}),
                Cue("web_search", {"query": "Spaced Linux"}),
            ),
        ),
        Chapter(
            "finale",
            "YouTube in VLC",
            narration="And the finale — the video you picked, playing in VLC.",
            cues=(Cue("play_video", {"query": finale_url, "player": "vlc"}),),
            guard=finale_guard,
        ),
        Chapter(
            "close",
            "Close",
            narration=(
                "Spaced Linux and Voxa. Download them at spacedlinux.com. The tour you just saw "
                "ran on this machine — driven by sayings, not clicks."
            ),
        ),
    ]


# The session the voice controls drive. Built after default_chapters exists.
session = DemoSession()


def demosession_tools() -> list[Tool]:
    return [
        Tool(
            name="demo_session",
            description=(
                "Run the Spaced Linux filming demo as chapters: start it (with the finale video "
                "URL, paced by you or by itself), next/back/repeat scenes, pause, resume, stop, "
                "restore the desktop, rehearse read-only, and export the cue timings."
            ),
            parameters={
                "action": "one of start, next, back, pause, resume, stop, repeat, restore, rehearse, status, cues",
                "url": "for start and rehearse: the finale YouTube URL (or VOXA_DEMO_YOUTUBE_URL)",
                "auto": "for start: 1 to run the whole demo by itself",
                "path": "for cues: a file path to write the cue timings JSON to",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=demo_session,
            required=("action",),
        ),
    ]