from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voxa.agent.actionlog import ActionLog
from voxa.agent.host import host_command
from voxa.dictation import segment_stream

from .cases import TestCase
from .config import HarnessSettings
from .grader import (
    AUDIBLE_SHARE,
    REPLY_MATCH,
    GradeResult,
    grade_logged_reply,
    grade_reply,
    keyword_grade,
    logged_speech,
    reply_match,
    spoken_words,
)
from .setup import run_setup


def _hearing():
    """The hearing suite, imported lazily: voxatest/hearing.py imports this module's ``RunResult``."""
    from . import hearing

    return hearing

PLAYBACK_LISTEN_SECONDS = 10.0
STOP_SETTLE_SECONDS = 5.0
PLAYBACK_REPLY_MATCH = 0.5
MEDIA_START_TOOLS = frozenset({"play_radio", "play_tv", "play_music", "play_video", "play_youtube"})


def stop_media(log: Callable[[str], None] = print) -> int:
    """Stop every media player on the session bus (MPRIS); returns how many were told to stop."""
    try:
        from gi.repository import Gio, GLib

        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        names = bus.call_sync(
            "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "ListNames",
            None, GLib.VariantType("(as)"), Gio.DBusCallFlags.NONE, 2000, None,
        ).unpack()[0]
        players = [name for name in names if name.startswith("org.mpris.MediaPlayer2.")]
        for name in players:
            bus.call_sync(
                name, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "Stop",
                None, None, Gio.DBusCallFlags.NONE, 2000, None,
            )
        log(f"Stopped playback ({len(players)} player(s)).")
        # The stream's last buffered seconds still come out of the speakers after "Stop".
        time.sleep(STOP_SETTLE_SECONDS)
        return len(players)
    except Exception as exc:  # noqa: BLE001 - clean-up must never fail a case
        log(f"Could not stop playback: {exc}")
        return 0


# Browsers that can autoplay once a case opened a site (rc7 live run, 2026-12-12: the
# "open YouTube" case left a video playing and every later case was held as an unqualified
# echo at playback). Matched against a stream's application name and process binary.
BROWSER_STREAM_WORDS = ("brave", "chromium", "chrome", "firefox", "epiphany")

_SINK_INPUT_HEADER = re.compile(r"^Sink Input #(\d+)\s*$")
_SINK_INPUT_PROPERTY = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*=\s*(.+?)\s*$")
_SINK_INPUT_FIELD = re.compile(r"^\s*(State|Corked)\s*:\s*(.+?)\s*$", re.IGNORECASE)


def parse_playback_streams(listing: str) -> list[dict]:
    """``pactl list sink-inputs`` rows with the fields the playback check reads: index,
    application_name, binary, state, corked. Unreadable lines are skipped; a listing with
    no sink inputs gives []."""
    rows: list[dict] = []
    current: dict | None = None
    for line in listing.splitlines():
        header = _SINK_INPUT_HEADER.match(line.strip())
        if header:
            current = {"index": int(header.group(1)), "application_name": "", "binary": "",
                       "state": "", "corked": ""}
            rows.append(current)
            continue
        if current is None:
            continue
        prop = _SINK_INPUT_PROPERTY.match(line)
        if prop:
            key, value = prop.group(1), prop.group(2).strip().strip('"')
            if key == "application.name":
                current["application_name"] = value
            elif key == "application.process.binary":
                current["binary"] = value
            continue
        kv = _SINK_INPUT_FIELD.match(line)
        if kv:
            current[kv.group(1).lower()] = kv.group(2).strip()
    return rows


def browser_streams_playing(runner: Callable[..., Any] = subprocess.run) -> list[dict]:
    """Browser sink inputs that are RUNNING and uncorked - audio still flowing after a case.
    A suspended or corked browser stream is silent, so it does not count."""
    try:
        proc = runner(host_command(["pactl", "list", "sink-inputs"]), capture_output=True,
                      text=True, check=False, timeout=6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    playing = []
    for row in parse_playback_streams(proc.stdout or ""):
        names = f"{row['application_name']} {row['binary']}".casefold()
        if not any(word in names for word in BROWSER_STREAM_WORDS):
            continue
        if row["state"].casefold() == "running" and row["corked"].casefold() != "yes":
            playing.append(row)
    return playing


def stop_media_players(bus: Any, gio: Any, glib: Any) -> int:
    """Stop every MPRIS player that is currently "playing"; returns how many were told to stop.
    Paused players are left alone - their place is not ours to reset. Browsers expose
    org.mpris.MediaPlayer2.brave.instance* / chromium / firefox on the session bus."""
    names = bus.call_sync(
        "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "ListNames",
        None, glib.VariantType("(as)"), gio.DBusCallFlags.NONE, 2000, None,
    ).unpack()[0]
    stopped = 0
    for name in names:
        if not name.startswith("org.mpris.MediaPlayer2."):
            continue
        status = bus.call_sync(
            name, "/org/mpris/MediaPlayer2", "org.freedesktop.DBus.Properties", "Get",
            glib.Variant("(ss)", ("org.mpris.MediaPlayer2.Player", "PlaybackStatus")),
            glib.VariantType("(v)"), gio.DBusCallFlags.NONE, 2000, None,
        ).unpack()[0]
        # PyGObject's unpack() unpacks nested variants fully: the "(v)" reply is already the
        # plain string here; a test double may still hand back a Variant.
        if str(status.unpack() if hasattr(status, "unpack") else status).casefold() != "playing":
            continue
        bus.call_sync(
            name, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "Stop",
            None, None, gio.DBusCallFlags.NONE, 2000, None,
        )
        stopped += 1
    return stopped


def stop_playback_after_case(
    case_id: str,
    log: Callable[[str], None] = print,
    *,
    bus: Any = None,
    gio: Any = None,
    glib: Any = None,
    runner: Callable[..., Any] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """After one case: stop the audio it started, then check no browser stream is still playing.

    rc7 live run (2026-12-12): "open YouTube" left a video autoplaying and every later case
    was held as an unqualified echo at playback. Every case ends here, whether it meant to
    start audio or not: MPRIS stops every player that is playing, then pactl checks that no
    browser sink input is still running and uncorked. Returns how many players were stopped.
    """
    stopped = 0
    try:
        if bus is None:
            from gi.repository import Gio, GLib
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            gio, glib = Gio, GLib
        stopped = stop_media_players(bus, gio, glib)
    except Exception as exc:  # noqa: BLE001 - clean-up must never fail a case
        log(f"Could not check playback after {case_id}: {exc}")
    if stopped:
        # The stream's last buffered seconds still come out of the speakers after "Stop".
        sleep(STOP_SETTLE_SECONDS)
    playing = browser_streams_playing(runner)
    if stopped or playing:
        log(
            f"Stopped playback after {case_id} ({stopped} player(s) stopped"
            + (f"; {len(playing)} browser stream(s) still playing" if playing else "")
            + ")."
        )
    return stopped


@dataclass(slots=True)
class RunResult:
    case_id: str
    category: str
    prompt: str
    transcript: str
    grade: GradeResult
    error: str = ""
    duration_seconds: float = 0.0
    action_record: dict[str, Any] | None = None
    expected_tool: str = ""
    heard: str = ""
    capability: int = 0
    # Every tool Voxa's action log says ran while this case was live, in the order it was logged:
    # voxatest/comprehension.py scores routing against it (a case can run the wrong tool, or two).
    observed_tools: list[str] = field(default_factory=list)
    # What she heard, one entry per action-log record: the joined ``heard`` above is scored as it
    # stands, the separate records only explain it (voxatest/comprehension.py).
    heard_records: list[str] = field(default_factory=list)
    # ``voxatest run --offline-audio`` (voxatest/offline.py): how this case's audio was made and what
    # the pipeline cost. None for a spoken run, which has no offline block to report.
    offline: dict[str, Any] | None = None
    # V3 hearing suite (voxatest/hearing.py): the five hearing measures of this case. Filled by the
    # offline hearing path (inside ``offline`` as well) and by the live hearing run.
    hearing: dict[str, Any] | None = None
    # vfix10 item 4 (rc10): whether she spoke at all, from the render-tap playback evidence
    # (else the microphone); and the mic coverage of her logged reply as its own metric.
    audible: bool | None = None
    mic_share: float | None = None
    # Issue #72, task vfix12: how many 'reference-missing' episodes the window logged during
    # this case - her playback reference was missing or silent while she spoke (the state that
    # held every user interruption in the 2026-12-13 session).
    reference_missing: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "prompt": self.prompt,
            "transcript": self.transcript,
            "score": self.grade.score,
            "passed": self.grade.passed,
            "notes": self.grade.notes,
            "method": self.grade.method,
            "error": self.error,
            "duration_seconds": round(self.duration_seconds, 2),
            "expected_tool": self.expected_tool,
            "heard": self.heard,
            "capability": self.capability,
            "observed_tools": list(self.observed_tools),
            "heard_records": list(self.heard_records),
            "offline": dict(self.offline) if isinstance(self.offline, dict) else None,
            "hearing": dict(self.hearing) if isinstance(self.hearing, dict) else None,
            "audible": self.audible,
            "mic_share": round(self.mic_share, 2) if self.mic_share is not None else None,
            "reference_missing": self.reference_missing,
            "action_record": self.action_record,
        }


def _case_barges(case: TestCase) -> bool:
    """True when a case already names where the user barges into her reply."""
    return case.barge_at is not None and str(case.barge_at).strip() != ""


BARGE_POLL_SECONDS = 0.25


def _barge_lines(path: Path) -> list[str]:
    """barge.log's lines; [] when it does not exist yet (nothing was traced)."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _line_event(line: str) -> str:
    """The event name of one barge.log line ("HH:MM:SS.mmm event fields..."), "" when malformed."""
    parts = line.split(" ", 2)
    return parts[1] if len(parts) > 1 else ""


def _wait_for_action(action_log: ActionLog, offset: int, tool: str, grace: float,
                     sleep: Callable[[float], None] = time.sleep) -> list[dict[str, Any]]:
    """vfix10 item 2: a slow tool logs its record just after the capture ends on trailing
    silence (rc10: local weather logged 1.2 s late, graded as never run). Poll the action
    log up to ``grace`` seconds for a record of ``tool`` after ``offset``."""
    records: list[dict[str, Any]] = []
    for _ in range(int(max(0.0, grace) / BARGE_POLL_SECONDS) + 1):
        records = action_log.read()[offset:]
        if any(str(record.get("tool", "")) == tool for record in records):
            return records
        sleep(BARGE_POLL_SECONDS)
    return records


def _wait_for_reply_end(path: Path, snapshot: int, cap: float,
                        sleep: Callable[[float], None] = time.sleep) -> bool:
    """vfix10 item 2: wait until a ``reply-end`` line appears after ``snapshot`` - her reply's
    audio finished. The next prompt must not land while she is still replying (rc10: the
    cancel-timer prompt was spoken over the notes reply and never heard). ``cap`` bounds it;
    False when no reply-end shows up in time."""
    for _ in range(int(max(0.0, cap) / BARGE_POLL_SECONDS) + 1):
        lines = _barge_lines(path)
        window = lines[snapshot:] if snapshot <= len(lines) else lines
        if any(_line_event(line) == "reply-end" for line in window):
            return True
        sleep(BARGE_POLL_SECONDS)
    return False


def _render_tap_evidence(lines: list[str]) -> bool | None:
    """Playback evidence from the window's ``render-tap`` lines: True when she rendered
    audible audio, False when a tap attached but rendered nothing, None when the tap never
    attached (no measurement to judge). vfix10 item 4: "audible" is whether she spoke at all."""
    attached = False
    spoken = False
    for line in lines:
        if _line_event(line) != "render-tap":
            continue
        fields = dict(re.findall(r"(\w+)=('(?:[^']*)'|\S+)", line))
        if fields.get("attached") != "True":
            continue
        attached = True
        try:
            samples = int(fields.get("samples", "-1"))
        except ValueError:
            samples = -1
        if samples > 0 and fields.get("silent") != "True":
            spoken = True
    if not attached:
        return None
    return spoken


def _reference_missing_count(lines: list[str]) -> int:
    """Issue #72, task vfix12: how many ``reference-missing`` episodes the window logged
    in this case's barge lines - her playback reference missing or silent while she spoke."""
    return sum(1 for line in lines if _line_event(line) == "reference-missing")


def run_case(
    case: TestCase,
    settings: HarnessSettings,
    client: Any,
    whisper: Any,
    capture: Any,
    speech: Any,
    *,
    log: Callable[[str], None] = print,
) -> RunResult:
    hearing = _hearing()
    started = time.monotonic()
    if case.vm_only and os.environ.get("VOXATEST_ROOM") == "1":
        return RunResult(case.id, case.category, case.prompt, "", GradeResult(0, False, "Skipped (vm_only).", "skipped"), "", time.monotonic() - started)
    action_log = ActionLog(settings.action_log_path)
    action_offset = len(action_log.read())
    if case.setup:
        setup_error = run_setup(case.setup, data_dir=Path(__file__).resolve().parent / "data")
        if setup_error:
            return RunResult(case.id, case.category, case.prompt, "", GradeResult(0, False, setup_error, "setup"), setup_error, time.monotonic() - started)
    prompt = _with_wake_word(case.prompt, settings.wake_word)
    # V3 hearing suite, LIVE: the case names what Voxa must read out, and the harness speaks its
    # own words at a moment measured from the start of HER reply (voxatest/hearing.py).
    # Issue #72, task v11 step 6: `--talk-over` paces the live run to interrupt her instead of
    # waiting. The case's own question is spoken settings.talk_over_seconds into her reply
    # (resolve_barge_at treats a value >= 1.0 as ABSOLUTE SECONDS), so VoxaTest barges in 2-4 s
    # in; measure_live then records stop_latency and whether she answered the new question. Only
    # cases that would not already barge get the override, and only a live hearing case has the
    # schedule machinery to speak over her.
    if settings.talk_over and hearing.is_hearing_case(case) and not _case_barges(case):
        case.barge_at = float(settings.talk_over_seconds)
    plan = hearing.plan_live(case, settings.wake_word) if hearing.is_hearing_case(case) else None
    if plan is not None and plan.lead_prompt:
        prompt = _with_wake_word(plan.lead_prompt, settings.wake_word)
    log(f"Speaking: {prompt}")

    if settings.settle_seconds > 0:
        time.sleep(settings.settle_seconds)

    speak_done = threading.Event()
    speak_errors: list[str] = []

    def speech_error(message: str) -> None:
        speak_errors.append(message)
        speak_done.set()

    speech.speak(
        prompt,
        settings.tts_rate,
        settings.tts_voice,
        on_started=lambda: None,
        on_done=speak_done.set,
        on_error=speech_error,
    )

    if not speak_done.wait(settings.speak_timeout_seconds):
        return RunResult(case.id, case.category, case.prompt, "", GradeResult(0, False, "TTS timed out.", "error"), "TTS timed out.", time.monotonic() - started)
    if speak_errors:
        return RunResult(case.id, case.category, case.prompt, "", GradeResult(0, False, "TTS failed.", "error"), speak_errors[-1], time.monotonic() - started)

    audio_queue: queue.Queue[tuple[bytes, float] | None] = queue.Queue(maxsize=80)
    stop_event = threading.Event()
    capture_errors: list[str] = []

    conductor = hearing.LiveConductor(plan=plan, clock=time.monotonic) if plan is not None else None
    recorded: list[tuple[float, float]] = []
    spoken_at: list[float] = []

    def speak_words(text: str) -> None:
        """Speak one of the test user's breaths and wait for it to leave the speakers."""
        if not text.strip():
            return
        done = threading.Event()
        speech.speak(text, settings.tts_rate, settings.tts_voice,
                     on_started=lambda: None, on_done=done.set,
                     on_error=lambda _message: done.set())
        done.wait(settings.speak_timeout_seconds)

    def run_schedule() -> None:
        if conductor is None or conductor.started_s is None:
            return
        if plan is not None and plan.wake_first:
            speak_words(f"{settings.wake_word}.")
        spoken_at.extend(hearing.speak_timed(speak_words, plan, float(conductor.started_s),
                                             time.monotonic, time.sleep))

    def feed_audio(pcm: bytes, level: float) -> None:
        now = time.monotonic()
        recorded.append((now, float(level)))
        if conductor is not None and conductor.note(float(level), now):
            threading.Thread(target=run_schedule, daemon=True).start()
        try:
            audio_queue.put_nowait((pcm, level))
        except queue.Full:
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait((pcm, level))
            except queue.Full:
                pass

    def level_callback(_level: float) -> None:
        return None

    def capture_error(message: str) -> None:
        capture_errors.append(message)
        stop_event.set()

    # barge.log sits beside the action log; its lines are this case's reply-end and render-tap
    # evidence (vfix10 item 2/4). Snapshot it before the capture so only new lines count.
    barge_path = Path(settings.action_log_path).with_name("barge.log")
    barge_snapshot = len(_barge_lines(barge_path))
    try:
        capture.start(settings.input_device, feed_audio, level_callback, capture_error)
    except Exception as exc:  # noqa: BLE001 - hardware boundary
        return RunResult(case.id, case.category, case.prompt, "", GradeResult(0, False, "Microphone capture failed.", "error"), str(exc), time.monotonic() - started)

    segments: list[bytes] = []
    # Music never falls silent, so a case that starts playback listens for a fixed short time.
    listen_seconds = min(settings.max_reply_seconds, PLAYBACK_LISTEN_SECONDS) if case.after == "stop_media" else settings.max_reply_seconds
    watchdog = threading.Timer(listen_seconds, stop_event.set)
    watchdog.daemon = True
    watchdog.start()
    try:
        for segment in segment_stream(
            audio_queue,
            stop_event,
            threshold=settings.voice_threshold,
            silence_seconds=settings.silence_ms / 1000.0,
            max_segment_seconds=settings.max_segment_seconds,
            idle_timeout_seconds=settings.reply_wait_seconds,
            on_idle_timeout=stop_event.set,
            trailing_silence_seconds=settings.end_silence_seconds,
        ):
            segments.append(segment)
    except Exception as exc:  # noqa: BLE001 - listening boundary
        capture_errors.append(str(exc))
    finally:
        watchdog.cancel()
        stop_event.set()
        try:
            audio_queue.put_nowait(None)
        except queue.Full:
            pass
        capture.stop()
        media_started = {str(record.get("tool", "")) for record in action_log.read()[action_offset:]} & MEDIA_START_TOOLS
        if case.after == "stop_media" or media_started:
            # Also when playback was not expected (a misheard prompt started a video): left on,
            # it would talk over every later case.
            stop_media(log)
        # Every case, not only media cases: a case that opened a site (rc7: "open YouTube")
        # leaves a browser autoplaying otherwise, and the next case gets held as an echo.
        stop_playback_after_case(case.id, log)

    # vfix10 item 2: a slow tool logs its record just after the capture ends on trailing
    # silence (rc10: "Show the local weather" logged 1.2 s late, graded as never run).
    # Poll the action log for the expected tool's record before grading it as missing.
    if case.expected_tool:
        new_records = _wait_for_action(action_log, action_offset, case.expected_tool,
                                       settings.action_grace_seconds)
    else:
        new_records = action_log.read()[action_offset:]

    transcript_parts: list[str] = []
    for segment in segments:
        try:
            text = whisper.transcribe(segment, settings.language)
        except Exception as exc:  # noqa: BLE001 - transcription boundary
            capture_errors.append(str(exc))
            continue
        if text:
            transcript_parts.append(text)

    transcript = " ".join(transcript_parts).strip()
    heard = " / ".join(str(record.get("heard", "")) for record in new_records if record.get("heard"))
    heard_records = [str(record.get("heard", "")) for record in new_records if record.get("heard")]
    # vfix10 item 2: the next prompt must not land while her reply is still playing (rc10:
    # the cancel-timer prompt was spoken over the notes reply and never heard). Wait for
    # this reply's reply-end line in barge.log, capped so a stuck reply cannot stall the run.
    if any(str(record.get("speech", "")) for record in new_records):
        _wait_for_reply_end(barge_path, barge_snapshot, settings.reply_settle_cap_seconds)
    barge_lines = _barge_lines(barge_path)
    # A snapshot past the end means the log was truncated mid-case: everything in it is new.
    barge_window = barge_lines[barge_snapshot:] if barge_snapshot <= len(barge_lines) else barge_lines
    played = _render_tap_evidence(barge_window)
    reference_missing = _reference_missing_count(barge_window)
    logged = logged_speech(new_records, case.prompt)
    mic_share = reply_match(logged, transcript) if logged and transcript.strip() else 0.0
    # vfix10 item 4: "audible" is whether she spoke at all - the render-tap playback
    # evidence decides; the microphone is the fallback when the tap measured nothing.
    audible = played if played is not None else bool(transcript.strip() and mic_share > 0)
    if logged and (case.expected_contains or case.expected_keywords):
        # vfix9: her own action log holds her exact words; the microphone only proves she
        # was audible. rc9 graded "You were noticing. according to the search results."
        # and "Yes, I'm Voxer" instead of what she actually said.
        grade = grade_logged_reply(case, logged, transcript, played=played)
    elif case.expected_tool and transcript and not (case.expected_contains or case.expected_keywords):
        # Nothing to look for in the words themselves: the action log decides below.
        grade = GradeResult(100, True, "Checked against Voxa's action log and spoken reply.", "action_log")
    else:
        grade = grade_reply(case, transcript, client, settings.model)
    action_record = None
    if case.expected_tool:
        grade, action_record = _require_action(case, grade, new_records, transcript, played=played)
    if grade.passed and case.verify:
        grade = verify_outcome(case, grade, settings, whisper, capture, log)
    error = capture_errors[-1] if capture_errors else ""
    observed_tools: list[str] = []
    for record in new_records:
        name = str(record.get("tool", ""))
        if name and name not in observed_tools:
            observed_tools.append(name)
    hearing_block: dict[str, Any] | None = None
    if plan is not None:
        base = float(conductor.started_s) if conductor.started_s is not None else (
            recorded[0][0] if recorded else time.monotonic())
        levels = [(moment - base, level) for moment, level in recorded]
        reply_seconds = max([moment for moment, level in levels
                             if level >= hearing.LIVE_SPEECH_LEVEL] or [0.0])
        hearing_block = hearing.measure_live(
            case, spoken_at_s=(spoken_at[0] - base) if spoken_at else None,
            tail_at_s=(spoken_at[1] - base) if len(spoken_at) > 1 else None,
            levels=levels, transcript=transcript, wake_word=settings.wake_word,
            reply_seconds=reply_seconds)
    return RunResult(
        case.id, case.category, case.prompt, transcript, grade, error,
        time.monotonic() - started, action_record, case.expected_tool, heard, case.capability,
        observed_tools, heard_records, None, hearing_block, audible, mic_share,
        reference_missing=reference_missing,
    )


def check_file(verify: dict[str, Any]) -> str:
    """"" when the file holds what the case expects, else what is wrong with it."""
    path = Path(str(verify.get("file", ""))).expanduser()
    try:
        text = path.read_text(encoding="utf-8", errors="replace").casefold()
    except OSError as exc:
        return f"{path} could not be read: {exc}."
    wanted = str(verify.get("file_contains", "")).casefold()
    unwanted = str(verify.get("file_lacks", "")).casefold()
    if wanted and wanted not in text:
        return f"{path.name} does not contain \"{verify['file_contains']}\"."
    if unwanted and unwanted in text:
        return f"{path.name} still contains \"{verify['file_lacks']}\"."
    return ""


def hear_until(
    phrase: str, seconds: float, settings: HarnessSettings, whisper: Any, capture: Any,
) -> tuple[bool, str]:
    """Listen for up to ``seconds`` for Voxa to say ``phrase`` unprompted; (heard it, everything heard)."""
    audio_queue: queue.Queue[tuple[bytes, float] | None] = queue.Queue(maxsize=80)
    stop_event = threading.Event()

    def feed(pcm: bytes, level: float) -> None:
        try:
            audio_queue.put_nowait((pcm, level))
        except queue.Full:
            pass

    capture.start(settings.input_device, feed, lambda _level: None, lambda _message: stop_event.set())
    watchdog = threading.Timer(seconds, stop_event.set)
    watchdog.daemon = True
    watchdog.start()
    heard: list[str] = []
    try:
        for segment in segment_stream(
            audio_queue,
            stop_event,
            threshold=settings.voice_threshold,
            silence_seconds=settings.silence_ms / 1000.0,
            max_segment_seconds=settings.max_segment_seconds,
        ):
            text = whisper.transcribe(segment, settings.language)
            if text:
                heard.append(text)
                # Exact words only: a loose match once took "see you next time" for "timer".
                if any(alternative.strip().casefold() in " ".join(spoken_words(text)) for alternative in phrase.split("|") if alternative.strip()):
                    return True, " ".join(heard)
    finally:
        watchdog.cancel()
        stop_event.set()
        try:
            audio_queue.put_nowait(None)
        except queue.Full:
            pass
        capture.stop()
    return False, " ".join(heard)


def verify_outcome(
    case: TestCase, grade: GradeResult, settings: HarnessSettings, whisper: Any, capture: Any,
    log: Callable[[str], None] = print,
) -> GradeResult:
    """Check what the command really did: a file's contents, or Voxa speaking up later by herself."""
    verify = case.verify
    notes: list[str] = []
    if verify.get("file"):
        problem = check_file(verify)
        if problem:
            return GradeResult(0, False, f"She said it was done, but {problem}", "outcome")
        notes.append(f"{Path(str(verify['file'])).name} checked")
    if verify.get("says_within"):
        seconds = float(verify["says_within"])
        phrase = str(verify.get("says", ""))
        log(f"Waiting up to {seconds:.0f}s for Voxa to speak up about: {phrase}")
        try:
            spoke, heard = hear_until(phrase, seconds, settings, whisper, capture)
        except Exception as exc:  # noqa: BLE001 - hardware boundary
            return GradeResult(0, False, f"Could not listen for the outcome: {exc}", "outcome")
        if not spoke:
            said = f" Heard instead: {heard}" if heard else " She said nothing."
            return GradeResult(0, False, f"Nothing about \"{phrase}\" was spoken within {seconds:.0f} seconds.{said}", "outcome")
        notes.append(f"she spoke up by herself: \"{heard}\"")
    return GradeResult(grade.score, True, f"{grade.notes} Outcome verified: {'; '.join(notes)}.", "outcome")


def _require_action(
    case: TestCase, grade: GradeResult, records: list[dict[str, Any]], transcript: str = "",
    played: bool | None = None,
) -> tuple[GradeResult, dict[str, Any] | None]:
    """Fail a spoken case unless its matching tool really ran and its reply was heard."""
    matching = [record for record in records if str(record.get("tool", "")) == case.expected_tool]
    if not matching:
        observed = sorted({str(record.get("tool", "")) for record in records if record.get("tool")})
        suffix = f" Observed: {', '.join(observed)}." if observed else " No tool action was logged."
        return GradeResult(0, False, f"Expected action {case.expected_tool} was not logged.{suffix}", "action_log"), None
    record = matching[-1]
    actual_args = record.get("args") if isinstance(record.get("args"), dict) else {}
    wrong_args = {
        key: {"expected": value, "actual": actual_args.get(key)}
        for key, value in case.expected_args.items()
        if not _same_argument(value, actual_args.get(key))
    }
    if wrong_args:
        return GradeResult(0, False, f"Action {case.expected_tool} used the wrong arguments: {wrong_args}.", "action_log"), record
    if record.get("ok") is not True:
        detail = str(record.get("detail") or record.get("speech") or "unknown failure")
        return GradeResult(0, False, f"Action {case.expected_tool} failed: {detail}", "action_log"), record
    spoken = str(record.get("speech") or "")
    if grade.method == "keywords" and not grade.passed and spoken and reply_match(spoken, transcript) >= REPLY_MATCH:
        # The harness's own ear slipped on a word ("fifty-six" written "50-60"). The sentence was
        # heard, and Voxa's log holds her exact words: check the expected words there instead.
        logged = keyword_grade(case, spoken)
        if logged.passed:
            grade = GradeResult(100, True, f"Heard the reply; the expected words are in what Voxa said: \"{spoken}\"", "keywords")
    if not spoken and not transcript:
        return GradeResult(100, True, "Voxa did it without speaking, as that command is meant to.", "action_log"), record
    if grade.passed and spoken and transcript and not case.verify.get("reply_in_other_language"):
        # (a reply spoken in another language cannot be compared through an English transcript)
        share = reply_match(spoken, transcript)
        # vfix9: the mic only has to prove she was audible - the expected words were
        # graded on her logged speech above. A station that starts at once plays over
        # the end of "Playing …": half the words is enough there.
        # vfix10 item 4 (rc10): playback evidence decides audibility - a reply the render
        # tap proved audible passes even when the microphone caught little of it.
        needed = PLAYBACK_REPLY_MATCH if case.after == "stop_media" else AUDIBLE_SHARE
        if share < needed and played is not True:
            return GradeResult(
                int(share * 100), False,
                f"Voxa said \"{spoken}\" but only {share:.0%} of it was heard through the microphone.",
                "reply_match",
            ), record
    return grade, record


def _same_argument(expected: Any, actual: Any) -> bool:
    """Arguments match regardless of letter case; ``a|b`` in a case lists accepted spellings."""
    wanted = {part.strip().casefold() for part in str(expected).split("|")}
    return str(actual if actual is not None else "").strip().casefold() in wanted


def _with_wake_word(prompt: str, wake_word: str) -> str:
    wake = wake_word.strip()
    if not wake or prompt.casefold().startswith(wake.casefold()):
        return prompt
    return f"{wake}, {prompt}"
