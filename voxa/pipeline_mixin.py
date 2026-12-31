"""The voice pipeline's turn and reply state, kept out of window.py's line budget.

Conversation-mode callbacks (wake, exit), the pause attribution helpers, the reply
bookkeeping (render-tap report, echo health, the follow-up window) and the barge.log
tracing that carry a spoken exchange from the wake word to the next listening turn.
MainWindow inherits these; they use only MainWindow state.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib  # noqa: E402

from . import speechtrace  # noqa: E402
from .attribution import ECHO  # noqa: E402
from .onset import power_dbfs  # noqa: E402
from .pausepolicy import exit_action as paused_exit_action  # noqa: E402
from .pausepolicy import wake_allowed  # noqa: E402
from .refhealth import SILENCE_FLOOR  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402
from .ui.state import AssistantState  # noqa: E402

# How long her voice stays lowered on one unconfirmed suspicion.
DUCK_REVIEW_MS = 1500


class VoicePipelineMixin:
    def _replay_pilot_on_epoch(self) -> None:
        """Task v11d (rhY's 21:48 note): one explicit epoch, one fresh chirp.

        The device watcher fires on its own thread; the chirp renders through the speech
        pipeline, so the replay hops to the main thread and only runs while she is still
        listening. The physical delay of the NEW path is then SEEN by the matched filter
        (and re-seeded), not hunted through speech reflections and self-similarity.
        """
        GLib.idle_add(self._replay_pilot_now)

    def _replay_pilot_now(self) -> bool:
        if not self.conversation_active or self.audio.timeline is None:
            return False
        self.audio.note_pilot_playback()
        self.speech.render_pilot()
        return False

    def _lower_her_voice(self) -> None:
        """A possible interruption: lower her own voice until it is confirmed or withdrawn."""
        if self._turn.suspect(self.speech):
            GLib.timeout_add(DUCK_REVIEW_MS, self._review_duck)

    def _review_duck(self) -> bool:
        """Give her voice its level back when the suspicion was neither confirmed nor withdrawn (#217).

        A gate that stops measuring says nothing at all, and she would stay quiet for the rest of the reply.
        """
        if not self._turn.ducked:
            return False
        if self._joint_suspect_now:
            self._joint_suspect_now = False  # it must be raised again before the next look
            return True
        self._turn.reject(self.speech)
        return False

    def _paused_own_share(self) -> float:
        """How much of the last utterance was her own voice (voxa/ownspeech.py's feature)."""
        conversation = self.conversation
        if conversation is None:
            return 0.0
        try:
            return float((getattr(conversation, "last_filter_features", None) or {}).get("share") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _paused_source(self) -> str | None:
        """Who the capture path thinks spoke (voxa/attribution.py: user, echo, uncertain)."""
        evidence = getattr(self.conversation, "audio_evidence", None)
        return getattr(evidence, "source", None)

    # ---- #72 item 6: other apps' sound down while she listens and answers -------------------

    # She is done once nothing is spoken and no query runs for this long.
    _DUCK_IDLE_S = 2.5
    # Never keep anything ducked longer than this, whatever happens.
    _DUCK_MAX_S = 90.0

    def _music_ducker(self):
        ducker = getattr(self, "_ducker", None)
        if ducker is None:
            import os
            from pathlib import Path

            from .musicduck import MusicDucker

            base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
            ducker = self._ducker = MusicDucker(base / "voxa" / "music-duck.json")
        return ducker

    def _duck_music_for_turn(self) -> None:
        """Her name was heard: other apps down now, back up once she has answered."""
        if not getattr(self.settings, "duck_music_on_wake", True):
            return
        if getattr(self, "_duck_timer", 0):
            self._duck_idle_s = 0.0  # a second wake word inside the exchange just keeps it ducked
            return
        import threading

        ducker = self._music_ducker()
        # pactl runs off the UI thread (in the Flatpak it goes through flatpak-spawn).
        threading.Thread(target=ducker.duck, name="voxa-duck", daemon=True).start()
        self._duck_idle_s = 0.0
        self._duck_total_s = 0.0
        self._duck_timer = GLib.timeout_add(500, self._duck_tick)

    def _duck_tick(self) -> bool:
        self._duck_total_s += 0.5
        busy = getattr(self, "_speaking", None) is not None or getattr(self, "_query_task_id", None) is not None
        self._duck_idle_s = 0.0 if busy else self._duck_idle_s + 0.5
        if self._duck_idle_s < self._DUCK_IDLE_S and self._duck_total_s < self._DUCK_MAX_S:
            return True
        self._duck_timer = 0
        import threading

        threading.Thread(target=self._music_ducker().restore, name="voxa-unduck", daemon=True).start()
        return False

    def _restore_leftover_duck(self) -> None:
        """At start: undo a duck that an earlier run left behind when it crashed."""
        import threading

        threading.Thread(target=self._music_ducker().restore_leftover, name="voxa-unduck-leftover", daemon=True).start()

    def _on_conversation_woken(self) -> bool:
        if self.assistant.is_paused:
            heard = self.conversation.last_heard if self.conversation is not None else ""
            if self._ringer.ringing:
                # An alarm rings while paused (rhY 2026-12-24, #136): the ring does not end the
                # pause, so the wake word here does not resume her either. The prompt path makes the
                # one decision - an addressed "stop"/"snooze" ends the ring and leaves her paused,
                # everything else (the same words without her name, the television, her own alarm
                # sound) does nothing.
                self._barge_trace("ring-wait", heard=heard[:160], why="alarm ring: prompt path decides")
                return False
            # Paused, the wake word is the ONLY thing that ends a pause. The conversation
            # controller's own matcher accepts anything within 0.65 of "voxa" so a one-breath
            # command survives Whisper ("voxel", "Roxa"); that fuzzy match must not wake a
            # paused assistant (issue 136), and neither may an echo of her last reply, which
            # keeps its protected "Voxa" even after the echo filter strips her words.
            allowed, _rest, _why = wake_allowed(heard, self.settings.wake_word, self._paused_own_share(),
                                                self._paused_source())
            if not allowed:
                self._barge_trace("pause-reject", heard=heard[:160], why=_why)
                return False
            # The wake word was heard: that is exactly what ends a pause. Resume, then carry on as for any
            # wake word, so a request spoken in the same breath is captured normally.
            self.assistant.resume()
            self._toast("I'm back.")
        self._ringer.stop()
        self._duck_music_for_turn()
        self.assistant.wake(self.assistant.token())
        self._toast(f"Heard “{self.settings.wake_word}” — listening…")
        self._set_status("Listening for your request…", busy=True)
        return False

    def _alarm_may_ring(self) -> bool:
        """An alarm rings while she is active - paused or not (rhY 2026-12-24, #136); offline she stays silent.

        A due timer/reminder/focus is silent while paused (``MainWindow._may_make_a_sound``); an alarm is
        the exception: it rings exactly as when active, and the ring does not end the pause.
        """
        return self.assistant.is_active

    def _end_ring(self, answer: str, heard: str) -> None:
        """End an alarm's ring on an addressed word while paused (#136): she stays paused and says nothing.

        "stop" only ends the ring; "snooze" re-arms the alarm through the same tool the spoken command
        uses, so it rings again later. While paused the tool's reply is a toast, not speech.
        """
        from .agent import intents

        self._ringer.stop()
        if answer == "snooze":
            call = intents.route("snooze")
            if call is not None:
                self._run_tool(call, heard)
        self._barge_trace("ring-ended", heard=heard[:160], answer=answer)

    def _feed_tool_detail(self, detail: str) -> bool:
        """What a finished tool leaves behind for the user's next sentence: a save name, a "When?" answer (#252),
        or a station list."""
        from .agent import livetv, radio, reminders, saveflow

        if detail == saveflow.ASK_NAME:
            # A save window is open and needs an answer: the next thing the user says belongs to it.
            self._save_flow = saveflow.SaveFlow()
            self.assistant_model.set_state(AssistantState.DICTATING, self._save_flow.caption)
            if self.conversation is not None:
                self.conversation.hold_prompt()
        elif detail.startswith(reminders.REMINDER_ASK_WHEN):
            self._reminder_flow = reminders.ReminderFlow(detail.split("\x00", 1)[1])
            if self.conversation is not None:
                self.conversation.hold_prompt()
        elif detail.startswith(radio.ASK_RADIO):
            # The tool offered the station list: it opens as its own window, and the user's
            # next reply (a number or a name, with or without the wake word) picks a station.
            self._show_radio_picker()
        elif detail.startswith(livetv.ASK_TV):
            self._show_radio_picker(tv=True)
        return True

    def _feed_reminder_flow(self, original: str) -> bool:
        """The answer to "When?": a time sets the reminder, giving up drops it, anything else is a new sentence."""
        from .agent import intents
        from .agent.result import ToolResult

        flow = getattr(self, "_reminder_flow", None)
        if flow is None:
            return False
        self._reminder_flow = None
        speech, action = flow.feed(original)
        if action == "cancel":
            self._on_tool_finished(ToolResult.success(speech))
        elif action == "set":
            self._run_tool(intents.ToolCall("set_reminder", {"when": original, "text": flow.text}), original)
        else:
            self.ask_ai(original)
        return True

    def _prompt_is_self_echo(self, text: str) -> bool:
        """f184: is this prompt candidate Voxa's OWN echo at playback time (unqualified)?

        True only while her voice is a live source AND the attribution over the span says her echo.
        A protected command word, or any attribution that is not her echo (a clean second source, or
        the degraded joint-``None`` path the own-speech filter leaves unchanged), is the user's turn
        and must run. The bench mirrors this in ``ClipRunner._self_command_held``."""
        if self.own_speech is None or not self.own_speech.active():
            return False  # not her playback or its tail: a genuine user turn is never held
        # f189: an ACCEPTED overlap (a span the barge-in decision promoted - the joint-open /
        # confirmed_user path) becomes the request exactly once (handoff 6.4), so it is never held,
        # whatever the attribution calls it. The bench mirrors this in ``_delivered_span_accepted``.
        if getattr(self.conversation, "turn_from_accepted_overlap", False):
            return False
        protect = self.own_speech._protected([self.settings.wake_word])
        from voxa.ownspeech import normalise
        if any(word in protect for word in normalise(text)):
            return False  # a protected command word is the user's own command
        evidence = getattr(self.conversation, "audio_evidence", None)
        if evidence is None:
            return False  # no span evidence: the degraded joint-None path is unchanged
        return getattr(evidence, "source", None) == ECHO

    def _on_conversation_exit(self, kind: str) -> bool:
        # The user ended the exchange by voice: cancel any in-flight request,
        # make the mic available again, and either drop back to listening for
        # the wake word ("cancel") or leave conversation mode ("goodbye").
        if self.assistant.is_paused:
            # While paused an exit phrase is ordinary background speech: "cancel",
            # "never mind", "done" and "see you" end nothing (issue 136). Only a
            # sentence that names Voxa acts ("Voxa, go offline").
            heard = self.conversation.last_heard if self.conversation is not None else ""
            if paused_exit_action(heard, self.settings.wake_word, self._paused_own_share(),
                                  self._paused_source()) is None:
                self._barge_trace("pause-reject", heard=heard[:160], why=f"exit {kind}")
                return False
        self._ringer.stop()
        self._cancel_routine()
        self._let_go_of_reply()
        self.query_cancel.set()
        self._query_generation += 1
        if self._query.pending_user_generation is not None:
            self._conversation_history.drop_last()
        self._query.pending_user_generation = None
        self.ask_button.set_sensitive(True)
        if self.conversation is not None:
            self.conversation.unmute()
        self.speech.stop()
        self._live_reset()
        self._note_reply_end()
        if kind == "goodbye":
            # Exactly what pressing the red OFFLINE button does. The re-activation timer
            # start_conversation_mode sets while Whisper loads must not resurrect the
            # conversation after the kill switch ran.
            self._activate_when_ready = False
            self.stop_current_work()
            self._set_status("Goodbye!")
        else:
            # A spoken "cancel": the request was abandoned and its late completion is
            # ignored on purpose, so the assistant must be returned to READY right here.
            # Issue #143 (task vrel23): a cancel/stop that cut off a reply actually in
            # flight lands the visible INTERRUPTED state and says so, before the settle
            # to READY. A cancel while idle interrupted nothing and signals nothing.
            if self.assistant.reply_in_progress:
                if self._land_interrupted():
                    self._toast("Interrupted.")
            self._end_query_task("cancelled")
            self.assistant.abandon(self.assistant.token())
            if kind == "stop":
                self._clear_display()
            self._set_status(self._conversation_idle_status())
        return False

    def _note_reply_start(self, text: str) -> None:
        """One reply = ONE turn and one continuous render (issue #72, task v08).

        The render timeline opens a turn at the reply's first ``speak-start`` so the reference the
        attribution reads covers the gaps between the pieces and the echo tail instead of reading
        silent at every piece boundary; the hearing thread gets the same turn so its text veto
        spans the whole reply and the ``speaking`` signal lasts until the tail.
        """
        timeline = getattr(self, "render_timeline", None)
        if timeline is not None:
            timeline.open_turn()
        # Issue #72, task v11b: one render-tap report per reply. The report belongs to the AUDIO,
        # and every path that ends a reply's audio (the assistant session ending on its own, an
        # error, a barge-in, a dropped session token) calls _note_reply_end; without this the same
        # reply would report twice or, when the session token moved on, not at all.
        self._reply_end_noted = False
        self._echo_health_sum[:] = (0.0, 0.0, 0.0, 0)
        self._ref_health.reset()
        self._hearing.turn_started(text)
        # Issue #69 (task vspeed1): the reply's speech request is the route/tool/model
        # done mark; arm the sink hooks so first PCM and stalls join this turn.
        self._stage_reply_start()

    def _note_reply_end(self) -> None:
        """The reply's audio ended; the turn closes, its echo tail still belongs to her.

        Idempotent per reply (task v11b): the natural end, the error path, a barge-in and a
        stopped reply all reach here, and exactly one ``render-tap`` line is written for the reply.
        """
        if getattr(self, "_reply_end_noted", True):
            return
        self._reply_end_noted = True
        self._speaking = None
        # Issue #69 (task vspeed1): close the turn's stage journal and file the record.
        self._stage_reply_end()
        timeline = getattr(self, "render_timeline", None)
        if timeline is not None:
            timeline.close_turn()
        # Issue #72, task v11 step 2: log what the render tap actually recorded for this reply -
        # whether it attached, and its samples and peak. A reply with samples but a near-zero peak
        # is the live failure: the tap attached yet read silent, so her canceller subtracts nothing.
        # Log it whether or not a turn is open: a reply that never opened a turn (or whose turn was
        # filed under a newer one) is itself a silent reference, and the live check must see it.
        tap = getattr(self.speech, "tap", None) or {}
        stats = timeline.turn_stats() if timeline is not None else None
        if stats is not None:
            samples = int(stats.get("samples") or 0)
            peak = float(stats.get("peak") or 0.0)
            silent = samples > 0 and peak < 1e-3
        else:
            samples = -1
            peak = -1.0
            silent = True  # no turn recorded any render: the reference is silent for this reply
        self._barge_trace("render-tap", attached=bool(tap.get("attached")),
                          pieces=(stats.get("pieces") if stats else -1),
                          samples=samples, peak=round(peak, 4), silent=silent,
                          error=str(tap.get("error") or ""))
        # Issue #72, task v11d (Claude's 18:35 note): ONE echo-path health figure per reply -
        # what the delayed reference explains and the residual it leaves (dtln reports both).
        # A +10..+30 dB residual on a SILENT microphone is the self-hearing failure; a quiet
        # residual with the reference audible means the alignment is honest. One line per reply
        # (this one), not a stream.
        _measurements = self.audio.echo_measurements() or (None, None, None)
        _ref_power, _explained_db, _residual_db = _measurements
        # Task v11d item 2: report the MEAN over the reply when the frame clock collected one
        # (the reply-end reading is silence: the reference has drained). Fall back to the
        # end instant only if no frame was collected while she spoke.
        _sums = self._echo_health_sum
        _echo_frames = _sums[3]
        if _echo_frames:
            _ref_power = _sums[0] / _echo_frames
            _explained_db = _sums[1] / _echo_frames
            _residual_db = _sums[2] / _echo_frames
        _sums[:] = (0.0, 0.0, 0.0, 0)
        # Task v11d diagnostic: the exact lock's OWN state at reply end (its fractional delay,
        # whether it has proven itself, whether the estimate drove the reference instead) -
        # `travel_ms=None` with a healthy alignment means the lock never confirmed, and the
        # bench needs to see which it was.
        _lock_frac = self.audio.delay_frac
        self._barge_trace("echo-health", reference_db=round(power_dbfs(_ref_power), 1)
                          if _ref_power is not None else None,
                          explained_db=round(_explained_db, 1) if _explained_db is not None else None,
                          residual_db=round(_residual_db, 1) if _residual_db is not None else None,
                          frames=_echo_frames,
                          travel_ms=round(self.audio.echo_travel_ms(), 1)
                          if self.audio.echo_travel_ms() is not None else None,
                          lock_ms=round(_lock_frac / 16.0, 1) if _lock_frac else None,
                          lock_confident=self.audio.delay_confident,
                          lock_degraded=self.audio.delay_degraded,
                          # Issue #170: how many frames this session's guard passed raw - a
                          # non-zero figure here means the echo path handed the microphone
                          # through broken rather than cancelling (getattr: test fakes).
                          guard_frames=getattr(self.audio, "guard_frames", 0),
                          # Task v11d (rhY's 21:48 note): the pilot chirp's matched-filter
                          # prominence — the live number that decides whether the lock was
                          # SEEDED confident or only narrowed.
                          pilot_prom=self.audio.pilot_prominence)
        self._hearing.reply_ended()
        # Issue #72, task v11 step 4: her reply ending is a turn boundary. The held capture
        # span must not survive into the next turn (the live log let one span grow past 60 s
        # across three prompts and their replies, re-transcribed every second).
        if self.conversation is not None:
            self.conversation.close_span()

    def _reference_alive(self) -> bool:
        """The render tap attached AND this reply's turn rendering audible samples right now.

        Issue #72, task vfix12: a scheduled gap inside a live turn leaves the turn's samples
        and peak intact, so a quiet moment mid-reply is not a missing reference. Task vx152a
        (review 2026-12-14): cumulative samples and peak alone do NOT establish ongoing
        health - a reference that starts audibly and then stalls keeps them forever - so the
        turn must also still be live: its last audible render inside the echo tail, which is
        the expected scheduled playback the frame clock compares against. A stall past that
        accumulates toward the episode exactly like a reference that never arrived.
        """
        tap = getattr(self.speech, "tap", None) or {}
        if not tap.get("attached"):
            return False
        timeline = getattr(self, "render_timeline", None)
        stats = timeline.turn_stats() if timeline is not None else None
        if stats is None:
            return False
        samples = int(stats.get("samples") or 0)
        peak = float(stats.get("peak") or 0.0)
        if samples <= 0 or peak < SILENCE_FLOOR:
            return False
        return bool(timeline.turn_is_live())

    def _note_reference_missing(self) -> None:
        """Issue #72, task vfix12: one reportable episode when her reference stays missing.

        The 2026-12-13 session held every user interruption because the reference was
        unhealthy while she spoke; a reference missing or silent for 3 s mid-reply is now
        logged once, shown in the status and counted for VoxaTest, so the held spans have a
        visible cause instead of a bare HOLD line.
        """
        self._reference_missing_count = getattr(self, "_reference_missing_count", 0) + 1
        tap = getattr(self.speech, "tap", None) or {}
        self._barge_trace("reference-missing", count=self._reference_missing_count,
                          attached=bool(tap.get("attached")), error=str(tap.get("error") or ""))
        self._set_status("Playback reference missing - I can't hear my own playback to cancel it")

    def _reply_audio_end(self, token: int, callback: Callable, *args) -> None:
        """The reply's audio ended (GStreamer said EOS or errored): close the render turn now.

        Issue #72, task v11b: the render tap's report and the reply's turn belong to the AUDIO,
        not to the assistant session. ``_for_session`` drops a callback the moment a newer session
        opens or the assistant leaves its state - which is exactly what a live reply runs into
        when the user talks over her or a follow-up arms - and the reply then never wrote its
        ``render-tap`` line and never closed its turn. The audio bookkeeping runs ungated; the
        session work behind it stays gated, so a stale reply still cannot touch a newer request.
        """
        idle(self._note_reply_end)
        return idle(self._for_session(token, callback), *args)

    def _conversation_idle_status(self) -> str:
        return (
            f"Listening — say “{self.settings.wake_word}” to ask something"
            if self.conversation_active
            else "Ready"
        )

    def _open_reply_followup(self) -> bool:
        """Start the same deadline-bound listening window for spoken and silent replies."""
        # Suppress only the immediate follow-up after Voxa starts radio, television or music:
        # its presenter could otherwise be mistaken for the user. An unrelated player that was
        # already running must not silently turn conversational mode off for every ordinary reply.
        conversation = self.conversation
        if conversation is None or self.assistant.is_paused or self._media_just_started:
            return False
        # A zero duration also clears any earlier follow-up.
        duration = self.settings.followup_seconds
        conversation.open_followup(duration)
        if not conversation._followup_open():
            self._follow_up_token = None
            return False
        # Leave prompt mode unarmed. The controller checks speech onset and
        # rejects narration. A stale timer cannot close a newer deadline.
        self._follow_up_token = self.assistant.token()
        GLib.timeout_add_seconds(max(1, int(round(duration))), self._follow_up_expired,
                                 self._follow_up_token, conversation.followup_deadline)
        return True

    def _on_conversation_speech_done(self, reply_id: int | None = None) -> bool:
        self._open_reply_followup()
        # The window being open means the pipeline IS capturing: the face shows Listening,
        # not a transient Ready that would contradict the open window.
        waiting = self.conversation is not None and (
            self.conversation.waiting_for_prompt or self.conversation._followup_open())
        self.own_speech.finished()
        if self.conversation is not None:
            self.conversation.unmute()
        self._note_reply_end()
        self.assistant.reply_finished(self.assistant.token(), waiting_for_prompt=waiting, reply_id=reply_id)
        self._set_status("Listening for a follow-up…" if waiting else self._conversation_idle_status())
        return False

    def _follow_up_expired(self, token: int, deadline: float | None = None) -> bool:
        """The follow-up window's time ran out (task vfix1c rule B).

        The window's deadline rides with the timer: when a newer reply opened a newer
        window, this stale timer sees a different deadline and leaves it alone. The window
        closes, but the onset record survives, so a sentence whose speech began inside the
        window is still delivered when it finishes (task vconv1 fix 3); a pending prompt turn
        does not survive it, and listening ends here when nothing is in flight.
        """
        conversation = self.conversation
        if token != self._follow_up_token or conversation is None:
            return False
        if deadline is not None and conversation.followup_deadline != deadline:
            return False  # a newer window is open; this timer belongs to an older one
        self._follow_up_token = None
        conversation.expire_followup()
        conversation.waiting_for_prompt = False
        if self.assistant.model.state is AssistantState.LISTENING:
            # Nothing is in flight: listening ends here and the face goes back to Ready.
            self.assistant.abandon(token)
            self._set_status(self._conversation_idle_status())
        return False

    def _on_conversation_speech_error(self, error: str) -> bool:
        if self.conversation is not None:
            self.conversation.unmute()
        self._note_reply_end()
        self._fail_assistant("Speech playback failed")
        self._toast(error)
        self._set_status(self._conversation_idle_status())
        return False

    def _barge_trace(self, event: str, **fields) -> None:
        """Append one line to barge.log beside the action log, so a failed interruption can be explained."""
        try:
            from .agent.actionlog import default_path

            if not speechtrace.on(getattr(self, "settings", None)):
                fields = speechtrace.without_words(fields)
            path = default_path().with_name("barge.log")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 300_000:
                path.write_text("")
            detail = " ".join(f"{key}={value!r}" if isinstance(value, str) else f"{key}={value:.3f}"
                              if isinstance(value, float) else f"{key}={value}" for key, value in fields.items())
            now = time.time()
            stamp = f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int((now % 1) * 1000):03d}"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} {event} {detail}\n")
        except Exception:  # noqa: BLE001 - tracing must never disturb the conversation
            pass

    def _trace_ignored(self, text: str, segment: bytes = b"") -> None:
        """Note speech that had no wake word; keep the last eight clips only while troubleshooting is on (#215)."""
        if not speechtrace.on(getattr(self, "settings", None)):
            self._barge_trace("no-wake", heard=text, seconds=len(segment) / 32000.0)
            return
        try:
            import wave

            from .agent.actionlog import default_path

            self._ignored_count = getattr(self, "_ignored_count", 0) + 1
            slot = self._ignored_count % 8
            self._barge_trace("no-wake", heard=text[:120], seconds=len(segment) / 32000.0, clip=slot)
            if segment:
                with wave.open(str(default_path().with_name(f"ignored-{slot}.wav")), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(16000)
                    out.writeframes(segment)
        except Exception:  # noqa: BLE001 - tracing must never disturb the conversation
            pass

    def _trace_wakeless_dictation(self, text: str) -> None:
        """Task vdict3 (#188 cause 4, #87): a bare "start dictation" needs no wake word.
        Logged as its OWN barge.log event, distinct from the no-wake drops it replaces."""
        self._barge_trace("wakeless-dictation", heard=text[:120])

    # ------------------------------------------- turn stage accounting (issue #69, vspeed1)

    def _stage_journal(self):
        """The turn's stage journal, created on first use; marks are first-wins per stage."""
        journal = getattr(self, "_stage_journal_obj", None)
        if journal is None:
            from .agent.stagejournal import StageJournal
            journal = StageJournal()
            self._stage_journal_obj = journal
        return journal

    def _stage_vad_end(self, when: float | None = None) -> None:
        """Voice activity just ended: open the turn's journal at that instant, hardware in meta."""
        journal = self._stage_journal()
        journal.begin()
        journal.mark("vad_end", when=when)
        journal.set_meta("hardware", self._hearing_device())

    def _hearing_device(self) -> str:
        """The device speech recognition is ACTUALLY running on (issue #188: the
        turn's meta said hardware=gpu while the model silently ran on the CPU).
        What the loaded Whisper model's loader reported; before any load has
        finished, the machine's detected hardware is all there is to say."""
        backend = getattr(getattr(self, "whisper", None), "backend", "") or ""
        if backend.startswith("cuda"):
            return "cuda"
        if backend:
            return "cpu"
        return "gpu" if getattr(self, "_has_gpu", False) else "cpu"

    def _stage_mark(self, stage: str, when: float | None = None) -> None:
        """Mark one stage of the open turn; a no-op when no turn is open."""
        try:
            self._stage_journal().mark(stage, when=when)
        except Exception:  # noqa: BLE001 - accounting must never disturb the conversation
            pass

    def _stage_note_transcription(self, model: str) -> None:
        """The whisper model that transcribed this turn, for the report's model field."""
        try:
            self._stage_journal().set_meta("whisper", str(model))
        except Exception:  # noqa: BLE001
            pass

    def _stage_first_pcm(
        self, when: float, estimated_playback: float | None, generation: int | None = None,
    ) -> None:
        """The sink probe's first buffer: delivery instant plus the estimated playback instant."""
        journal = self._stage_journal()
        journal.mark("first_pcm", when=when, generation=generation)
        if estimated_playback is not None:
            journal.mark("sink_playback", when=estimated_playback, generation=generation)

    def _stage_delivery_gap(self, seconds: float, generation: int | None = None) -> None:
        """One within-reply stall the sink probe saw."""
        self._stage_journal().note_silence(seconds, generation=generation)

    def _stage_reply_start(self) -> None:
        """The reply's speech request: route/tool/model done, sink hooks armed, generation held."""
        journal = self._stage_journal()
        journal.mark("route_done")
        try:
            from .speech import default_supervisor
            journal.set_meta("voice_proc", "up" if default_supervisor().server_running() else "down")
        except Exception:  # noqa: BLE001 - the meta field is a courtesy, never a failure
            pass
        self._stage_generation = journal.generation
        self._stage_piece_end_at = None
        speech = getattr(self, "speech", None)
        if speech is not None:
            from functools import partial

            speech.on_first_pcm = partial(self._stage_first_pcm, generation=self._stage_generation)
            speech.on_delivery_gap = partial(self._stage_delivery_gap, generation=self._stage_generation)

    def _stage_piece_end(self) -> None:
        """A streamed piece finished: stamp the instant the next transition gap is measured from."""
        self._stage_piece_end_at = time.monotonic()

    def _stage_piece_transition(self) -> None:
        """The next piece starts playing: the silence since the previous piece ended is a transition."""
        ended = getattr(self, "_stage_piece_end_at", None)
        if ended is None:
            return
        self._stage_piece_end_at = None
        self._stage_journal().note_silence(
            time.monotonic() - ended, generation=getattr(self, "_stage_generation", None),
        )

    def _stage_reply_end(self) -> None:
        """The reply's audio ended: join the turn's stages and write one ``stage`` record.

        A stale generation (a barge-in replaced the turn) files nothing: the interrupted
        turn is dropped by ``begin()`` and its late end must not ride the newer one.
        """
        generation = getattr(self, "_stage_generation", None)
        if generation is None:
            return
        journal = self._stage_journal()
        journal.mark("reply_end", generation=generation)
        record = journal.close(generation=generation)
        if record is None:
            return
        try:
            from datetime import datetime

            from .agent.actionlog import ActionRecord

            heard = ""
            conversation = getattr(self, "conversation", None)
            if conversation is not None:
                heard = str(getattr(conversation, "last_heard", "") or "")[:160]
            self.action_log.append(
                ActionRecord(
                    time=datetime.now().isoformat(timespec="seconds"),
                    heard=heard,
                    route="stage",
                    detail=record["turn"],
                    timings=record["timings"],
                    gaps=record["gaps"] or None,
                    meta=record["meta"] or None,
                )
            )
        except Exception:  # noqa: BLE001 - logging must never break the reply
            pass
