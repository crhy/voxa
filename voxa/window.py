from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import gi

gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

from . import (  # noqa: E402
    apps,
    documents,
    faceinstall,
    factsdb,
    mail,
    p2p,
    smallbrain,
    speechfit,
    spellings,
    wakelabel,
    welcome,
)
from .agent import (  # noqa: E402
    hearing,
    host,
    intent_fallback,
    intents,
    interpreter,
    issueflow,
    livetv,
    mailflow,
    planner,
    radio,
    repeat,
    saveflow,
    ui,
)
from .agent.actionlog import ActionLog, ActionRecord  # noqa: E402
from .agent.bigbrain import BigBrain  # noqa: E402
from .agent.brainreview import ReviewCaseLog, Reviewer  # noqa: E402
from .agent.host import host_command  # noqa: E402
from .agent.host import spawn as host_spawn  # noqa: E402
from .agent.player import active_player  # noqa: E402
from .agent.player import attach_render_timeline as attach_media_render_timeline  # noqa: E402
from .agent.profile import profile_forget, profile_get, profile_set  # noqa: E402
from .agent.progress import working_caption  # noqa: E402
from .agent.registry import ToolError  # noqa: E402
from .agent.reminders import ReminderStore, focus_phrase, reminder_phrase, timer_phrase  # noqa: E402
from .agent.result import ToolResult  # noqa: E402
from .agent.routines import (  # noqa: E402
    Routine,
    RoutineStore,
    create_reply,
    delete_reply,
    list_reply,
    parse_create,
    parse_delete,
    parse_list,
    parse_schedule,
    parse_unschedule,
    schedule_reply,
    schedule_text,
    unschedule_reply,
)
from .agent.spoken_text import format_dictation, parse_dictation_control  # noqa: E402
from .agent.suggest import Suggestion, SuggestionState, suggest  # noqa: E402
from .agent.tools import (  # noqa: E402
    anc,
    browser,
    compiz,
    contacts,
    convosummary,
    default_registry,
    events,
    extract,
    github,
    media,
    meeting_notes,
    profile,
    projectsteps,
    rebook,
    slides,
    textedit,
    transcribe_file,
    translate,
    trips,
    typing,
    windows,
)
from .agent.tools import briefing as briefing_tool  # noqa: E402
from .agent.tools import interpreter as interpreter_tools  # noqa: E402
from .agent.tools import mailread as mailread_tools  # noqa: E402
from .agent.turnlog import TurnLog  # noqa: E402
from .anc import Aec3Canceller, aec3_available  # noqa: E402
from .anc import EchoCanceller as AncCanceller  # noqa: E402
from .attribution import ECHO, MIN_REFERENCE_POWER, SourceEvidence, attribute  # noqa: E402
from .attribution import EchoPathBaseline as _EchoPathBaseline  # noqa: E402
from .audio import AudioCapture, AudioDevice, webrtc_available  # noqa: E402
from .backend import AIBackend, backend_label, client_for  # noqa: E402
from .backend import chat_model as backend_chat_model  # noqa: E402
from .bargectl import HOLD, YIELD, BargeInController, BargeOutcome  # noqa: E402
from .bargein import TurnStateMachine  # noqa: E402
from .catalog import CatalogUnavailable, load_catalog, refresh_and_cache, refresh_due  # noqa: E402
from .config import ConfigStore  # noqa: E402
from .controller import AssistantController, ControllerPorts  # noqa: E402
from .conversation import (  # noqa: E402
    ConversationController,
    ConversationHistory,
    strip_wake_word,
)
from .dictation import DictationController  # noqa: E402
from .dtln import DtlnCanceller, dtln_available  # noqa: E402
from .echo import (  # noqa: E402
    default_monitor_source,
    remove_leftover_devices,
)
from .endpoint import EndpointPolicy  # noqa: E402
from .generation import Generation  # noqa: E402
from .hardware import (  # noqa: E402
    Gpu,
    GpuPollPolicy,
    GpuUsage,
    detect_available_model_memory_gb,
    detect_gpu_devices,
    detect_gpus,
    plan_gpu_work,
    reserved_gpu_gb,
    sample_gpu_usage,
)
from .hearing import HearingDirector, HearingSample  # noqa: E402
from .idle_mixin import IdleMotionMixin  # noqa: E402
from .installer import ollama_installed  # noqa: E402
from .jointgate import feed_joint_frames  # noqa: E402
from .listening_mixin import ScriptedListeningMixin  # noqa: E402
from .livedictation import LiveDictationSession  # noqa: E402
from .model_choices import NOT_INSTALLED_SUFFIX, model_choices  # noqa: E402
from .modelwait import wait_for_models  # noqa: E402
from .ollama import OllamaClient, OllamaError, disk_models, installed_choice, strip_reasoning  # noqa: E402
from .onset import level_dbfs, power_dbfs  # noqa: E402
from .ownspeech import OwnSpeech  # noqa: E402
from .pausepolicy import exit_action as paused_exit_action  # noqa: E402
from .pausepolicy import may_speak, reminder_action, wake_allowed  # noqa: E402
from .pausewords import is_pause_request  # noqa: E402
from .preferences_mixin import PreferencesMixin  # noqa: E402
from .query_controller import (  # noqa: E402
    QueryController,
    QueryHooks,
)
from .replylang import LANGUAGES, is_only_a_language_request, language_voice, note_reply_language, requested_language  # noqa: E402
from .server import SERVER_FAILED, SERVER_READY, SERVER_STARTING, SERVER_UNAVAILABLE, AiServerManager  # noqa: E402
from .speakstream import SentenceFeeder, looks_like_reasoning  # noqa: E402
from .speech import SpeechService, ensure_local_voice_server, pop_next_speakable, set_gpu_env_provider  # noqa: E402
from .teardown_mixin import TeardownMixin  # noqa: E402
from .theme import host_theme_is_dark, initial_size  # noqa: E402
from .timeline import RenderTimeline  # noqa: E402
from .transcription import WhisperService  # noqa: E402
from .turngate import LiveTurnDirector  # noqa: E402
from .ui import clipboard  # noqa: E402
from .ui.avatars import describe_characters, find_character, get_avatar  # noqa: E402
from .ui.focus_window import overlay_supported  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402
from .ui.legacy_view import LegacyCallbacks, LegacyView  # noqa: E402
from .ui.live_face import LiveFaceClient, decode_audio_to_pcm16k  # noqa: E402
from .ui.model_selector import ai_status_for_backend, gpu_status_detail  # noqa: E402
from .ui.preferences_constants import (  # noqa: E402
    MODEL_WAIT_ATTEMPTS,
    MODEL_WAIT_DELAY,
)
from .ui.radio_picker import RadioPicker  # noqa: E402
from .ui.shell import AssistantShell, build_header  # noqa: E402
from .ui.spaced_palette import install_spaced_palette  # noqa: E402
from .ui.state import AssistantModel, AssistantState, commit_face_state  # noqa: E402
from .ui.styles import install_styles  # noqa: E402
from .ui.welcome_dialog import WelcomeDialog  # noqa: E402
from .voicedetect import SPEECH_PLAYBACK_THRESHOLD, DoubleTalkGate, VoiceDetector  # noqa: E402

log = logging.getLogger("voxa.window")

# Conversation mode's wake-word phase runs continuously in the background, so
# it always uses this small model instead of whichever (possibly much
# larger) model the user picked for real dictation — that one only has to
# run once per turn, after the wake word is actually heard.
WAKE_WHISPER_MODEL = "tiny"
# How long a number or a station name is taken as the answer to the open station list.
RADIO_CHOICE_SECONDS = 45.0
MEDIA_START_TOOLS = frozenset({"play_radio", "play_tv", "play_music", "play_video", "play_youtube"})
# The "Graphics card" row of Preferences (crhy/voxa#9). The first two entries are
# fixed; detected cards are appended after them, in detect_gpus() order.
# A few turns of history keeps the model aware of what was just said without
# letting a long hands-free session grow the prompt unboundedly.
CONVERSATION_HISTORY_MESSAGES = 24
CONVERSATION_SYSTEM_PROMPT = (
    "You are Voxa, a hands-free voice assistant on the user's desktop. Keep "
    "answers short and conversational — one or two sentences — since they are spoken aloud. "
    "Answer only from what you actually know; if you are not sure, say so plainly rather than "
    "guessing or inventing a confident-sounding fact. "
    "You cannot perform actions in this reply: never say you opened, closed, sent, played, "
    "saved, deleted, booked or changed anything. If the user asked for an action you cannot "
    "perform, say you could not do it and suggest how to phrase it as a direct command. "
    "Never use emoji or Markdown in a spoken reply."
)
FALSE_CLAIM_REPLY = (
    "I couldn't do that. Try saying it as a direct command, like “close Brutal Chess”."
)
# Barge-in: the decision (grace period, level gate, own-voice check) lives in voxa/bargectl.py
# so the hearing bench can drive exactly the same logic; the constants and the counters are
# there, the effects (stopping the reply, unmuting, arming the prompt) are here.
# How long the high-resolution face server may take to load its model before Voxa gives up on it.
FACE_SERVER_START_SECONDS = 90.0
# Version 6 adds the loopable idle clip so the silent High face keeps moving at no GPU cost;
# version 5 gated neural rendering against the real audio playback clock, so prepared or
# paused speech still stays in step with the voice.
LIVE_FACE_PROTOCOL_VERSION = 6


def face_server_command() -> list[str] | None:
    """The command that starts the face server on the host, or None when it is not installed.

    $VOXA_FACE_SERVER overrides the search. The script is looked for on the HOST (Voxa may be sandboxed).
    """
    override = os.environ.get("VOXA_FACE_SERVER", "").strip()
    home = os.path.expanduser("~")
    candidates = [override] if override else [
        f"{home}/.local/share/voxa/face-server/run-face-server.sh",
    ]
    for path in candidates:
        try:
            found = subprocess.run(host_command(["test", "-x", path]), check=False, timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            found = False
        if found:
            # Five diffusion steps retain the detail that distinguishes High.
            # The frame rate must match LIVE_FACE_FPS below.
            return [path, "--steps", "5", "--max-fps", str(LIVE_FACE_FPS)]
    return None


# High facial quality: keep enough generated video ahead of the audio clock to
# absorb one slow neural frame.  The GPU-friendly renderer is deliberately
# paced at playback speed, so starting audio before this cushion exists leaves
# the face permanently behind; its cold first frame can take roughly 400 ms.
LIVE_FACE_HEAD_START = 0.16
LIVE_FACE_MAX_HOLD = 0.65
LIVE_FACE_STALL_SECONDS = 6.0
LIVE_FACE_SIZE = 384
# Motion is still predicted on Ditto's native 25 fps timeline, then sampled
# across the whole gesture at this rate before the expensive render stages.
# The face server's fp16/compiled render path (face-server/face_server.py)
# keeps 15 fps on time with about 42% whole-GPU use while talking, below the
# roughly 50% the old path needed for 12 fps (RTX 4070, 14 October).
LIVE_FACE_FPS = 15
LIVE_FACE_PROGRESS_INTERVAL = 0.20


# How long the model list waits for an AI server that Voxa has only just started.




def audio_output_state() -> str:
    """One-line snapshot of the real output Voxa speaks to, for the reply log.

    A silent Voxa is usually a muted or turned-down sink, so each reply logs the
    device it played to, that device's mute state and stream volume. Read-only
    pactl queries; any failure degrades to "unknown" rather than raising.
    """
    def pactl(*args: str) -> str:
        try:
            result = subprocess.run(
                ["pactl", *args], capture_output=True, text=True, timeout=2.0, check=False
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return result.stdout if result.returncode == 0 else ""

    default = pactl("get-default-sink").strip()
    listing = pactl("list", "sinks")
    if not listing:
        return "device=unknown mute=unknown volume=unknown (no pactl)"
    blocks = [b for b in re.split(r"(?m)^Sink #", listing) if "Name:" in b]
    chosen, name_m = None, None
    for block in blocks:
        found = re.search(r"Name: (\S+)", block)
        if found and (not default or found.group(1) == default):
            chosen, name_m = block, found
            break
    if chosen is None and blocks:
        name_m = re.search(r"Name: (\S+)", blocks[0])
        chosen = blocks[0]
    if chosen is None:
        return "device=unknown mute=unknown volume=unknown"
    device = name_m.group(1) if name_m else "unknown"
    mute = re.search(r"Mute: (\w+)", chosen)
    volume = re.search(r"Volume:.*?(\d+)%", chosen)
    base = re.search(r"Base Volume:.*?(\d+)%", chosen)
    return (
        f"device={device} "
        f"mute={mute.group(1) if mute else 'unknown'} "
        f"volume={volume.group(1) if volume else 'unknown'}% "
        f"base_volume={base.group(1) if base else 'unknown'}%"
    )


_WEBSITE_REQUEST = re.compile(
    r"(?P<verb>open|go to|show me)\s+(?P<det>the|that|their)\s+(?P<noun>website|site|page)"
    r"(?:\s+for\s+(?P<words>.+))?",
    re.IGNORECASE,
)


def website_request(text: str) -> tuple[str, str | None] | None:
    """Match an "open the website"-style phrase.

    Returns ("page", words) when the noun is "page" (open the full URL), ("site", words)
    otherwise (open scheme + host only); words are the trailing "for <words>" search
    terms, or None when the phrase stands alone. None when the text is not such a phrase.
    """
    match = _WEBSITE_REQUEST.fullmatch(text.strip())
    if match is None:
        return None
    kind = "page" if match.group("noun") == "page" else "site"
    words = match.group("words").strip() if match.group("words") else None
    return kind, words




class MainWindow(IdleMotionMixin, PreferencesMixin, TeardownMixin, ScriptedListeningMixin, Adw.ApplicationWindow):
    def __init__(self, application: Adw.Application) -> None:
        super().__init__(application=application)
        self.set_title("Voxa")
        self.set_default_size(*initial_size(None))
        self.set_size_request(850, 600)

        self.config_store = ConfigStore()
        self.settings = self.config_store.load()
        # Task vd02b (crhy/voxa#117): the swarm fetch and the seeding cap read the
        # p2p_seed / p2p_upload_kbps settings; smallbrain downloads stay pure.
        p2p.configure(self.settings.p2p_seed, self.settings.p2p_upload_kbps)
        # Task vd03b: the Spaced fact base answers before the model does; the release's
        # database and the first read of ~/factbase/done happen off the UI thread.
        factsdb.start_factbase()
        server_logs = Path(GLib.get_user_cache_dir()) / "voxa" / "server"
        self.ai_server = AiServerManager(self.settings, log_dir=server_logs)
        self._server_action_lock = threading.Lock()
        self._server_generation = 0
        # g138c (#138): one token per worker family whose idle() completions
        # touch UI, speech or settings. The worker captures the value when it
        # starts; its completion checks is_current() before changing anything.
        # Re-starting the work or pressing OFFLINE calls bump().
        self._gpu_generation = Generation()
        self._hardware_generation = Generation()
        self._install_generation = Generation()
        self._welcome_generation = Generation()
        self._whisper_generation = Generation()
        self._dictation_generation = Generation()
        self._model_manager_generation = Generation()
        self.style_manager = Adw.StyleManager.get_default()
        # Follow the Spaced desktop theme when this machine has one: load ~/.config/spaced/libadwaita.css and read theme.json's "dark" flag. Returns None on a non-Spaced machine, leaving libadwaita's default behaviour in place.
        self._spaced_palette = install_spaced_palette(style_manager=self.style_manager)
        self._apply_appearance()
        self.whisper = WhisperService()
        self.wake_whisper = WhisperService()
        # Task vx32: Maggie's voice server is steered onto the chosen card the
        # same way the brain and the face are. The provider is asked at every
        # start, so a change reaches the next start without restarting Voxa.
        set_gpu_env_provider(self._voice_gpu_env)
        self.audio = AudioCapture()
        # Roadmap task 1: one render timeline for the app. The playback paths submit the PCM they hand
        # the speakers (voxa/speech.py attaches a tee immediately before each sink); the capture path
        # answers "what was audible when this microphone chunk was sampled" from it. The whole-sink
        # monitor remains selectable (VOXA_ECHO_REFERENCE=monitor) for a machine where the tap cannot
        # attach; it is not the default, because it contains every application's audio.
        self.render_timeline = RenderTimeline()
        self.speech = SpeechService()
        self.speech.attach_render_timeline(self.render_timeline)
        attach_media_render_timeline(self.render_timeline)
        ensure_local_voice_server(self.settings.tts_voice)  # vx19: Maggie is supervised from startup
        self.dictation: DictationController | None = None
        self.listening = False
        self.conversation: ConversationController | None = None
        self.conversation_active = False
        # Earlier turns of the current hands-free conversation, sent to the
        # model as a chat message list so it can follow the thread.
        self._conversation_history = ConversationHistory(
            self._conversation_system_prompt(), CONVERSATION_HISTORY_MESSAGES
        )
        # Barge-in bookkeeping: the level gate, when the reply started being spoken, and
        # the text being spoken now / the piece before it (own-voice check). The decision
        # itself is voxa/bargectl.py, shared with the hearing bench.
        self._barge_ctl = BargeInController(trace=self._barge_trace)
        # Roadmap task 9 re-plan (f181): a candidate window that closed undecided (HOLD) still
        # owes its never-completed pinned span to the record - but the handover runs through
        # the promote_wait (voxa/capture.py::promote_wait), so while the joint suspect / turn
        # state / arriving-speech verdicts are open the span is NOT handed over mid-speech.
        # This flag keeps that debt across frames; _hearing_evidence retries the handover at
        # the suspect's close, and consumed ids mean a retry can never re-promote.
        self._promote_hold_pending = False
        # Roadmap task 8 (f174): the explicit turn states on the shipped chain. It reads the joint
        # double-talk gate's suspect (f173) to duck her OWN stream, the candidate words to yield,
        # and a false alarm to resume at the last word boundary. Pure/GTK-free (voxa/turngate.py).
        self._turn = LiveTurnDirector(TurnStateMachine())
        # Task A3: the decision, the evidence windows and the candidate transcript run on the
        # hearing thread; this thread submits frames and receives decisions. The thread lives for
        # the window's whole life (it polls a bounded queue, idle when nothing is queued) so the
        # order of reply-start / reply-end commands and level samples is the order they happened.
        self._hearing = HearingDirector(controller=self._barge_ctl,
                                        on_decision=self._on_hearing_decision,
                                        trace=self._barge_trace)
        self._hearing.start()
        # When the last level sample was taken, so a sample can say how much AUDIO it stands for.
        self._barge_sample_at = 0.0
        # Task v11d (Claude's 21:20 note, item 3): the echo-health figure said everything and
        # nothing - it was read at reply END, when the reference has gone silent again
        # (every live line: reference_db=0.000 explained_db=-0.000). While she speaks, the
        # frame clock sums the echo-path readings; the reply's line reports the MEAN over the
        # reply, which is the only honest single number.
        self._echo_health_sum = [0.0, 0.0, 0.0, 0]  # ref, explained, residual, frames
        self._latest_level_raw = 0.0
        # Attribution evidence (handoff 6.3): the echo path's own recent residual level, so a
        # residual only counts when it stands above what THIS path usually leaves behind.
        self._echo_baseline = _EchoPathBaseline()
        # Echo filter: remembers what Voxa is saying so a mic transcript that is
        # (part of) Voxa's own sentence is dropped, not heard as the user (issue #88).
        self.own_speech = OwnSpeech()
        # Roadmap task 7 (f175): the ± window (ms) of the word-timed evidence - a heard word may
        # sit this far from the word her speakers were audible reading and still be a time-matched
        # echo candidate (ownspeech.WORD_WINDOW_MS; swept 200/400/600 on the bench).
        self._word_window_ms = 400.0
        # The wall-clock moment the current reply began reaching the speakers: the anchor the
        # edge-tts word offsets (which begin at 0 with the reply) are filed against.
        self._reply_audible_anchor: float | None = None
        # The conversation turn whose user message was just pushed, so a stale
        # finish/error callback can't untangle history built by a newer turn.
        self._pending_user_generation: int | None = None
        # Language the current session's answers must be in (None = the
        # character's own language); set by a "…in German" style request.
        self._reply_language: str | None = None
        # The last question actually asked, so a bare "in German" can re-answer it.
        self._last_user_prompt: str | None = None
        # Interpreter mode (#66): one session alternating two languages. The tools
        # module owns the single object, so the spoken commands and the microphone
        # pipeline always see the same pair.
        self.interpreter_session = interpreter_tools.SESSION
        self.query_cancel = threading.Event()
        # True while the OFFLINE button's slow stops run on their own thread (vx13).
        self._offline_teardown_running = False
        self.devices: list[AudioDevice] = []
        self.ollama_models: list[str] = []
        self._models_unreachable = False  # the picker shows "<backend> not running", not a real model
        self._progress_source = 0
        self._level_source = 0
        self._latest_level = 0.0
        self._query_generation = 0
        # g138d (#138 part 1): the AI query pipeline itself lives in QueryController;
        # this window keeps the status line, the picker, the toasts and the buttons
        # and hands them to the controller as hooks. The window still owns the
        # query-generation registry (OFFLINE and the other request paths bump it);
        # the controller reports every completion tagged with its generation.
        # crhy/voxa#116: the vb02 big-brain client and the opt-in local turn log
        # travel with it, so the controller can route each free-form turn between
        # the two brains and record which of them answered.
        self._big_brain = BigBrain(self.settings)
        self._turn_log = TurnLog(enabled=bool(self.settings.turn_log))
        # vb04: the big brain reviews the little brain's spoken answers in the
        # background; every disagreement is logged for spaced-0.8b's training data.
        self._reviewer = Reviewer(
            lambda question, answer, context: self._big_brain.review_verdict(question, answer, context),
            case_logger=ReviewCaseLog(),
        )
        self._query = QueryController(
            backend=lambda: self._ai_client(),
            ui=QueryHooks(
                schedule=idle,
                current=self._query_is_current,
                query_generation=lambda: self._query_generation,
                new_query=self._begin_query,
                status=self._set_status,
                status_busy=lambda text: self._set_status(text, True),
                toast=self._toast,
                assistant_state=self._set_assistant_state,
                idle_status=self._conversation_idle_status,
                set_busy=lambda sensitive: self.ask_button.set_sensitive(sensitive),
                show_reply=self._replace_reply,
                show_answer=lambda text: self.shell.exchange_panel.show_answer(text),
                append_batch=self._append_response,
                task_end=self._end_query_task,
                assistant_active=lambda: self.assistant.is_active,
                reply_finished=lambda waiting: self.assistant.reply_finished(
                    self.assistant.token(), waiting_for_prompt=waiting
                ),
                fail_assistant=self._fail_assistant,
                conversation_active=lambda: self.conversation_active,
                waiting_for_prompt=lambda: self.conversation is not None and self.conversation.waiting_for_prompt,
                speak=self._conversation_speak,
                early_speech_finish=self._early_speech_finish,
                reset_early_speech=lambda: setattr(self, "_early", None),
                auto_speak_enabled=lambda: bool(self.settings.auto_speak),
                auto_speak=self.speak_response,
                read_notes_aloud=lambda: bool(self.settings.read_notes_aloud),
                log_action=self._log_action,
                cmd_timings=self._cmd_timings,
                tool_ran=lambda: self._tool_ran_for_request,
                web_enabled=lambda: self.settings.web_search != "never",
                web_mode=lambda: self.settings.web_search,
                web_search_started=self._on_web_search,
                web_unavailable=self._on_web_unavailable,
                ticker_start=lambda callback: GLib.timeout_add(1000, callback),
                ticker_stop=lambda source: GLib.source_remove(source),
                restart_backend=lambda: self.ai_server.start(),
                managed_backend=lambda: self.settings.ai_backend in ("ollama", "llamacpp"),
                # vxr2 (crhy/voxa#9): a brain that ran out of memory is moved off the
                # full card to the one chosen, and the question asked again.
                recover_memory_error=lambda: self.ai_server.recover_from_memory_error(),
                models_refreshed=self._refresh_ollama_models,
                backend_label=self._backend_label,
                chat_model=self._chat_model,
                tools=lambda: self.tools,
                current_cancel=lambda: self.query_cancel,
                browser_step=self._show_browser_step,
                open_url=lambda url, original: self._run_tool(
                    intents.ToolCall("open_url", {"url": url}), original
                ),
                # vb04: a review correction is spoken only when she is idle: not
                # THINKING/WORKING/SPEAKING mid-reply; the conversation's own mute
                # and echo filter cover the microphone while she speaks.
                reply_running=lambda: (
                    self.assistant.model.state
                    in (AssistantState.THINKING, AssistantState.SPEAKING, AssistantState.WORKING)
                ),
            ),
            history=self._conversation_history,
            big_brain=self._big_brain,
            turn_log=self._turn_log,
            reviewer=self._reviewer,
        )
        self._hardware_summary = "Detecting your hardware…"
        self._suggested_models: list[str] = []
        # What the hardware sweep measured, kept so the brains page can say which
        # rungs are worth this machine's memory before anything is downloaded.
        self._available_model_gb: float | None = None
        self._install_cancel = threading.Event()
        self._installing = False
        self._has_gpu = False
        self._gpu_poll_stop: threading.Event | None = None
        # The cards this machine has, as hardware.detect_gpus() listed them; the
        # status dot reads this.
        self._detected_gpus: tuple[Gpu, ...] = ()
        # The "Graphics card" row of Preferences, set when that dialog is built.
        self._gpu_row = None
        # The plain status line under that row (task vx32): what runs where now.
        self._gpu_status_label = None
        self._gpu_row_updating = False
        # Watches real transcription speeds and offers a lighter model when dictation lags.
        self._rtf_guard = speechfit.RtfGuard()
        self._rtf_asked: set[str] = set()
        self._rtf_saved_at = 0.0
        self._model_combo_updating = False
        # Set when the window starts closing, so callbacks that arrive afterwards do nothing.
        self._closing = False
        self._follow_up_token: int | None = None
        self._radio_picker: RadioPicker | None = None
        self._radio_choice_until = 0.0
        self._picker_is_tv = False
        self._media_just_started = False
        self._last_tool_started = ""
        self._app_cache: list[apps.DesktopApp] | None = None
        # Tools the router can call directly, without ever asking the model.
        self.tools = default_registry()
        windows.ON_LOCK = self._pause_now
        windows.QUIT = lambda: self.get_application().quit()
        textedit.ask_model = lambda messages: self._ai_client().generate_stream(model=self._chat_model(), prompt=messages[-1]["content"], cancel_event=threading.Event(), on_chunk=lambda chunk: None, messages=messages)
        media.get_my_channel = lambda: self.settings.youtube_channel
        media.set_my_channel = self._save_youtube_channel
        github.set_owner = self._save_github_owner
        ui.say = lambda text: idle(self._say_notice, text)
        contacts.get_contacts = lambda: self.settings.contacts
        contacts.save_contacts = self._save_contacts
        profile.get_profile = lambda field: profile_get(self.settings, field)
        profile.save_profile = self._save_profile
        textedit.read_clipboard = clipboard.read_text
        translate.ask_model = lambda messages: textedit.ask_model(messages)
        browser.ask_model = lambda messages: textedit.ask_model(messages)
        events.ask_model = lambda messages: textedit.ask_model(messages)
        convosummary.ask_model = lambda messages: textedit.ask_model(messages)
        meeting_notes.ask_model = lambda messages: textedit.ask_model(messages)
        convosummary.get_history = lambda: list(self._conversation_history.messages() or [])
        projectsteps.ask_model = lambda messages: textedit.ask_model(messages)
        trips.ask_model = lambda messages: textedit.ask_model(messages)
        extract.ask_model = lambda messages: textedit.ask_model(messages)
        rebook.ask_model = lambda messages: textedit.ask_model(messages)
        slides.ask_model = lambda messages: textedit.ask_model(messages)
        translate.speak_in = self._speak_next_reply_in
        interpreter_tools.ask_model = lambda messages: textedit.ask_model(messages)
        interpreter_tools.speak_in = self._speak_next_reply_in
        briefing_tool.get_location = lambda: self.settings.home_location
        anc.get_echo_mode = lambda: getattr(self.settings, "echo_mode", "voxa")
        anc.set_echo_mode = self._save_echo_mode
        textedit.write_clipboard = clipboard.write_text
        # Every command Voxa hears is logged here, so we can see what works.
        self.action_log = ActionLog()
        # True once a tool or app has run for the request being answered; the
        # ordinary chat path uses it to avoid rewriting a reply that followed a
        # real action.
        self._tool_ran_for_request = False
        # Coaching suggestions: remembers what was offered and dismissed.
        self.suggestion_state = SuggestionState(self.action_log.path.parent / "suggestions.json")
        # Timers and reminders: kept in a JSON file next to the action log so they
        # survive a restart; a 5-second tick delivers the ones whose time has come.
        self.reminder_store = ReminderStore(self.action_log.path.parent / "reminders.json")
        self._reminders_source = GLib.timeout_add_seconds(5, self._reminders_tick)
        # Routines: one phrase runs several commands, kept in a JSON file next to
        # the action log. A matched routine queues its steps; each runs through the
        # normal router, drained one at a time as the previous step finishes.
        self.routine_store = RoutineStore(self.action_log.path.parent / "routines.json")
        self._routine_queue: list[str] = []
        self._routine_active = False
        # Routines already fired by the 5-second clock this day, so a scheduled run happens
        # once per weekday and time instead of a dozen times in the same minute.
        self._routine_fired: set[tuple[str, int | None, tuple[int, int] | None]] = set()
        self._routine_fired_date = datetime.now().date()
        # Dictation mode: utterances go straight into the focused window instead
        # of the model, until the user says "stop dictating".
        self._external_dictation = False
        self._issue_flow: issueflow.IssueFlow | None = None
        self._mail_flow: mailflow.MailFlow | None = None
        self._save_flow: saveflow.SaveFlow | None = None
        self._last_tool_call = None
        self._welcome_followup = False
        self._last_dictated = ""
        # The single source of truth for what the assistant is doing; the shell renders it.
        self.assistant_model = AssistantModel()
        # ACTIVE / OFFLINE and every stale-callback decision go through this controller.
        self.assistant = AssistantController(
            self.assistant_model,
            ControllerPorts(
                start_listening=self._port_start_listening,
                stop_listening=self._port_stop_listening,
                stop_speech=self._port_stop_speech,
                cancel_inference=self._port_cancel_inference,
                microphone_active=lambda: self.audio.is_active,
            ),
        )
        self._start_failure = ""
        self._query_task_id: str | None = None
        self._announced_ready = False
        self._activate_when_ready = False
        install_styles()

        self._build_ui()
        self._install_actions()
        self._refresh_devices()
        self._refresh_ollama_models()
        self._detect_hardware_async()
        self._load_whisper(self.settings.whisper_model)
        self._load_wake_whisper()
        self._start_ai_server_async()

    def _save_youtube_channel(self, handle: str) -> None:
        self.settings.youtube_channel = handle
        self.config_store.save(self.settings)

    def _save_github_owner(self, owner: str) -> None:
        self.settings.github_owner = owner
        self.config_store.save(self.settings)

    def _save_contacts(self, contacts: dict[str, str]) -> None:
        self.settings.contacts = contacts
        self.config_store.save(self.settings)

    def _save_profile(self, field: str, value: str) -> None:
        """Save or clear one profile field; an empty value means forget it."""
        if value:
            profile_set(self.settings, field, value)
        else:
            profile_forget(self.settings, field)
        self.config_store.save(self.settings)

    def _save_echo_mode(self, mode: str) -> None:
        self.settings.echo_mode = mode
        self.settings.echo_mode_user_picked = True
        self.config_store.save(self.settings)
        self._apply_echo_mode()

    def _on_echo_row_changed(self, row: Adw.ComboRow, _property) -> None:
        modes = self._echo_mode_choices()
        self._save_echo_mode(modes[min(row.get_selected(), len(modes) - 1)])

    def _echo_mode_choices(self) -> list[str]:
        """The echo modes this machine offers, in the order the picker lists them. dtln is the
        default (Hearing 2 h04) and appears only when the neural stage can actually run here."""
        modes = ["voxa", "off"]
        if aec3_available():
            modes.insert(1, "aec3")
        if webrtc_available():
            modes.insert(len(modes) - 1, "webrtc")
        if dtln_available()[0]:
            modes.insert(0, "dtln")
        return modes

    def _apply_echo_mode(self) -> None:
        mode = getattr(self.settings, "echo_mode", "voxa")
        if mode == "aec3":
            self.audio.set_echo_mode("aec3", self._choose_reference_source())
        elif mode in ("voxa", "dtln"):
            self.audio.set_echo_mode(mode, self._choose_reference_source())
        elif mode == "webrtc":
            self.audio.set_echo_mode("webrtc", self._choose_reference_source())
        else:
            self.audio.set_echo_mode("off")

    def _load_wake_whisper(self) -> None:
        # Runs quietly in the background: conversation mode falls back to the
        # main model (see start_conversation_mode) if this isn't ready yet,
        # so a slow or failed load here should never block anything.
        self.wake_whisper.load_async(
            WAKE_WHISPER_MODEL,
            lambda _name, _backend: None,
            lambda error: idle(self._toast, f"Wake-word model failed to load: {error}"),
            gpu_device=self.settings.gpu_device,
        )

    def _build_ui(self) -> None:
        self.toast_overlay = Adw.ToastOverlay()
        toolbar = Adw.ToolbarView()
        self.set_content(toolbar)

        menu = Gio.Menu()
        menu.append("Preferences", "win.preferences")
        menu.append("Transcript and dictation…", "win.transcript")
        menu.append("Keyboard Shortcuts", "win.shortcuts")
        menu.append("About Voxa", "app.about")
        # The assistant shell is the production interface. Everything it shows is
        # rendered from self.assistant_model; the window only wires callbacks.
        wakelabel.set_wake(self.settings.wake_word)
        self.shell = AssistantShell(self.assistant_model, self.settings)
        self.shell.on_active = self._on_shell_active
        self.shell.on_offline = self._on_shell_offline
        self.shell.on_pause = self._on_shell_pause
        self.shell.on_model_selected = self._on_shell_model_selected
        self.shell.on_backend_selected = self._on_shell_backend_selected
        self.shell.on_character_selected = self._on_shell_character_selected
        self.shell.on_face_mode_selected = self._on_shell_face_mode_selected
        self.shell.set_characters(self.settings.character_id)
        self.shell.on_present = self.present
        if overlay_supported():
            self.shell.enable_focus_window(self.present)
        self.shell.face_quality.set_mode(self.settings.face_mode)
        self.shell.face_quality.set_sensitive(bool(self.settings.character_id))
        self._live_client: LiveFaceClient | None = None
        GLib.timeout_add(250, self._sync_listening_caption)
        GLib.timeout_add(500, self._sync_window_focus)
        # High is offered only when the face server answers; the check runs off the GTK thread.
        self._refresh_live_available()
        toolbar.add_top_bar(build_header(menu, self.shell.character_picker))
        # Attachments are a later milestone (issue #7 section 16); until then the paperclip
        # says so instead of silently doing nothing.
        self.shell.attachment_button.set_sensitive(False)
        self.shell.attachment_button.set_tooltip_text("Attaching files is coming in a later update")
        self.toast_overlay.set_child(self.shell)
        toolbar.set_content(self.toast_overlay)

        self._legacy_window: Adw.Window | None = None
        self._build_legacy_ui()

    def _build_legacy_ui(self) -> None:
        """The original dictation/transcript interface, kept fully working.

        It is built but not attached to the main window: the new assistant shell is
        the production view. It is reachable from the menu ("Transcript and
        dictation...") and through the existing keyboard shortcuts, in a secondary
        window, so no capability was lost. The view itself lives in
        :class:`voxa.ui.legacy_view.LegacyView`; every widget it builds is aliased
        back onto this window under the name the rest of the code already uses.
        """
        legacy = LegacyView(
            LegacyCallbacks(
                record_toggled=self._on_record_toggled,
                conversation_toggled=self._on_conversation_toggled,
                copy=self.copy_transcript,
                copy_reply=self.copy_response,
                clear=self.clear_all,
                ask=self.ask_ai,
                speak=self.speak_response,
                stop=self.stop_current_work,
                model_selected=self._on_model_selected,
            )
        )
        self._legacy_view = legacy.view
        for name in LegacyView.WIDGET_NAMES:
            setattr(self, name, getattr(legacy, name))

    def _install_actions(self) -> None:
        actions = {
            "preferences": self.show_preferences,
            "transcript": self.show_transcript_window,
            "shortcuts": self.show_shortcuts,
            "record": self.toggle_recording,
            "conversation": self.toggle_conversation,
            "ask": self.ask_ai,
            "copy": self.copy_transcript,
            "copy-response": self.copy_response,
            "clear": self.clear_all,
        }
        for name, callback in actions.items():
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", lambda _a, _p, cb=callback: cb())
            self.add_action(action)
        app = self.get_application()
        app.set_accels_for_action("win.record", ["<Control>r"])
        app.set_accels_for_action("win.conversation", ["<Control><Shift>r"])
        app.set_accels_for_action("win.ask", ["<Control>Return"])
        app.set_accels_for_action("win.copy", ["<Control><Shift>c"])
        app.set_accels_for_action("win.copy-response", ["<Control><Shift>v"])
        app.set_accels_for_action("win.clear", ["<Control>l"])
        app.set_accels_for_action("win.preferences", ["<Control>comma"])

    # ---------------------------------------------- the assistant shell's controls

    def _on_shell_active(self) -> None:
        self._start_ai_server_async()
        self._activate_when_ready = False
        if self.assistant.activate():
            return
        if self._activate_when_ready:
            # Whisper is still loading: keep waiting and say so under the face (no toast).
            self.assistant_model.set_state(
                AssistantState.OFFLINE,
                "Getting ready… — Loading the speech model — I'll start listening as soon as it's ready",
            )
        elif self._start_failure:
            self.assistant_model.set_state(
                AssistantState.OFFLINE,
                f"Can't start listening — {self._start_failure}",
            )

    def _on_shell_offline(self) -> None:
        self._activate_when_ready = False
        # Pressing Offline must take effect at once (vx13): the model flips to
        # OFFLINE right here, while the slow stops - thread joins, GStreamer and
        # audio teardown, the server stop - run on their own thread so the GTK
        # main thread never sits inside the button press.
        self.assistant.go_offline_now()
        self.query_cancel.set()  # a reply still being streamed stops producing now
        if self._offline_teardown_running:
            return  # one teardown is already stopping everything
        self._offline_teardown_running = True
        threading.Thread(target=self._finish_offline_teardown, name="voxa-offline-stop", daemon=True).start()

    def _on_shell_pause(self) -> None:
        if self.assistant.is_paused:
            self.assistant.resume()
        elif self.assistant.is_active:
            self._pause_now()

    def _sync_listening_caption(self) -> bool:
        """Keep "Ready" and "Listening" truthful. Runs four times a second.

        "Listening" is shown exactly while the conversation pipeline is capturing a request (after the wake
        word, or in the follow-up window after a reply) and the microphone is not muted; otherwise "Ready".
        Other states (Thinking, Speaking, Working, Paused, Offline) are left alone.
        """
        if self._closing:
            return False
        conversation = self.conversation
        state = self.assistant_model.state
        if conversation is None or state not in (AssistantState.READY, AssistantState.LISTENING):
            return True
        # The follow-up window counts: an utterance in it is acted on without the wake word, so
        # showing "Ready" there was the "it said Ready and still acted" report.
        followup = getattr(conversation, "_followup_open", None)
        capturing = bool(
            conversation.waiting_for_prompt
            or getattr(conversation, "keep_prompt", False)
            or (callable(followup) and followup())
        )
        truly_listening = capturing and not conversation.muted
        wanted = AssistantState.LISTENING if truly_listening else AssistantState.READY
        # Issue #72, task v11d item 3: an idle Voxa must not FLASH. The idle face and the Listening
        # caption used to follow every hearing decision (gate-open / hold / echo / user); room noise
        # flips READY <-> LISTENING for a frame or two and the face jumps. Only show a state change
        # once it has held for >= 300 ms, so a sub-300 ms blip - a room-noise hold that never really
        # began a prompt - never reaches the face.
        committed, self._face_state_tracked, self._face_state_tracked_at = commit_face_state(
            wanted, state, time.monotonic(),
            getattr(self, "_face_state_tracked", None),
            getattr(self, "_face_state_tracked_at", None))
        if committed is not state:
            # Task v11d step 4 counts idle face state changes from barge.log: this line is
            # written ONLY when the debounced commit actually moves the face.
            self._barge_trace("face-state", frm=state.name, to=committed.name)
            self.assistant_model.set_state(committed, "")
        return True

    def _pause_now(self) -> None:
        """Pause: drop the answer in progress and stop talking, but keep listening for the wake word."""
        self.query_cancel.set()          # a reply still being written must not be spoken after the pause
        self._early = None
        self._follow_up_token = None    # a follow-up window must not survive the pause either
        if self.conversation is not None:
            self.conversation.unmute()  # speech may have muted the microphone: the wake word must get through
            # An open follow-up/dictation window would let the next sentence through
            # without the wake word (issue 136). Paused, only the wake word counts.
            self.conversation.release_prompt()
            self.conversation.open_followup(0)
        self.own_speech.finished()      # the reply she was cut off saying stays remembered: its echo must not wake her
        self._note_reply_end()
        self.assistant.pause()
        self._set_status(f"Paused — say “{self.settings.wake_word}” to continue")

    def _queue_ai_server_action(self, action: str) -> None:
        """Serialize managed-server changes without ever blocking GTK's main loop."""
        self._server_generation += 1
        generation = self._server_generation

        def work() -> None:
            with self._server_action_lock:
                if generation != self._server_generation:
                    return
                if action == "stop":
                    self.ai_server.stop()
                    return
                if action == "restart":
                    self.ai_server.restart()
                else:
                    self.ai_server.start()

            if self.ai_server.health().status == SERVER_STARTING:
                self.ai_server.wait_until_ready(cancelled=lambda: generation != self._server_generation)
            if generation == self._server_generation and not self._closing:
                idle(self._report_ai_server_health, generation)

        # A stop worker must keep the process alive long enough to reap a managed
        # child when the window is closing.  Start/restart workers remain daemon
        # threads so a slow readiness probe cannot delay application shutdown.
        threading.Thread(
            target=work,
            name=f"voxa-ai-server-{action}",
            daemon=action != "stop",
        ).start()

    def _report_ai_server_health(self, generation: int) -> bool:
        if generation != self._server_generation or self._closing:
            return False
        health = self.ai_server.health()
        if health.status in {SERVER_FAILED, SERVER_UNAVAILABLE} and health.last_error:
            self._toast(health.last_error.splitlines()[0])
        if health.status == SERVER_READY:
            # The backend became reachable late (Ollama started late, or vf01's
            # restart brought it back): fill the model picker now instead of
            # leaving it on "(None)".
            self._refresh_ollama_models()
        return False

    def _start_ai_server_async(self) -> None:
        self._queue_ai_server_action("start")

    def _restart_ai_server_async(self) -> None:
        self._queue_ai_server_action("restart")

    def _stop_ai_server_async(self) -> None:
        self._queue_ai_server_action("stop")

    # The controller's ports: the real services behind ACTIVE and OFFLINE. Each is
    # idempotent, and the controller calls all of them even if one raises.

    def _port_start_listening(self) -> None:
        self._start_failure = ""
        if self.listening:
            self.stop_recording()
        if not self.start_conversation_mode():
            raise RuntimeError(self._start_failure or "Could not start listening")

    # The ports stop SERVICES only: go_offline may run them on the teardown
    # thread, off the GTK main thread, so no widget is touched here - the
    # controls are put back on idle.

    def _port_stop_listening(self) -> None:
        if self.listening:
            self._stop_dictation_capture()
        if self.conversation_active or self.conversation is not None:
            self._stop_conversation_capture()
        self.audio.stop()
        # Every listening change records the truth (issue #130); this is the stop
        # half of the kill switch both the OFFLINE button and scripted stop run through.
        # _start_failure carries why a start was refused, so the failed-start cleanup
        # (the controller stops after a refused start) keeps the reason instead of blanking it.
        self._write_listening_state(False, self._start_failure)
        idle(self._listening_stop_widgets)

    def _port_stop_speech(self) -> None:
        self.speech.stop()
        self._live_reset_services()
        idle(self._live_face_clear)
        self._note_reply_end()
        if self.conversation is not None:
            self.conversation.unmute()

    def _port_cancel_inference(self) -> None:
        if self._query.pending_user_generation is not None:
            self._conversation_history.drop_last()
        self._query.pending_user_generation = None
        self.query_cancel.set()
        self._query_generation += 1
        self._query_task_id = None  # the controller cancels the task itself
        idle(self.ask_button.set_sensitive, True)

    def _for_session(self, token: int, callback: Callable) -> Callable:
        """Wrap a queued callback so it is dropped if Voxa went OFFLINE (or was re-activated) since.

        Microphone, transcription, model and speech callbacks are queued with GLib.idle_add
        from worker threads; without this a callback queued just before OFFLINE could still
        run afterwards and restart work.
        """

        def run(*args) -> bool:
            if self._closing or not self.assistant.accepts(token):
                return False
            callback(*args)
            return False

        return run

    def _fail_assistant(self, detail: str) -> None:
        """A global assistant failure: show ERROR briefly, then return to READY."""
        token = self.assistant.token()
        if self.assistant.failed(token, detail):
            GLib.timeout_add_seconds(4, self._recover_assistant, token)

    def _recover_assistant(self, token: int) -> bool:
        self.assistant.recover(token)
        return False

    def _end_query_task(self, outcome: str, detail: str = "") -> None:
        task_id, self._query_task_id = self._query_task_id, None
        if task_id is None:
            return
        try:
            if outcome == "done":
                self.assistant_model.complete_task(task_id)
            elif outcome == "failed":
                self.assistant_model.fail_task(task_id, detail or "The request failed.")
            else:
                self.assistant_model.cancel_task(task_id)
        except (KeyError, ValueError):  # already finished or cancelled (for example by OFFLINE)
            pass

    def _on_shell_model_selected(self, name: str) -> None:
        if self._models_unreachable:
            # The picker only shows a display placeholder ("<backend> not
            # running"): choosing it must save nothing.
            return
        if name.endswith(NOT_INSTALLED_SUFFIX):
            # A reachable backend missing the configured model shows it as
            # "<model> (not installed)"; choosing it saves the bare model name,
            # never the suffixed text.
            name = name[: -len(NOT_INSTALLED_SUFFIX)]
        # Behavior differs: llama.cpp models are GGUF files, so the label maps
        # back to a path; every other backend stores the picked name itself.
        if self.settings.ai_backend == "llamacpp":
            path = smallbrain.path_for_label(name)
            if path and path != self.settings.llamacpp_model:
                self.settings.llamacpp_model = path
                self.config_store.save(self.settings)
                self._apply_model_combo(self.ollama_models)
                self._restart_ai_server_async()
            return
        if name and name != self.settings.ollama_model:
            self.settings.ollama_model = name
            self.config_store.save(self.settings)
            self._apply_model_combo(self.ollama_models)  # keep the legacy dropdown in step
            self._warm_up_model(name)

    def _on_shell_backend_selected(self, backend: str) -> None:
        if backend != self.settings.ai_backend:
            self.settings.ai_backend = backend
            self.config_store.save(self.settings)
            self.shell.set_backend(backend)
            self._refresh_ollama_models()
            if backend != "strata":  # Voxa does not manage the Strata server
                self._restart_ai_server_async()
            else:
                # Task vxr2 step 5: moving to the user's own server must not leave
                # the engine Voxa owns loaded beside it - two brains on two cards
                # is what a full card looks like from the inside.
                self._stop_ai_server_async()

    def _on_shell_character_selected(self, character_id: str) -> None:
        if character_id == self.settings.character_id:
            return
        self.settings.character_id = character_id
        avatar = get_avatar(character_id)
        if avatar is not None:
            self.settings.tts_voice = avatar.voice
        self._reply_language = None
        self.config_store.save(self.settings)
        assistant_view = getattr(self.shell, "assistant_view", None)
        if assistant_view is not None:
            assistant_view.set_character(self.settings.character_id)
        self.shell.set_characters(self.settings.character_id)
        self.shell.face_quality.set_sensitive(bool(self.settings.character_id))

    def _on_shell_face_mode_selected(self, face_mode: str) -> None:
        if face_mode == self.settings.face_mode:
            return
        if face_mode != "live":
            cancel = getattr(self, "_face_install_cancel", None)
            if cancel is not None:
                cancel.set()
        self.settings.face_mode = face_mode
        self.config_store.save(self.settings)
        apply = getattr(self, "_apply_face_mode", None)
        if apply is not None:
            apply()

    def _apply_face_mode(self) -> None:
        """Push the saved face mode into the assistant view."""
        assistant_view = getattr(self.shell, "assistant_view", None)
        if assistant_view is not None:
            assistant_view.set_face_mode(self.settings.face_mode)
        sync = getattr(self.shell, "sync_focus_face", None)
        if sync is not None:
            sync()
        self._refresh_live_available()
        # The face server's share of the card changes what fits, so the
        # suggestions are re-run for the new mode.
        detect = getattr(self, "_detect_hardware_async", None)
        if detect is not None:
            detect()

    def _refresh_live_available(self) -> None:
        """High is always selectable. When it is the chosen quality, make sure the face server is running
        (starting it if needed) and say what is happening; otherwise let go of a server Voxa started."""
        face_quality = getattr(self.shell, "face_quality", None)
        if face_quality is not None:
            face_quality.set_live_available(True)
        if self.settings.face_mode != "live" or not self.settings.character_id:
            # Leaving High cancels a start that is still in progress.
            self._live_generation = getattr(self, "_live_generation", 0) + 1
            self._live_starting = False
            self._release_face_server()
            if face_quality is not None:
                face_quality.set_status("")
            return
        if self._live_client is not None and self._live_client.available():
            if face_quality is not None:
                face_quality.set_status("")
            return
        if getattr(self, "_live_starting", False):
            return  # one start at a time: several things ask for this while the window is being built
        if face_quality is not None:
            face_quality.set_loading_progress(0)
        self._live_starting = True
        generation = getattr(self, "_live_generation", 0)

        def worker() -> None:
            client = LiveFaceClient()
            started = False
            if client.available() and client.protocol_version() < LIVE_FACE_PROTOCOL_VERSION:
                logging.info(
                    "Replacing face server protocol %s with %s",
                    client.protocol_version(),
                    LIVE_FACE_PROTOCOL_VERSION,
                )
                client.shutdown_server()
                # The host wrapper owns the listening socket and may take a
                # moment to notice that its model process exited.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    probe = LiveFaceClient(connect_timeout=0.15)
                    if not probe.available():
                        break
                    probe.close()
                    time.sleep(0.1)
                client = LiveFaceClient()
            if not client.available():
                command = face_server_command()
                if command is None:
                    idle(self._offer_face_install, generation)
                    return
                # Task vx32: the face server rides the one chosen card, never a
                # card without room for its share and never the card another
                # workload holds: say why and let Medium stand in.
                plan = self._gpu_plan()
                if plan.face is None:
                    problem = plan.notes[0] if plan.notes else plan.reason
                    idle(self._on_live_ready, generation, None, False, problem[0].upper() + problem[1:])
                    return
                command = [
                    "env",
                    f"CUDA_VISIBLE_DEVICES={plan.face.index}",
                    "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                    *command,
                ]
                if not host_spawn(command):
                    idle(
                        self._on_live_ready,
                        generation,
                        None,
                        False,
                        "The high-resolution face launcher exited before its model started",
                    )
                    return
                started = True
                deadline = (started_at := time.monotonic()) + FACE_SERVER_START_SECONDS
                while time.monotonic() < deadline and generation == getattr(self, "_live_generation", 0):
                    if client.available():
                        break
                    elapsed = time.monotonic() - started_at
                    percentage = min(99, int(elapsed * 100 / FACE_SERVER_START_SECONDS))
                    idle(self._on_live_loading_progress, generation, percentage)
                    time.sleep(1.0)
            if generation != getattr(self, "_live_generation", 0):
                if started and client.available():
                    client.shutdown_server()
                return
            if client.available():
                idle(self._on_live_ready, generation, client, started, "")
            else:
                idle(self._on_live_ready, generation, None, started,
                     "The high-resolution face could not start (is the graphics card full?)")

        threading.Thread(target=worker, name="live-face-start", daemon=True).start()

    def _on_live_loading_progress(self, generation: int, percentage: int) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        face_quality = getattr(self.shell, "face_quality", None)
        if face_quality is not None:
            face_quality.set_loading_progress(percentage)
        return False

    def _on_live_ready(self, generation: int, client: LiveFaceClient | None, started: bool, problem: str) -> None:
        if generation != getattr(self, "_live_generation", 0):
            return
        self._live_starting = False
        face_quality = getattr(self.shell, "face_quality", None)
        self._live_client = client
        self._face_server_started = bool(started and client is not None)
        if face_quality is not None:
            if client is not None:
                face_quality.set_loading_progress(100)
            face_quality.set_status("")
        if client is not None:
            self._toast("High-resolution face ready.")
            return
        # Could not start: say why and go back to Medium rather than leave High selected and doing nothing.
        self._toast(f"{problem}. Using Medium instead.")
        self.settings.face_mode = "prerendered"
        self.config_store.save(self.settings)
        if face_quality is not None:
            face_quality.set_mode("prerendered")
        assistant_view = getattr(self.shell, "assistant_view", None)
        if assistant_view is not None:
            assistant_view.set_face_mode("prerendered")
        sync = getattr(self.shell, "sync_focus_face", None)
        if sync is not None:
            sync()

    def _offer_face_install(self, generation: int) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        problem = faceinstall.gpu_problem()
        if problem:
            self._toast(f"{problem} Using Medium instead.")
            self.settings.face_mode = "prerendered"
            self.config_store.save(self.settings)
            face_quality = getattr(self.shell, "face_quality", None)
            if face_quality is not None:
                face_quality.set_mode("prerendered")
            self._apply_face_mode()
            return False

        def fetch_worker() -> None:
            try:
                manifest = faceinstall.fetch_manifest()
            except Exception:
                idle(self._on_face_manifest_failed, generation)
                return
            idle(self._on_face_manifest_ready, generation, manifest)

        threading.Thread(target=fetch_worker, name="face-manifest-fetch", daemon=True).start()
        return False

    def _on_face_manifest_failed(self, generation: int) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        self._toast("The High face download is not available right now. Using Medium instead.")
        self._go_back_to_medium()
        return False

    def _on_face_manifest_ready(self, generation: int, manifest: faceinstall.Manifest) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        heading, body = faceinstall.offer_text(manifest)
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.add_response("cancel", "Not now")
        dialog.add_response("install", "Download and install")
        dialog.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("install")
        dialog.set_close_response("cancel")

        def on_response(_dialog, response: str) -> None:
            if response == "cancel":
                self._go_back_to_medium()
                return
            if response != "install":
                return
            self._face_install_cancel = threading.Event()
            cancel = self._face_install_cancel

            def install_worker() -> None:
                def on_progress(fraction: float, text: str) -> None:
                    idle(self._on_face_install_progress, generation, fraction, text)

                ok, message = faceinstall.install(manifest, on_progress, cancel)
                idle(self._on_face_install_done, generation, ok, message)

            threading.Thread(target=install_worker, name="face-install", daemon=True).start()

        dialog.connect("response", on_response)
        dialog.present(self)
        return False

    def _on_face_install_progress(self, generation: int, fraction: float, text: str) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        face_quality = getattr(self.shell, "face_quality", None)
        if face_quality is not None:
            face_quality.set_loading_progress(fraction * 100, text)
        return False

    def _on_face_install_done(self, generation: int, success: bool, message: str) -> bool:
        if generation != getattr(self, "_live_generation", 0):
            return False
        face_quality = getattr(self.shell, "face_quality", None)
        if success:
            if face_quality is not None:
                face_quality.set_status("")
            self._toast("High face installed.")
            if self.settings.face_mode == "live":
                self._refresh_live_available()
        else:
            self._toast(f"{message} Using Medium instead.")
            self._go_back_to_medium()
        return False

    def _go_back_to_medium(self) -> None:
        self.settings.face_mode = "prerendered"
        self.config_store.save(self.settings)
        face_quality = getattr(self.shell, "face_quality", None)
        if face_quality is not None:
            face_quality.set_mode("prerendered")
        self._apply_face_mode()

    def _choose_reference_source(self) -> str | None:
        """The narrowest echo reference this machine offers, with VoxaTest's test voice kept out of it.

        The whole-sink monitor contains every stream on the output, so a test voice played through the
        speakers would be cancelled as if it were Voxa's own echo (handoff 8.2). :mod:`voxa.reference`
        prefers the per-stream monitor of Voxa's own playback and says in a WARNING when the test voice
        cannot be excluded. Two pactl queries, no more: this runs on the path that starts the microphone.
        """
        from .reference import decide, log_reference

        decision = decide(default_monitor_source(), check_sources=False, resolve_sinks=False)
        log_reference(decision)
        self._reference_decision = decision
        return decision.source

    def _prepare_microphone(self) -> None:
        """Before listening: choose how the computer's own sound is removed from the microphone."""
        if not getattr(self, "_echo_leftovers_checked", False):
            self._echo_leftovers_checked = True
            threading.Thread(target=remove_leftover_devices, name="echo-cleanup", daemon=True).start()
        mode = getattr(self.settings, "echo_mode", "voxa")
        if mode in ("voxa", "aec3", "dtln"):
            # Our canceller. Roadmap task 1: the reference is Voxa's own render, taken from the render
            # timeline; no stream on the speakers is in it, so the test voice cannot be cancelled and
            # another application's music cannot corrupt the fit. Task 2 only changes the backend:
            # "aec3" is WebRTC AEC3 in this process, "voxa" is Voxa's own NLMS filter, and "dtln"
            # (Hearing 2 h04) is the DTLN-aec neural stage over Voxa's own render - falling back to
            # "voxa" when onnxruntime or the shipped weights are missing (never crashing the capture).
            if os.environ.get("VOXA_ECHO_REFERENCE", "own-render") == "monitor":
                self.audio.reference_source = self._choose_reference_source()
                self.audio.reference_decision = getattr(self, "_reference_decision", None)
                self.audio.set_sink_identifier(self.audio.reference_source)
            else:
                self.audio.use_own_reference(self.render_timeline)
            self.audio.pulse_source = None
            release = getattr(self.audio.canceller, "close", None)
            if release is not None:
                release()
            if mode == "dtln" and not dtln_available()[0]:
                log.info("DTLN echo stage unavailable (%s): using Voxa's own canceller",
                         dtln_available()[1])
                mode = "voxa"
            self.audio.canceller = (Aec3Canceller() if mode == "aec3"
                                    else DtlnCanceller() if mode == "dtln" else AncCanceller())
            # Task v11c: the epoch (task 10) recreates the mode the capture path KNOWS, and
            # this direct assignment never told it: _echo_mode stayed "off", so the first
            # device change rebuilt an NLMS stage over (or instead of) the neural one, and
            # every live decision came back 'alignment unhealthy: audio unqualified'.
            self.audio.note_echo_mode(mode)
            self.audio.apply_clock_drift()
            log.info("echo backend %s: %s over reference %r", mode,
                     type(self.audio.canceller).__name__, self.audio.reference_via())
            if mode != "aec3":
                # Start from the hearing profile saved for this speaker and microphone, if it still fits.
                microphone = self.settings.microphone_id or self.settings.microphone_name
                if self.audio.apply_hearing_profile(self.audio.reference_source, microphone, level=None):
                    self.audio.hearing_needs_calibration = False
                elif self.audio.hearing_profile_stale:
                    self.audio.hearing_needs_calibration = True
                    self._set_status("Re-learning my hearing for this speaker and microphone")
        elif mode == "webrtc":
            # One pipeline: the monitor branch feeds the probe, the mic branch runs webrtcdsp.
            self.audio.reference_source = self._choose_reference_source()
            self.audio.reference_decision = getattr(self, "_reference_decision", None)
            self.audio.pulse_source = None
            self.audio.canceller = None
            self.audio.note_echo_mode("webrtc")
        else:
            self.audio.pulse_source = None
            self.audio.reference_source = None
            self.audio.canceller = None
            self.audio.note_echo_mode("off")

    def _release_face_server(self) -> None:
        """Drop the live client; stop the face server if Voxa was the one that started it (frees the GPU)."""
        client, self._live_client = self._live_client, None
        if client is None:
            return
        if getattr(self, "_face_server_started", False):
            self._face_server_started = False
            threading.Thread(target=client.shutdown_server, name="live-face-stop", daemon=True).start()
        else:
            client.close()

    def _live_before_play(self, path: str) -> None:
        """Called in the synthesis worker thread before playback: feed the live face server."""
        if self._live_client is None:
            return
        try:
            pcm = decode_audio_to_pcm16k(path)
        except Exception:
            return
        buffer = self._live_client.start_utterance(
            self.settings.character_id or "", pcm, size=LIVE_FACE_SIZE, fps=LIVE_FACE_FPS
        )
        if buffer is None:
            return
        self._watch_live_buffer(buffer, self._live_client)
        idle(self.shell.show_live_frames, buffer)
        self._start_live_playback_clock(buffer, self._live_client)
        # Hold the voice until the first frames are in, so face and sound start together. The server makes
        # frames faster than they are played, so a small head start is enough; never wait long.
        deadline = time.monotonic() + LIVE_FACE_MAX_HOLD

        def flag(value) -> bool:
            return bool(value() if callable(value) else value)

        while time.monotonic() < deadline:
            if buffer.buffered_seconds() >= LIVE_FACE_HEAD_START or flag(buffer.done) or flag(buffer.failed):
                break
            time.sleep(0.02)

    def _live_prepare(self, item) -> None:
        """Worker thread, as soon as a piece's audio exists: start the neural face on it ahead of time."""
        client = self._live_client
        if client is None or self.settings.face_mode != "live":
            return
        pcm = decode_audio_to_pcm16k(item.path)
        item.extra = client.start_utterance(
            self.settings.character_id or "", pcm, size=LIVE_FACE_SIZE, fps=LIVE_FACE_FPS
        )
        if item.extra is not None:
            self._watch_live_buffer(item.extra, client)

    def _watch_live_buffer(self, buffer, client: LiveFaceClient) -> None:
        """Restart a renderer that accepted an utterance but stopped producing frames."""

        def worker() -> None:
            generation = getattr(self, "_live_generation", 0)
            while True:
                started_at = buffer.started_at()
                if buffer.buffered_seconds() > 0 or buffer.done() or buffer.failed():
                    return
                if client is not self._live_client or self.settings.face_mode != "live":
                    return
                if started_at is not None and time.monotonic() - started_at >= LIVE_FACE_STALL_SECONDS:
                    logging.warning("High face renderer stalled; restarting it")
                    client.shutdown_server()
                    idle(self._recover_stalled_live_face, client, generation)
                    return
                time.sleep(0.1)

        threading.Thread(target=worker, name="live-face-watch", daemon=True).start()

    def _recover_stalled_live_face(self, client: LiveFaceClient, generation: int | None = None) -> bool:
        if generation is not None and generation != getattr(self, "_live_generation", 0):
            return False
        if client is not self._live_client:
            return False
        self._live_client = None
        self._face_server_started = False
        self._live_starting = False
        self._live_generation = getattr(self, "_live_generation", 0) + 1
        self.shell.show_live_frames(None)
        self._toast("The high-resolution face stopped responding. Restarting it…")
        self._refresh_live_available()
        return False

    def _live_activate(self, item) -> None:
        """Worker thread, just before a prepared piece plays: show its frames and hold the voice briefly
        if they are not in yet (they usually are: the piece was prepared while the previous one played)."""
        if item.extra is None:
            try:
                self._live_prepare(item)
            except Exception:  # noqa: BLE001 - no neural face for this piece: the pre-rendered mouth is used
                item.extra = None
        buffer = item.extra
        idle(self.shell.show_live_frames, buffer)
        if buffer is None:
            return
        self._start_live_playback_clock(buffer, self._live_client)
        deadline = time.monotonic() + LIVE_FACE_MAX_HOLD

        def flag(value) -> bool:
            return bool(value() if callable(value) else value)

        while time.monotonic() < deadline:
            if buffer.buffered_seconds() >= LIVE_FACE_HEAD_START or flag(buffer.done) or flag(buffer.failed):
                break
            time.sleep(0.02)

    def _start_live_playback_clock(self, buffer, client: LiveFaceClient | None) -> None:
        """Feed actual GStreamer playback progress to the neural renderer."""
        if client is None:
            return
        self._live_playback_buffer = buffer

        def worker() -> None:
            last_sent = -1.0
            started = False
            while getattr(self, "_live_playback_buffer", None) is buffer:
                if client is not self._live_client or self.settings.face_mode != "live":
                    return
                played = self.speech.position()
                if played > 0.0:
                    started = True
                    if last_sent < 0.0 or played - last_sent >= LIVE_FACE_PROGRESS_INTERVAL * 0.75:
                        client.report_playback(buffer, played)
                        last_sent = played
                elif started:
                    # EOS resets GStreamer's position to zero. Release any
                    # final frames still inside the two-second render window.
                    client.report_playback(buffer, buffer.duration_seconds)
                    return
                if buffer.failed():
                    return
                time.sleep(LIVE_FACE_PROGRESS_INTERVAL)

        threading.Thread(target=worker, name="live-face-clock", daemon=True).start()

    def _live_reset(self) -> None:
        """Cancel any in-flight live utterance and clear the renderer's buffer."""
        self._live_reset_services()
        self._live_face_clear()

    def show_transcript_window(self) -> None:
        """The original dictation and transcript view, in a secondary window."""
        if self._legacy_window is None:
            window = Adw.Window()
            window.set_title("Transcript and dictation")
            window.set_default_size(1000, 640)
            window.set_transient_for(self)
            window.set_hide_on_close(True)
            window.set_content(self._legacy_view)
            self._legacy_window = window
        self._legacy_window.present()

    def _set_status(self, text: str, busy: bool = False) -> None:
        if self.status_label.get_text() != text:
            self.status_label.set_text(text)
        if self.status_spinner.get_visible() != busy:
            self.status_spinner.set_visible(busy)
        self.status_box.queue_draw()

    def _toast(self, text: str) -> None:
        self.shell.show_notice(text)

    def _on_transcribe_timing(self, model: str, audio_seconds: float, processing_seconds: float) -> None:
        """Record one real prompt transcription's speed; offer a lighter model when this one lags."""
        self._rtf_guard.add(model, audio_seconds, processing_seconds)
        median = self._rtf_guard.median(model)
        if median is not None:
            self.settings.whisper_rtf[model] = median
            now = time.monotonic()
            if now - self._rtf_saved_at >= 60.0:
                self._rtf_saved_at = now
                self.config_store.save(self.settings)
        if not self._rtf_guard.should_step_down(model) or self._has_gpu or model in self._rtf_asked:
            return
        lighter = speechfit.lighter(model)
        if lighter is None:
            return
        self._rtf_asked.add(model)
        self._rtf_guard.reset(model)
        toast = Adw.Toast.new(
            f"Dictation is running behind on this computer. Switch to {speechfit._display(lighter)}?"
        )
        toast.set_button_label("Switch")
        toast.connect("clicked", lambda *_: self._load_whisper(lighter))
        self.toast_overlay.add_toast(toast)

    def _reminders_tick(self) -> bool:
        """Deliver reminders whose time has come and run routines whose schedule says now."""
        now = datetime.now()
        for item in self.reminder_store.due(now):
            if item.kind == "timer":
                phrase = timer_phrase(item.text)
            elif item.kind == "focus":
                phrase = focus_phrase(item.text)
            else:
                phrase = reminder_phrase(item.text)
            self._toast(phrase)
            if self.assistant.is_active and reminder_action(self.assistant.is_paused) == "speak":
                # A timer that goes off while paused must not make a sound (issue 136):
                # the toast shows it, speaking would take the floor from the pause.
                self._conversation_speak(phrase)
        self._run_due_routines(now)
        return True

    def _run_due_routines(self, now: datetime) -> None:
        """Run each routine whose weekday and time say now, once, as if it had been triggered.

        The steps go through ``_start_routine``, the same path a spoken trigger uses, so they
        run in order and are logged like any other command. Only the routine's name is spoken;
        the steps never go back through ``match``, so a step cannot re-trigger the routine.
        """
        if self._routine_fired_date != now.date():
            self._routine_fired.clear()
            self._routine_fired_date = now.date()
        for routine in self.routine_store.due(now):
            fired = (routine.name, routine.weekday, routine.at)
            if fired in self._routine_fired:
                continue
            if self._routine_active or self._routine_queue:
                # Another routine is still running; try again on the next tick, while the
                # scheduled minute still counts.
                return
            self._routine_fired.add(fired)
            self._log_action(
                f"{schedule_text(routine)} {routine.name}",
                "routine",
                detail=f"scheduled run {routine.name}",
            )
            phrase = f"Running the {routine.name} routine."
            self._toast(phrase)
            if self.assistant.is_active:
                self._conversation_speak(phrase)
            self._start_routine(routine.steps)

    def _start_progress(self) -> None:
        self.progress.set_visible(True)
        if self._progress_source:
            GLib.source_remove(self._progress_source)
        self._progress_source = GLib.timeout_add(100, self._pulse_progress)

    def _pulse_progress(self) -> bool:
        self.progress.pulse()
        return True

    def _stop_progress(self) -> None:
        if self._progress_source:
            GLib.source_remove(self._progress_source)
            self._progress_source = 0
        self.progress.set_fraction(0)
        self.progress.set_visible(False)

    def _refresh_devices(self) -> None:
        try:
            self.devices = self.audio.list_devices()
            if self.devices:
                selected = next(
                    (device for device in self.devices if device.identifier == self.settings.microphone_id),
                    None,
                )
                if selected is None and self.settings.microphone_name:
                    saved_name = self.settings.microphone_name.casefold()
                    selected = next(
                        (device for device in self.devices if device.name.casefold() == saved_name),
                        None,
                    )
                if selected is None:
                    selected = self.devices[0]
                if (
                    self.settings.microphone_id != selected.identifier
                    or self.settings.microphone_name != selected.name
                ):
                    self.settings.microphone_id = selected.identifier
                    self.settings.microphone_name = selected.name
                    self.config_store.save(self.settings)
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self._toast(f"Microphone scan failed: {exc}")

    def _ai_client(self) -> AIBackend:
        """The Ask AI client for whichever backend the user picked (#138: built by
        the backend contract, so nothing else in this file names the backends)."""
        return client_for(self.settings)

    def _chat_model(self) -> str:
        """The model name to send with a request for the chosen backend."""
        return backend_chat_model(self.settings)

    def _backend_label(self) -> str:
        return backend_label(self.settings.ai_backend)

    def _refresh_ollama_models(self) -> None:
        """Fetch the model list, waiting for a server that Voxa has only just started."""
        self._models_generation = getattr(self, "_models_generation", 0) + 1
        generation = self._models_generation
        label = self._backend_label()

        if self.settings.ai_backend == "strata":
            # Behavior truly differs here: a managed backend was (re)started by
            # Voxa seconds ago, so the picker waits for it; Voxa does not manage
            # Strata, so this is one probe, no waiting, and say so when it is down.
            def strata_worker() -> None:
                client = self._ai_client()
                info = client.server_info()
                if generation != self._models_generation:
                    return
                if info is None:
                    idle(self._show_backend_offline, label, generation)
                    return
                model = info.get("model")
                if model:
                    idle(self._apply_ollama_models, [model], generation)
                else:
                    idle(self._show_no_models, "", generation)

            threading.Thread(target=strata_worker, name="strata-models", daemon=True).start()
            return

        # Ollama's installed models are a folder on disk, so the picker can show
        # them straight away, with the server stopped or still starting (crhy/voxa#27:
        # "They should show up even if ollama isn't running."). The live list
        # replaces this one as soon as the server answers.
        disk = disk_models() if self.settings.ai_backend == "ollama" else []
        if disk:
            idle(self._apply_ollama_models, disk)

        def list_models() -> list[str]:
            client = self._ai_client()
            try:
                # The llama.cpp client carries the GGUF folder whose files its
                # picker should offer even while llama-server is not up yet (the
                # picker must not read "No models available" while a brain is
                # downloaded); client_for passes it, so this call is identical
                # for every backend now (#138).
                return client.list_models()
            except OllamaError:
                raise
            except Exception as exc:  # connection refused and friends are not wrapped by every client
                raise OllamaError(str(exc)) from exc

        def worker() -> None:
            models = wait_for_models(
                list_models,
                attempts=MODEL_WAIT_ATTEMPTS,
                delay=MODEL_WAIT_DELAY,
                should_stop=lambda: generation != self._models_generation,
                on_waiting=lambda attempt: idle(self._show_models_starting, label, generation) if attempt == 1 else None,
            )
            if generation != self._models_generation:
                return
            if models is None:
                # The backend never answered at all: explain it in the status line and
                # leave the picker at its honest "No models available" (never GTK's
                # empty "(None)"), and keep the saved model selection untouched.
                # A backend that is merely missing the model still names itself
                # ("Ollama not running") via _show_no_models(label).
                idle(self._on_backend_unreachable, label, generation)
                return
            idle(self._apply_ollama_models, models, generation)

        threading.Thread(target=worker, name="ollama-models", daemon=True).start()

    def _show_models_starting(self, label: str, generation: int | None = None) -> bool:
        """The server is still coming up: say so instead of "No models available"."""
        if generation is not None and generation != getattr(self, "_models_generation", 0):
            return False
        self._set_status(f"Starting {label}…")
        self.shell.model_selector.set_status("starting")
        return False


    def _on_backend_unreachable(self, label: str, generation: int | None = None) -> bool:
        """The list worker never reached the backend: picker placeholder + status line."""
        if generation is not None and generation != getattr(self, "_models_generation", 0):
            return False
        self._show_no_models("")
        self._set_status(f"The AI server ({label}) is offline. Dictation is still available.")
        return False

    def _show_no_models(self, label: str = "", generation: int | None = None) -> bool:
        """The backend is reachable but has no models, or a named backend is not running.

        An unreachable backend names itself in the picker ("Ollama not running")
        instead of leaving it blank or showing GTK's empty "(None)".  The
        placeholder is display-only: ``ollama_models`` stays the REAL model list
        (empty when the backend is unreachable), so nothing can ever save
        "Ollama not running" as a model.
        """
        if generation is not None and generation != getattr(self, "_models_generation", 0):
            return False
        self._models_unreachable = True
        self.ollama_models = []
        self._apply_model_combo([f"{label} not running"] if label else [], reachable=False)
        self.shell.model_selector.set_status("offline")
        return False

    def _show_backend_offline(self, label: str, generation: int | None = None) -> bool:
        """A backend Voxa does not manage (Strata) is down: name it in the picker.

        Again display-only: the placeholder never enters ``ollama_models``.
        """
        if generation is not None and generation != getattr(self, "_models_generation", 0):
            return False
        message = f"{label} not running"
        self._models_unreachable = True
        self.ollama_models = []
        self._apply_model_combo([message], reachable=False)
        self.shell.model_selector.set_status("offline")
        return False

    def _detect_hardware_async(self) -> None:
        # g138c: every completion from this probe carries its token; a slower
        # probe that finished after a newer one must not rewrite the summary,
        # the suggested models or the toast.
        generation = self._hardware_generation.bump()

        def gpu_fit_warning(available_gb: float, reserved_gb: float) -> bool:
            """True when the current model plus the reservation exceeds the VRAM."""
            if self.settings.face_mode != "live" or not self.settings.ollama_model:
                return False
            client = OllamaClient(self.settings.ollama_url)
            try:
                infos = client.list_models_detailed()
            except OllamaError:
                return False
            for info in infos:
                if info.name == self.settings.ollama_model and info.size_bytes > 0:
                    return info.size_bytes / (1024.0**3) + reserved_gb > available_gb
            return False  # Unknown size: skip silently.

        def worker() -> None:
            available_gb, source = detect_available_model_memory_gb()
            # The cards are listed separately from the sizing figure: two cards
            # with different VRAM collapse into one number above, but each has
            # to be pickable on its own (crhy/voxa#9).
            cards = detect_gpus()
            has_gpu = source == "GPU VRAM"
            reserved = reserved_gpu_gb(self.settings.face_mode, True) if has_gpu else 0.0
            # Show something immediately from the built-in or cached catalog,
            # so the suggestion never waits on the network.
            catalog = load_catalog()
            suggestions = self._pick_suggestions(available_gb, source, catalog, reserved)
            idle(
                self._apply_hardware_summary,
                available_gb,
                source,
                suggestions,
                reserved,
                gpu_fit_warning(available_gb, reserved) if reserved else False,
                generation,
                cards,
            )
            if not refresh_due():
                return
            try:
                refreshed = refresh_and_cache()
            except CatalogUnavailable:
                return  # Offline, or the registry is down; the cache still stands.
            if refreshed != catalog:
                idle(
                    self._apply_hardware_summary,
                    available_gb,
                    source,
                    self._pick_suggestions(available_gb, source, refreshed, reserved),
                    reserved,
                    False,  # One toast per detection run.
                    generation,
                    cards,
                )

        threading.Thread(target=worker, name="hardware-detect", daemon=True).start()

    def _apply_hardware_summary(
        self,
        available_gb: float,
        source: str,
        suggestions: list,
        reserved_gb: float = 0.0,
        gpu_fit_warning: bool = False,
        generation: int | None = None,
        cards: tuple[Gpu, ...] = (),
    ) -> bool:
        if generation is not None and not self._hardware_generation.is_current(generation):
            return False
        # GGUF rungs carry a label, Ollama catalog entries a tag name.
        self._suggested_models = [model.label if hasattr(model, "label") else model.name for model in suggestions]
        self._detected_gpus = cards
        names = ", ".join(self._suggested_models)
        self._available_model_gb = available_gb
        self._hardware_summary = f"Suggested for this machine (~{available_gb:.0f} GB {source}): {names}"
        if reserved_gb > 0:
            self._hardware_summary += f" ({reserved_gb:g} GB kept free for the High face and speech recognition)"
        if gpu_fit_warning:
            self._toast(
                "This model and the High face may not fit on the graphics card together. "
                "Try a smaller model or Medium."
            )
        self._has_gpu = source == "GPU VRAM"
        # Keep the gauge live for the app's lifetime once a GPU is detected,
        # not only while an Ollama query is in flight.
        if not self._closing:
            self._start_gpu_monitor()
        # A Preferences dialog opened before detection finished (or after a card
        # was added) lists the cards as they are now. A dialog the user has since
        # closed is dropped rather than written to.
        if self._gpu_row is not None:
            try:
                self._apply_gpu_choice_row(self._gpu_row)
            except Exception:  # noqa: BLE001 - a closed dialog must not break detection
                self._gpu_row = None
        return False

    def _gpu_plan(self):
        """Where each piece of Voxa's GPU work runs, from the saved choice.

        Task vx32: one card choice for the High face server, Whisper, the voice
        server and the small brain - resolved at every launch, because the
        cards' free memory is only known then.
        """
        return plan_gpu_work(
            self.settings.gpu_device,
            detect_gpu_devices(),
            face_mode=self.settings.face_mode,
        )

    def _voice_gpu_env(self) -> dict[str, str]:
        """The environment Maggie's voice server is started with (task vx32).

        The server's own auto rule would take whichever card has room - and on
        a machine where the big model fills one card, that can be the wrong
        one (onnxruntime defaults to the first). The plan names the card, or
        asks for the processor when no card can hold the voice's share.
        """
        plan = self._gpu_plan()
        if plan.card is None or plan.voice is None:
            return {"VOXA_VOICE_DEVICE": "cpu"}
        return {"CUDA_VISIBLE_DEVICES": str(plan.voice.index), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

    def _start_gpu_monitor(self) -> None:
        # Runs for the window's lifetime once hardware detection finds a
        # GPU; the guard below keeps repeated calls (from both detection
        # and ask_ai) from spawning a second poller.
        if not self._has_gpu or self._gpu_poll_stop is not None:
            return
        stop_event = threading.Event()
        self._gpu_poll_stop = stop_event
        generation = self._gpu_generation.bump()

        def worker() -> None:
            # Sample immediately (off the UI thread); the policy slows the
            # nvidia-smi/rocm-smi probe once the card reads idle (#134).
            policy = GpuPollPolicy()
            while True:
                usage = sample_gpu_usage()
                if usage is not None and not stop_event.is_set():
                    idle(self._apply_gpu_usage, usage, generation)
                if stop_event.wait(policy.next_delay(usage)):
                    break

        threading.Thread(target=worker, name="gpu-monitor", daemon=True).start()
        self.gpu_box.set_visible(True)

    def _stop_gpu_monitor(self) -> None:
        if self._gpu_poll_stop is not None:
            self._gpu_poll_stop.set()
            self._gpu_poll_stop = None
        self._gpu_generation.bump()  # a sample already on its way to the UI must not land
        self.gpu_box.set_visible(False)
        self.gpu_level.set_value(0)

    def _apply_gpu_usage(self, usage: GpuUsage, generation: int | None = None) -> bool:
        if generation is not None and not self._gpu_generation.is_current(generation):
            return False
        self.gpu_level.set_value(usage.utilization_percent)
        self.gpu_label.set_text(f"{usage.utilization_percent:.0f}%")
        self.gpu_box.set_tooltip_text(
            f"{usage.utilization_percent:.0f}% utilization — "
            f"{usage.memory_used_gb:.1f} / {usage.memory_total_gb:.1f} GB VRAM"
        )
        return False

    def _apply_ollama_models(self, models: list[str], generation: int | None = None) -> bool:
        if generation is not None and generation != getattr(self, "_models_generation", 0):
            return False
        self._models_unreachable = False
        backend = self.settings.ai_backend
        if self._welcome_followup and welcome.real_models(models):
            self._welcome_followup = False
            self._say_welcome_how_to()
        if backend == "llamacpp":
            # The picker shows brain labels, not GGUF paths, and the dot follows
            # the engine's health (paths never contain spaces, so ai_status_for
            # would read "online" even with the server down).
            models = smallbrain.available_labels(self.settings.llamacpp_model)
        server_status = self.ai_server.health().status
        if backend == "ollama" and generation is not None:
            # Ollama answered (a live list): online even if the 5 s start-up wait gave up; load the brain now.
            server_status = SERVER_READY
            self._query.warm_up_once(self.settings.ollama_model)
        status = ai_status_for_backend(backend, models, server_status)
        # "Show which device is in use" (crhy/voxa#9): the card the server was
        # told to run on, next to the dot. Strata runs elsewhere, so it says nothing.
        # Task vx04: with no card able to hold the brain, Ollama runs it on the
        # CPU; the dot says so once. Only the Ollama client has a decision, and
        # a client that predates the contract (same guard as is_model_loaded)
        # has none to report.
        gpus_full = False
        if backend == "ollama":
            small_brain_probe = getattr(self._ai_client(), "small_brain_on_gpu", None)
            gpus_full = small_brain_probe is not None and not small_brain_probe(
                self.settings.ollama_model
            )
        detail = "" if backend == "strata" else gpu_status_detail(
            self.settings.gpu_choice, tuple(gpu.index for gpu in self._detected_gpus), gpus_full
        )
        self.shell.model_selector.set_status(status, detail)
        self.ollama_models = models
        if backend == "llamacpp":
            current = self.settings.llamacpp_model
            if models and (not current or not Path(current).is_file()):
                self.settings.llamacpp_model = str(smallbrain.path_for(smallbrain.DEFAULT_BRAIN))
                self.config_store.save(self.settings)
            elif smallbrain.is_old_default_small(current) and smallbrain.is_installed(smallbrain.SPACED_BRAIN):
                # vd01: an existing user on the old SMALL default (who never picked
                # another) switches to Spaced once it is downloaded; any other
                # explicit pick is left alone.
                self.settings.llamacpp_model = str(smallbrain.path_for(smallbrain.SPACED_BRAIN))
                self.config_store.save(self.settings)
                self._restart_ai_server_async()
        elif models and self.settings.ollama_model not in models:
            # A saved choice that is still installed — live, or on disk while the
            # server is stopped — is left alone; only a model that has gone is
            # replaced. An UNTAGGED saved name IS its ``:latest`` tag (task v08,
            # v07 live: the picker read ``qwen3.5-0.8b-q4km`` as gone and silently
            # booted ``models[0]``, the 11.7 GB 27B).
            match = installed_choice(self.settings.ollama_model, models)
            if match:
                self.settings.ollama_model = match
            else:
                self.settings.ollama_model = models[0]
            self.config_store.save(self.settings)
        self._apply_model_combo(models)
        self._refresh_conversation_system_prompt()
        return False

    def _brain_is_spaced(self) -> bool:
        return self.settings.ai_backend == "llamacpp" and self.settings.llamacpp_model == str(
            smallbrain.path_for(smallbrain.SPACED_BRAIN)
        )

    def _conversation_system_prompt(self) -> str:
        """The free-reply system prompt: the Spaced Modelfile SYSTEM text when the
        brain is Spaced 0.8b (it scored its eval with that prompt), otherwise the
        standard Voxa conversation prompt."""
        if self._brain_is_spaced():
            try:
                return smallbrain.spaced_prompt()
            except OSError:
                return CONVERSATION_SYSTEM_PROMPT
        return CONVERSATION_SYSTEM_PROMPT

    def _refresh_conversation_system_prompt(self) -> None:
        self._conversation_history.system_prompt = self._conversation_system_prompt()

    def _selected_model_label(self) -> str:
        """The label the picker should show as selected for the current backend."""
        if self.settings.ai_backend != "llamacpp":
            return self.settings.ollama_model
        label = smallbrain.label_for_path(self.settings.llamacpp_model)
        return label or self.settings.llamacpp_model

    def _apply_model_combo(self, models: list[str], *, reachable: bool = True) -> None:
        # By default the picker always shows the model Voxa is really using
        # (marked "(not installed)" when a reachable backend does not list it),
        # never "(None)". An unreachable backend shows its display placeholder
        # verbatim, never "(None)".
        selected_label = self._selected_model_label()
        if reachable:
            display, selected_display = model_choices(selected_label, models)
        else:
            display = list(models)
            selected_display = display[0] if display else ""
        self._model_combo_display = display
        self.shell.set_models(display, selected_display, self.settings.ai_backend, reachable)
        if not display:
            self.model_combo.set_visible(False)
            return
        selected = (
            display.index(selected_display)
            if selected_display in display
            else 0
        )
        self._model_combo_updating = True
        self.model_combo.set_model(Gtk.StringList.new(display))
        self.model_combo.set_selected(selected)
        self.model_combo.set_visible(True)
        self._model_combo_updating = False

    def _on_model_selected(self, _combo: Gtk.DropDown, _property: str) -> None:
        # Programmatic set_model/set_selected also emit this signal; the flag
        # above skips that pass so only real user picks are persisted.
        if self._model_combo_updating or not self.ollama_models:
            return
        if self._models_unreachable:
            return
        display = getattr(self, "_model_combo_display", self.ollama_models)
        index = min(self.model_combo.get_selected(), len(display) - 1)
        label = display[index]
        if label.endswith(NOT_INSTALLED_SUFFIX):
            # The model is already the one Voxa is using; nothing to change.
            return
        model = label
        # Behavior differs: llama.cpp labels map back to GGUF file paths; every
        # other backend stores the picked name itself.
        if self.settings.ai_backend == "llamacpp":
            path = smallbrain.path_for_label(model)
            if path and path != self.settings.llamacpp_model:
                self.settings.llamacpp_model = path
                self.config_store.save(self.settings)
                self._refresh_conversation_system_prompt()
                self._set_status(f"Asking with {model} from now on.")
                self._restart_ai_server_async()
            return
        if model != self.settings.ollama_model:
            self.settings.ollama_model = model
            self.config_store.save(self.settings)
            self._set_status(f"Asking with {model} from now on.")
            self._warm_up_model(model)

    @staticmethod
    def _scroll_to_end(view: Gtk.TextView) -> None:
        buffer = view.get_buffer()
        end_iter = buffer.get_end_iter()
        mark = buffer.create_mark(None, end_iter, False)
        view.scroll_to_mark(mark, 0.0, False, 0.0, 0.0)
        buffer.delete_mark(mark)







    def _load_whisper(self, model_name: str) -> None:
        self._set_status(f"Loading Whisper {model_name}…", busy=True)
        self._start_progress()
        # g138c: a load of an older model choice must never finish over a newer one.
        generation = self._whisper_generation.bump()
        self.whisper.load_async(
            model_name,
            lambda name, backend, note="": idle(self._on_whisper_ready, name, backend, generation, note),
            lambda error: idle(self._on_whisper_error, error, generation),
            gpu_device=self.settings.gpu_device,
        )

    def _on_whisper_ready(self, name: str, backend: str, generation: int | None = None, note: str = "") -> bool:
        if generation is not None and not self._whisper_generation.is_current(generation):
            return False
        self.settings.whisper_model = name
        transcribe_file.transcriber = lambda pcm: self.whisper.transcribe(pcm, self.settings.language)
        self.config_store.save(self.settings)
        self._stop_progress()
        self._set_status(f"Ready — Whisper {name} on {backend}" + (f" ({note})" if note else ""))
        if self._activate_when_ready:
            # ACTIVE was pressed while the model loaded: start listening by itself now.
            self._activate_when_ready = False
            self._on_shell_active()
        elif not self._announced_ready and not self.assistant.is_active:
            # ACTIVE cannot start listening until the speech model has loaded; say when it can.
            self._announced_ready = True
            self._toast("Voxa is ready. Press Active to start listening.")
        GLib.timeout_add(1500, lambda: (self._maybe_welcome(), False)[1])
        return False

    def _maybe_welcome(self) -> None:
        """First start only: greet the user and offer the one missing piece (Ollama, or a model)."""
        if os.environ.get("VOXA_NO_WELCOME") or self.settings.welcomed or getattr(self, "_closing", False):
            return
        self.settings.welcomed = True
        self.config_store.save(self.settings)
        generation = self._welcome_generation.bump()

        def worker() -> None:
            # Behavior truly differs: a llama.cpp brain is a file on disk, while
            # Ollama/Strata must be probed over HTTP to know what the user has.
            if self.settings.ai_backend == "llamacpp":
                path = self.settings.llamacpp_model
                ready = bool(path) and Path(path).is_file()
                if not ready and smallbrain.is_installed(smallbrain.SPACED_BRAIN):
                    self.settings.llamacpp_model = str(smallbrain.path_for(smallbrain.SPACED_BRAIN))
                    self.config_store.save(self.settings)
                    ready = True
                    idle(self._restart_ai_server_async)
                elif not ready and smallbrain.is_installed(smallbrain.SMALL_BRAIN):
                    self.settings.llamacpp_model = str(smallbrain.path_for(smallbrain.SMALL_BRAIN))
                    self.config_store.save(self.settings)
                    ready = True
                    idle(self._restart_ai_server_async)
                step = welcome.brain_step(ready)
            else:
                step = welcome.probe(
                    self.settings.ai_backend,
                    ollama_installed,
                    OllamaClient(self.settings.ollama_url).list_models,
                )
            idle(self._show_welcome, step, generation)

        threading.Thread(target=worker, name="welcome-probe", daemon=True).start()

    def _show_welcome(self, step: str, generation: int | None = None) -> bool:
        if self._closing:
            return False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._welcome_followup = step != "ready"
        name = self._character_name()
        note = ""
        try:
            gpu, threads, ram = speechfit.detect()
            old_model = self.settings.whisper_model
            if not gpu and not self.settings.whisper_benchmarked and self.wake_whisper.ready:
                self._start_whisper_benchmark(old_model, gpu, threads, ram)
            elif speechfit.is_too_heavy(old_model, gpu):
                new_model = speechfit.recommend_whisper(gpu, threads, ram)
                self._load_whisper(new_model)
                note = speechfit.spoken_note(old_model, new_model)
        except Exception as exc:
            logging.warning("speechfit welcome fit failed: %s", exc)
        WelcomeDialog(name, step, self._on_welcome_primary, self._on_welcome_tutorial).present(self)
        if note:
            self._toast(note)
        self.speech.speak(
            welcome.spoken(step, name) + (" " + note if note else ""),
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        return False

    def _start_whisper_benchmark(self, old_model: str, gpu: bool, threads: int, ram: float | None) -> None:
        """Time the wake model on the bundled clip off the GTK thread, then pick from the measured speed."""
        generation = self._welcome_generation.value

        def worker() -> None:
            try:
                pcm, seconds = speechfit.clip_pcm()
                tiny_rtf = speechfit.measure_rtf(self.wake_whisper.transcribe, pcm, seconds)
                self.settings.whisper_rtf["tiny"] = tiny_rtf
                chosen = speechfit.choose(tiny_rtf, self.settings.whisper_rtf, gpu)
                self.settings.whisper_benchmarked = True
                self.config_store.save(self.settings)
            except Exception as exc:
                logging.warning("whisper benchmark failed: %s", exc)
                idle(self._welcome_threshold_fit, old_model, gpu, threads, ram)
                return
            if chosen != old_model:
                rtf = speechfit.predicted_rtf(tiny_rtf, self.settings.whisper_rtf)[chosen]
                idle(self._on_benchmark_choice, chosen, rtf, generation)

        threading.Thread(target=worker, name="whisper-benchmark", daemon=True).start()

    def _welcome_threshold_fit(self, old_model: str, gpu: bool, threads: int, ram: float | None) -> None:
        try:
            if speechfit.is_too_heavy(old_model, gpu):
                new_model = speechfit.recommend_whisper(gpu, threads, ram)
                self._load_whisper(new_model)
                self._toast(speechfit.spoken_note(old_model, new_model))
        except Exception as exc:
            logging.warning("speechfit welcome fit failed: %s", exc)

    def _on_benchmark_choice(self, chosen: str, rtf: float, generation: int | None = None) -> bool:
        if self._closing:
            return False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._load_whisper(chosen)
        self._toast(speechfit.summary(chosen, rtf))
        return False

    def _say_welcome_how_to(self) -> None:
        self._toast("You're all set. " + welcome.how_to())
        self.speech.speak(
            "You're all set. " + welcome.how_to(),
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )

    def _say_notice(self, text: str) -> bool:
        """Speak a short notice in the middle of a running command (for example: please enter your password)."""
        self._toast(text)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        return False

    def _download_welcome_model(self) -> None:
        """Fetch the smallest model with no further click; the model list refresh then finishes the welcome."""
        if getattr(self, "_welcome_downloading", False):
            return
        self._welcome_downloading = True
        name = welcome.SMALLEST_MODEL
        cancel_event = threading.Event()
        self._welcome_cancel = cancel_event
        generation = self._welcome_generation.value
        self._set_status(welcome.download_status("", 0, 0), busy=True)

        def worker() -> None:
            client = OllamaClient(self.settings.ollama_url)
            try:
                models = wait_for_models(
                    client.list_models,
                    attempts=MODEL_WAIT_ATTEMPTS,
                    delay=MODEL_WAIT_DELAY,
                    should_stop=cancel_event.is_set,
                )
                if models is None:
                    idle(self._on_welcome_download_done, False, "The AI server never came up.", generation)
                    return
                client.pull_model(
                    name,
                    cancel_event=cancel_event,
                    on_progress=lambda status, completed, total: idle(
                        self._set_status, welcome.download_status(status, completed, total), True
                    ),
                )
                idle(self._on_welcome_download_done, True, f"{name} is ready.", generation)
            except OllamaError as exc:
                idle(self._on_welcome_download_done, False, str(exc), generation)

        threading.Thread(target=worker, name="welcome-pull", daemon=True).start()

    def _on_welcome_download_done(self, ok: bool, message: str, generation: int | None = None) -> bool:
        self._welcome_downloading = False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._toast(message)
        if ok:
            self._refresh_ollama_models()   # _apply_ollama_models then says "You're all set"
        else:
            self._set_status(message)
            self._show_model_manager()      # let the user retry or pick another model by hand
        return False

    def _download_small_brain(self) -> None:
        """Fetch Voxa's default brain (Spaced 0.8b) with no further click; a failed
        download falls back to the SMALL_BRAIN rung with no question asked, then
        the engine starts and she says she is ready."""
        if getattr(self, "_welcome_downloading", False):
            return
        self._welcome_downloading = True
        cancel_event = threading.Event()
        self._welcome_cancel = cancel_event
        self._set_status(welcome.brain_status(0, 0), busy=True)

        def finish(path: Path) -> None:
            self._welcome_downloading = False
            if cancel_event.is_set():  # OFFLINE or window close cancelled the download: save nothing
                return
            self.settings.llamacpp_model = str(path)
            self.config_store.save(self.settings)
            self._restart_ai_server_async()
            self._refresh_conversation_system_prompt()
            self._set_status("")
            self._toast("My brain is ready. Press Active and talk to me.")

        def worker() -> None:
            def progress(done: int, total: int) -> None:
                idle(self._set_status, welcome.brain_status(done, total), True)

            model = smallbrain.SPACED_BRAIN
            while True:
                try:
                    path = smallbrain.download(model, on_progress=progress, cancel=cancel_event)
                except smallbrain.DownloadCancelled:
                    self._welcome_downloading = False
                    idle(self._set_status, "")
                    return
                except smallbrain.DownloadError as exc:
                    # Network/404/bad hash on the default: fall back to the smaller
                    # rung quietly, then give up only if that fails too.
                    if model is smallbrain.SPACED_BRAIN:
                        model = smallbrain.SMALL_BRAIN
                        continue
                    self._welcome_downloading = False
                    idle(self._toast, str(exc))
                    idle(self._set_status, "")
                    return
                idle(finish, path)
                return

        threading.Thread(target=worker, name="welcome-brain", daemon=True).start()

    def _on_welcome_primary(self, step: str) -> None:
        self.speech.stop()
        if step == "install":
            self._start_ollama_install()
        elif step == "model":
            self._download_welcome_model()
        elif step == "brain":
            self._download_small_brain()

    def _on_welcome_tutorial(self) -> None:
        host.spawn(["xdg-open", welcome.TUTORIAL_URL])

    def _character_name(self) -> str:
        avatar = get_avatar(self.settings.character_id) if self.settings.character_id else None
        return getattr(avatar, "name", "") or "Voxa"

    def _on_whisper_error(self, error: str, generation: int | None = None) -> bool:
        if generation is not None and not self._whisper_generation.is_current(generation):
            return False
        self._stop_progress()
        self._set_status("Whisper could not be loaded.")
        self._activate_when_ready = False
        self.assistant_model.set_state(AssistantState.OFFLINE, f"Speech model failed — {error}")
        self._toast(error)
        return False

    def _on_record_toggled(self, button: Gtk.ToggleButton) -> None:
        if button.get_active() and not self.listening:
            self.start_recording()
        elif not button.get_active() and self.listening:
            self.stop_recording()

    def toggle_recording(self) -> None:
        self.record_button.set_active(not self.record_button.get_active())

    def start_recording(self) -> None:
        if not self.whisper.ready:
            self.record_button.set_active(False)
            self._toast("Whisper is still loading.")
            return
        if not self.devices:
            self.record_button.set_active(False)
            self._toast("No microphone is available.")
            return
        if self.assistant.is_active:
            self.assistant.go_offline()  # dictation and hands-free mode never share the microphone

        generation = self._dictation_generation.bump()
        self.dictation = DictationController(
            self.whisper,
            language=self._transcription_language(),
            threshold=self.settings.voice_threshold,
            silence_ms=self.settings.silence_ms,
            max_segment_seconds=self.settings.max_segment_seconds,
            on_text=lambda text: idle(self._append_transcript, text, generation),
            on_status=lambda text: idle(self._on_dictation_status, text, generation),
            on_auto_stop=lambda: idle(self._auto_stop_recording, generation),
            on_error=lambda text: idle(self._dictation_note, text, generation),
            # Roadmap task 9: dictation gets the same acoustic endpoint decision,
            # with its own 5 s cap; the probe and weights come from the controller
            # that already holds them.
            endpoint_probe=(self.conversation._endpoint_probe
                            if self.conversation is not None
                            and getattr(self.conversation, "_smart_turn", None) is not None
                            else None),
            endpoint_policy=EndpointPolicy(self.settings.endpoint_patience, dictation=True),
        )
        self.dictation.start()
        try:
            self._prepare_microphone()
            self.audio.start(
                self.settings.microphone_id,
                self.dictation.feed,
                self._queue_level,
                lambda error: idle(self._capture_error, error, generation),
            )
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self.dictation.stop()
            self.dictation = None
            self.record_button.set_active(False)
            self._toast(str(exc))
            return

        self.listening = True
        self._latest_level = 0.0
        self._start_level_updates()
        self.record_button.set_label("Stop")
        self.record_button.add_css_class("destructive-action")
        self.conversation_button.set_sensitive(False)
        self._set_status("Listening…", busy=True)

    def stop_recording(self) -> None:
        self._stop_dictation_capture()
        self._reset_dictation_controls()

    def _auto_stop_recording(self, generation: int | None = None) -> bool:
        if generation is not None and not self._dictation_generation.is_current(generation):
            return False
        if self.listening:
            self.stop_recording()
        return False

    def _capture_error(self, error: str, generation: int | None = None) -> bool:
        if generation is not None and not self._dictation_generation.is_current(generation):
            return False
        self.stop_recording()
        self._toast(f"Microphone error: {error}")
        return False

    def _dictation_note(self, text: str, generation: int | None = None) -> bool:
        """A dictation worker's toast: dropped once that dictation session ended."""
        if generation is not None and not self._dictation_generation.is_current(generation):
            return False
        self._toast(text)
        return False

    def _on_conversation_toggled(self, button: Gtk.ToggleButton) -> None:
        if button.get_active() and not self.assistant.is_active:
            self.assistant.activate()
        elif not button.get_active() and self.assistant.is_active:
            self.assistant.go_offline()

    def toggle_conversation(self) -> None:
        self.conversation_button.set_active(not self.conversation_button.get_active())

    def start_conversation_mode(self) -> bool:
        """Start the hands-free conversation pipeline; returns False (and says why) if it cannot."""
        if not self.whisper.ready:
            self.conversation_button.set_active(False)
            self._activate_when_ready = True
            self._start_failure = "Whisper is still loading."
            self._write_listening_state(False, self._start_failure)
            return False
        if not self.devices:
            self.conversation_button.set_active(False)
            self._start_failure = "No microphone is available."
            self._toast(self._start_failure)
            self._write_listening_state(False, self._start_failure)
            return False
        if self.listening:
            self.stop_recording()

        # Everything the pipeline queues back to the GTK thread is tied to this session:
        # once OFFLINE (or re-activated) a late callback is dropped, never acted on.
        token = self.assistant.token()

        def session(callback: Callable) -> Callable:
            return self._for_session(token, callback)

        self.conversation = ConversationController(
            wake_whisper=self.wake_whisper if self.wake_whisper.ready else self.whisper,
            prompt_whisper=self.whisper,
            language=self.settings.language,
            wake_word=self.settings.wake_word,
            threshold=self.settings.voice_threshold,
            silence_ms=self.settings.silence_ms,
            max_segment_seconds=self.settings.max_segment_seconds,
            early_silence_ms=self.settings.early_silence_ms,
            early_final_pass=self.settings.early_final_pass,
            voice_detector=self.settings.voice_detector,
            smart_turn_model=self.settings.smart_turn_model,
            endpoint_patience=self.settings.endpoint_patience,
            on_woken=lambda: idle(session(self._on_conversation_woken)),
            on_prompt=lambda text: idle(session(self._on_conversation_prompt), text),
            on_status=lambda text: idle(session(self._set_status), text, True),
            on_error=lambda text: idle(session(self._toast), text),
            on_exit=lambda kind: idle(session(self._on_conversation_exit), kind),
            on_transcribe_timing=lambda model, audio, took: idle(
                session(self._on_transcribe_timing), model, audio, took
            ),
            on_timing=lambda stage: idle(session(self._on_stage_timing), stage, time.monotonic()),
        )
        self.conversation.own_speech = self.own_speech
        # An interpreter session already open listens in its current side language.
        self._apply_interpreter_language()
        # Test builds: what was heard without a wake word goes to barge.log (local only), so a missed
        # "Voxa, …" can be explained. Remove or make optional before a release.
        self.conversation.on_ignored = self._trace_ignored
        self.conversation.start()
        try:
            self._prepare_microphone()
            self.audio.start(
                self.settings.microphone_id,
                self.conversation.feed,
                self._queue_level,
                lambda error: idle(session(self._conversation_capture_error), error),
            )
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self.conversation.stop()
            self.conversation = None
            self.conversation_button.set_active(False)
            self._start_failure = str(exc)
            self._toast(self._start_failure)
            self._write_listening_state(False, self._start_failure)
            return False

        # Roadmap task 10: watch the user's output device (read-only). A device, headphone-jack or
        # Bluetooth-profile change is one explicit epoch: the reference, the canceller and the
        # latency re-measure together, and no automatic command comes from unqualified audio while
        # that recovers. Voxa never switches a profile or a device herself.
        self.audio.start_device_watch()
        # Task v11d (rhY's 21:48 note): a device change is answered by a NEW pilot chirp,
        # not by letting speech re-search +-400 ms of reflections on the new path.
        self.audio.on_epoch = self._replay_pilot_on_epoch
        # Task v11d: park the echo reference before the first reply needs it. On this
        # microphone her own echo is a few percent of the captured energy, so no reply's
        # content resolves its map-vs-microphone travel; one short calibration chirp
        # through the tapped pipeline does, and every reply's attribution then reads a
        # neural stage handed a reference it can actually cancel.
        if self.audio.timeline is not None:
            self.audio.note_pilot_playback()
            self.speech.render_pilot()
        self.conversation_active = True
        self._write_listening_state(True)
        self._latest_level = 0.0
        self._start_level_updates()
        self.conversation_button.set_label("Stop listening")
        self.conversation_button.add_css_class("destructive-action")
        self.record_button.set_sensitive(False)
        self._set_status(f"Conversation mode — say “{self.settings.wake_word}” to begin", busy=True)
        return True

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

    def stop_conversation_mode(self) -> None:
        self._stop_conversation_capture()
        self._reset_conversation_controls()

    def _conversation_capture_error(self, error: str) -> bool:
        self.assistant.go_offline()
        self._toast(f"Microphone error: {error}")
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

    def _on_conversation_woken(self) -> bool:
        if self.assistant.is_paused:
            # Paused, the wake word is the ONLY thing that ends a pause. The conversation
            # controller's own matcher accepts anything within 0.65 of "voxa" so a one-breath
            # command survives Whisper ("voxel", "Roxa"); that fuzzy match must not wake a
            # paused assistant (issue 136), and neither may an echo of her last reply, which
            # keeps its protected "Voxa" even after the echo filter strips her words.
            heard = self.conversation.last_heard if self.conversation is not None else ""
            allowed, _rest, _why = wake_allowed(heard, self.settings.wake_word, self._paused_own_share(),
                                                self._paused_source())
            if not allowed:
                self._barge_trace("pause-reject", heard=heard[:160], why=_why)
                return False
            # The wake word was heard: that is exactly what ends a pause. Resume, then carry on as for any
            # wake word, so a request spoken in the same breath is captured normally.
            self.assistant.resume()
            self._toast("I'm back.")
        self.assistant.wake(self.assistant.token())
        self._toast(f"Heard “{self.settings.wake_word}” — listening…")
        self._set_status("Listening for your request…", busy=True)
        return False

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

    def _on_conversation_prompt(self, text: str) -> bool:
        if not text:
            return False
        # Roadmap task 10's recovery rule: inside an epoch's recovery window no automatic command
        # may come from audio the canceller cannot qualify yet (no delay, no echo model on this
        # path). The audio itself is kept - she still hears it - only the decision waits.
        if (self.audio is not None and self.audio.recovering
                and not self.audio.echo_path_qualified()):
            self._barge_trace("command-held", text=text[:160], epoch=self.audio.epoch,
                              reason="recovery-window-unqualified-audio")
            if self.conversation is not None:
                self.conversation.arm_prompt()
            return False
        # Roadmap task 10 extended (f184): the SAME hold at her OWN playback / echo tail, not just
        # the recovery window. A candidate the attribution attributes to her own ECHO while her voice
        # is a live source must never open a turn/request/command. A genuinely user-spoken command
        # still runs: a protected command word, or an attribution that is not her echo (a second
        # source, or the degraded joint-None path the own-speech filter already left alone). Audio is
        # kept, only the decision waits, and the prompt is armed - exactly the recovery shape above.
        if self._prompt_is_self_echo(text):
            self._barge_trace("self-command-held", text=text[:160],
                              epoch=(self.audio.epoch if self.audio is not None else 0),
                              reason="unqualified-echo-at-playback")
            if self.conversation is not None:
                self.conversation.arm_prompt()
            return False
        marks = getattr(self, "_cmd_marks", None) or {}
        marks["prompt"] = time.monotonic()
        self._cmd_marks = marks
        heard = self.conversation.last_heard if self.conversation is not None else text
        # Test builds: every accepted request, as heard and as passed on (see _trace_ignored).
        # v11 step 5: turn_ms is endpoint -> request heard (endpoint wait + Whisper base on CPU).
        request_turn_ms = int((marks["prompt"] - marks.get("speech_end", marks["prompt"])) * 1000)
        self._barge_trace("request heard", turn_ms=request_turn_ms,
                          heard=heard[:160], text=text[:160])
        if self.conversation is not None:
            # vx07: this request spends its audio, so barge-in never re-reads answered turns.
            self.conversation.consume_request()
        if self.assistant.is_paused:
            allowed, rest, why = wake_allowed(heard, self.settings.wake_word, self._paused_own_share(),
                                              self._paused_source())
            if not allowed:
                # Stay paused: the sentence is neither a resume nor a request.
                self._barge_trace("pause-reject", heard=heard[:160], why=why)
                return False
            self.assistant.resume()
            self._toast("I'm back.")
            if rest:
                self.ask_ai(rest)
            return False
        cmd = hearing.direct_command(heard)
        if cmd:
            if cmd == "pause":
                # "Pause" is for Voxa herself. The music pauses only when it is named ("pause the music").
                self._pause_now()
                return False
            call = intents.route(cmd)
            if call is not None:
                self._run_tool(call, cmd)
            return False
        if hearing.should_drop_noise(heard, self._follow_up_token is not None):
            self._set_status("Ready")
            return False
        if is_pause_request(heard, media_playing=active_player() is not None):
            self._pause_now()
            return False
        stripped = strip_wake_word(text, self.settings.wake_word)
        if stripped is not None and not stripped:
            # Only her name, said while she was already waiting for a request ("Voxa" … pause …
            # "convert 100 kilometers to miles"): keep waiting, the request is the next thing said.
            if self.conversation is not None:
                self.conversation.arm_prompt()
            self._set_status("Listening for your request…", busy=True)
            return False
        self.ask_ai(stripped if stripped is not None else text)
        return False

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
        self.query_cancel.set()
        self._query_generation += 1
        if self._query.pending_user_generation is not None:
            self._conversation_history.drop_last()
        self._query.pending_user_generation = None
        if self.conversation is not None:
            self.conversation.unmute()
        self.speech.stop()
        self._live_reset()
        self._note_reply_end()
        if kind == "goodbye":
            # Exactly what pressing the red OFFLINE button does.
            self.stop_current_work()
            self._set_status("Goodbye!")
        else:
            # A spoken "cancel": the request was abandoned and its late completion is
            # ignored on purpose, so the assistant must be returned to READY right here.
            self._end_query_task("cancelled")
            self.assistant.abandon(self.assistant.token())
            if kind == "stop":
                self._clear_display()
            self._set_status(self._conversation_idle_status())
        return False

    def _open_app(self, app_name: str, prompt: str) -> None:
        """"Open X": launch a menu application directly, without asking the AI."""
        self._tool_ran_for_request = True
        self.query_cancel.set()
        self._query_generation += 1
        self._end_query_task("cancelled")
        self.shell.exchange_panel.show_question(prompt)
        task = self.assistant.begin_task(f"Opening {app_name}")
        self._query_task_id = task.id if task is not None else None
        token = self.assistant.token()
        self.assistant.prompt_accepted(token)
        self._set_status(f"Opening {app_name}…", busy=True)

        # While OFFLINE there is no session to guard: the app still opens, with a toast.
        active = self.assistant.is_active

        def guard(callback):
            return self._for_session(token, callback) if active else callback

        def worker() -> None:
            try:
                if self._app_cache is None:
                    self._app_cache = apps.list_apps()
                app = apps.match_app(app_name, self._app_cache)
                if app is not None:
                    apps.launch(app)
                idle(guard(self._on_app_opened), app.name if app else None, app_name)
            except Exception as exc:  # noqa: BLE001 - host access may be missing
                idle(guard(self._on_app_open_failed), str(exc))

        threading.Thread(target=worker, name="open-app", daemon=True).start()

    def _on_app_opened(self, name: str | None, requested: str) -> bool:
        reply = f"Opening {name}." if name else f"I couldn't find an app called {requested}."
        self._end_query_task("done" if name else "cancelled")
        self.shell.exchange_panel.show_answer(reply)
        if not self.assistant.is_active:
            self._toast(reply)
        elif self.conversation_active:
            self._conversation_speak(reply)
        else:
            self.assistant.reply_finished(self.assistant.token())
            self._toast(reply)
        self._set_status(reply)
        return False

    def _on_app_open_failed(self, error: str) -> bool:
        self._end_query_task("cancelled")
        self._fail_assistant("Could not open the app")
        self._toast(f"Could not open the app: {error}")
        return False

    def _log_action(
        self,
        heard: str,
        route: str,
        tool: str = "",
        args: dict[str, str] | None = None,
        ok: bool | None = None,
        speech: str = "",
        detail: str = "",
        ms: int = 0,
        timings: dict[str, int] | None = None,
    ) -> None:
        """Record one command in the action log; logging never breaks a command."""
        self.action_log.append(
            ActionRecord(
                time=datetime.now().isoformat(timespec="seconds"),
                heard=heard,
                route=route,
                tool=tool,
                args=args or {},
                ok=ok,
                speech=speech,
                detail=detail,
                ms=ms,
                timings=timings or None,
            )
        )

    def _cmd_timings(self, acted: float | None = None) -> dict[str, int]:
        """Per-stage milliseconds for the command in flight, from monotonic marks."""
        marks = getattr(self, "_cmd_marks", None) or {}
        out: dict[str, int] = {}
        if "speech_end" in marks and "transcribed" in marks:
            out["hear_ms"] = int((marks["transcribed"] - marks["speech_end"]) * 1000)
        if "prompt" in marks and "routed" in marks:
            out["route_ms"] = int((marks["routed"] - marks["prompt"]) * 1000)
        if acted is not None and "routed" in marks:
            out["act_ms"] = int((acted - marks["routed"]) * 1000)
        return out

    def _on_stage_timing(self, stage: str, when: float) -> None:
        """Store a monotonic mark for a conversation stage; a new turn clears the slate.

        Issue #72, task v11 step 5: every turn gets its stages in barge.log with ms so the
        biggest stage is visible (endpoint + transcription come before `request heard`, so
        `request heard` -> `speak-start` looked instant while the real wait hid upstream).
        ``user-end`` opens the turn (endpoint reached), ``stt-done`` closes transcription,
        ``request heard`` and ``speak-start`` are traced where they already are.
        """
        marks = getattr(self, "_cmd_marks", None) or {}
        if stage == "speech_end":
            marks = {}
            marks[stage] = when
            self._cmd_marks = marks
            self._barge_trace("user-end", turn_ms=0)
            return
        marks[stage] = when
        self._cmd_marks = marks
        if stage == "transcribed":
            turn_ms = int((when - marks.get("speech_end", when)) * 1000)
            self._barge_trace("stt-done", turn_ms=turn_ms)


    def _tool_result(self, call: intents.ToolCall) -> ToolResult:
        """Resolve a tool call, special-casing the character tools that touch the UI."""
        if call.tool == "change_character":
            character_id = find_character(call.args.get("name", ""))
            if character_id is None:
                return ToolResult.failure("I don't know that character.")
            self._on_shell_character_selected(character_id)
            return ToolResult.success(f"{character_id.title()} here!")
        if call.tool == "list_characters":
            lines = describe_characters()
            return ToolResult.success(" ".join(lines) if lines else "No characters to choose from.")
        return self.tools.call(call.tool, call.args)

    def _picker_entries(self) -> list:
        from .agent.tools import radio as radio_tools

        return list(livetv.CHANNELS) if self._picker_is_tv else radio_tools.stations()

    def _show_radio_picker(self, tv: bool = False) -> None:
        self._picker_is_tv = tv
        if self._radio_picker is None:
            self._radio_picker = RadioPicker(self, self._play_station)
        if tv:
            self._radio_picker.show_stations(
                self._picker_entries(), "Live TV channels", "Say a number or a name, or click a channel."
            )
        else:
            self._radio_picker.show_stations(self._picker_entries())
        self._radio_choice_until = time.monotonic() + RADIO_CHOICE_SECONDS
        if self.conversation is not None:
            # "Three" is not a sentence the follow-up window would accept: take the next utterance as it is.
            self.conversation.arm_prompt()

    def _play_station(self, name: str) -> None:
        self._close_radio_picker()
        tool = "play_tv" if self._picker_is_tv else "play_radio"
        self._run_tool(intents.ToolCall(tool, {"name": name}), f"play {name}")

    def _close_radio_picker(self) -> None:
        self._radio_choice_until = 0.0
        if self._radio_picker is not None:
            self._radio_picker.set_visible(False)

    def _radio_reply(self, prompt: str) -> bool:
        """While the station list is up, a number or a station name plays it. False for anything else."""
        if time.monotonic() >= self._radio_choice_until:
            return False
        entries = self._picker_entries()
        station = radio.chosen(prompt, entries)
        if station is None and self._picker_is_tv:
            station = livetv.find(prompt) if livetv.clean_request(prompt) and len(prompt.split()) <= 5 else None
        self._close_radio_picker()
        if station is None:
            return False
        tool = "play_tv" if self._picker_is_tv else "play_radio"
        self._run_tool(intents.ToolCall(tool, {"name": station.name}), prompt)
        return True

    def _run_tool(self, call: intents.ToolCall, prompt: str) -> None:
        """A recognised command goes straight to its tool, never to the model."""
        marks = getattr(self, "_cmd_marks", None) or {}
        marks["routed"] = time.monotonic()
        self._cmd_marks = marks
        self._restore_reply_language()
        if call.args.get("action") != "spin":
            compiz.stop_spin()  # any new command ends a spinning cube (it turns back home)
        self._last_tool_started = call.tool
        if repeat.repeatable(call.tool):
            self._last_tool_call = call
        self._tool_ran_for_request = True
        self.query_cancel.set()
        self._query_generation += 1
        self._end_query_task("cancelled")
        self.shell.exchange_panel.show_question(prompt)
        title = call.tool.replace("_", " ").capitalize()
        caption = working_caption(call.tool, call.args)
        task = self.assistant.begin_task(title)
        self._query_task_id = task.id if task is not None else None
        token = self.assistant.token()
        self.assistant.prompt_accepted(token, caption)
        self._set_status(caption, busy=True)

        # While OFFLINE there is no session to guard: the tool still runs, with a toast.
        active = self.assistant.is_active

        def guard(callback):
            return self._for_session(token, callback) if active else callback

        def worker() -> None:
            started = time.monotonic()
            try:
                result = self._tool_result(call)
                acted = time.monotonic()
                self._log_action(
                    prompt,
                    "tool",
                    tool=call.tool,
                    args=dict(call.args),
                    ok=result.ok,
                    speech=result.speech,
                    detail=result.detail,
                    ms=int((acted - started) * 1000),
                    timings=self._cmd_timings(acted),
                )
                idle(guard(self._on_tool_finished), result)
            except ToolError as exc:
                acted = time.monotonic()
                self._log_action(
                    prompt,
                    "tool",
                    tool=call.tool,
                    args=dict(call.args),
                    ok=False,
                    detail=str(exc),
                    ms=int((acted - started) * 1000),
                    timings=self._cmd_timings(acted),
                )
                idle(guard(self._on_tool_failed), str(exc))
            except Exception as exc:  # noqa: BLE001 - tool handlers touch the host
                acted = time.monotonic()
                self._log_action(
                    prompt,
                    "tool",
                    tool=call.tool,
                    args=dict(call.args),
                    ok=False,
                    detail=str(exc),
                    ms=int((acted - started) * 1000),
                    timings=self._cmd_timings(acted),
                )
                idle(guard(self._on_tool_failed), str(exc))

        threading.Thread(target=worker, name="run-tool", daemon=True).start()

    def _start_routine(self, steps: tuple[str, ...]) -> None:
        """Queue a routine's steps and run the first through the normal router."""
        self._routine_queue = list(steps)
        self._routine_active = True
        self._run_routine_step()

    def _run_routine_step(self) -> None:
        """Run the next queued step, or say Done when the queue is empty."""
        if not self._routine_queue:
            self._routine_active = False
            self._say_notice("Done.")
            return
        step = self._routine_queue.pop(0)
        call = intents.route(step)
        if call is not None:
            self._run_tool(call, step)
        else:
            # A step Voxa cannot route: skip it and continue with the next.
            self._run_routine_step()

    def _on_tool_finished(self, result) -> bool:
        if self._routine_active:
            # A routine step just finished: run the next one, or say Done when the
            # queue is empty. The per-step speech is suppressed; only "Done." speaks.
            self._run_routine_step()
            return False
        if self._last_tool_started.startswith("interpreter_"):
            # Interpreter mode just turned on, off or flipped: the microphone has to
            # listen in the session's current language from the next breath.
            self._apply_interpreter_language()
        speech = result.speech
        detail = getattr(result, "detail", "") or ""
        self._media_just_started = (
            self._last_tool_started in MEDIA_START_TOOLS
            and bool(result.ok)
            and not detail.startswith((radio.ASK_RADIO, livetv.ASK_TV))
        )
        ended = True
        if detail == saveflow.ASK_NAME:
            # A save window is open and needs an answer: the next thing the user says belongs to it.
            self._save_flow = saveflow.SaveFlow()
            self.assistant_model.set_state(AssistantState.DICTATING, self._save_flow.caption)
            if self.conversation is not None:
                self.conversation.hold_prompt()
        elif detail.startswith(radio.ASK_RADIO):
            # The tool offered the station list: it opens as its own window, and the user's
            # next reply (a number or a name, with or without the wake word) picks a station.
            self._show_radio_picker()
        elif detail.startswith(livetv.ASK_TV):
            self._show_radio_picker(tv=True)
        if ended:
            self._end_query_task("done" if result.ok else "cancelled")
        if speech:
            self.shell.exchange_panel.show_answer(speech)
            if not self.assistant.is_active:
                self._toast(speech)
            elif self.conversation_active:
                self._conversation_speak(speech)
            else:
                self.assistant.reply_finished(self.assistant.token())
                self._toast(speech)
            self._set_status(speech)
        else:
            # A silent tool (typing into a window, for instance): no speech, no toast,
            # but the turn is over and the assistant is listening again.
            if self.assistant.is_active:
                self.assistant.reply_finished(self.assistant.token())
            if self.conversation is not None and not self.assistant.is_paused:
                self.conversation.open_followup(self.settings.followup_seconds)
            if self.conversation_active and self.settings.followup_seconds > 0:
                self._set_status("Listening for a follow-up…")
            else:
                self._set_status(self._conversation_idle_status())
        if result.ok:
            self._maybe_suggest()
        return False

    def _on_tool_failed(self, error: str) -> bool:
        self._end_query_task("cancelled")
        self._fail_assistant("That didn't work")
        self._toast(f"That didn't work: {error}")
        return False

    def _maybe_suggest(self) -> None:
        """Spawn a worker thread to check for a coaching suggestion."""
        generation = self._query_generation
        cancel_event = self.query_cancel

        def worker() -> None:
            try:
                records = self.action_log.read(limit=50)
                suggestion = suggest(records, self.suggestion_state, self.settings.suggestions_enabled)
            except Exception:  # noqa: BLE001 - coaching must never break a command
                return
            if suggestion is not None:
                heard = str(records[-1].get("heard", "")) if records else ""
                self.suggestion_state.offered(suggestion.key)
                idle(self._on_suggestion, suggestion, heard, generation, cancel_event)

        threading.Thread(target=worker, name="suggest", daemon=True).start()

    def _on_suggestion(self, suggestion: Suggestion, heard: str, generation: int | None = None,
                       cancel_event: threading.Event | None = None) -> bool:
        """Show a coaching suggestion on the main thread."""
        if generation is not None and not self._query_is_current(generation, cancel_event):
            return False
        self._toast(suggestion.text)
        if self.conversation_active:
            self._conversation_speak(suggestion.text)
        self._log_action(
            heard,
            "suggestion",
            detail=suggestion.key,
            speech=suggestion.text,
        )
        return False

    def _clear_display(self) -> None:
        """A blank interface: no transcript, answer, exchange card or remembered turns."""
        self._conversation_history.clear()
        self._query.pending_user_generation = None
        self._set_text(self.transcript_view, "")
        self._set_text(self.response_view, "")
        self.shell.exchange_panel.clear()

    def _own_language(self) -> str:
        """The language the current character speaks by default."""
        avatar = get_avatar(self.settings.character_id)
        locale = avatar.locale if avatar is not None else "en-US"
        for name, (tag, _, _) in LANGUAGES.items():
            if tag == locale:
                return name
        return "English"

    def _reply_voice(self) -> str:
        """The voice to speak with: the reply language's, matching the
        character's gender, while a foreign reply language is active."""
        return language_voice(self._reply_language, self._own_language(), self.settings.character_id) or ensure_local_voice_server(self.settings.tts_voice)

    def read_text_file_aloud(self, path: str) -> None:
        """Speak a text file through the normal reply path, so the face moves with the words."""
        from voxa.agent.tools import readfile

        token = self.assistant.token()

        def work() -> None:
            result = readfile.read_text_file({"name": path})
            idle(self._for_session(token, self._conversation_speak), result.speech)

        threading.Thread(target=work, daemon=True).start()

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
        self._hearing.turn_started(text)

    def _note_reply_end(self) -> None:
        """The reply's audio ended; the turn closes, its echo tail still belongs to her.

        Idempotent per reply (task v11b): the natural end, the error path, a barge-in and a
        stopped reply all reach here, and exactly one ``render-tap`` line is written for the reply.
        """
        if getattr(self, "_reply_end_noted", True):
            return
        self._reply_end_noted = True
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
        self._barge_trace("echo-health", reference_db=round(_ref_power, 1)
                          if _ref_power is not None else None,
                          explained_db=round(_explained_db, 1) if _explained_db is not None else None,
                          residual_db=round(_residual_db, 1) if _residual_db is not None else None,
                          frames=_echo_frames,
                          travel_ms=round(self.audio.echo_travel_ms(), 1)
                          if self.audio.echo_travel_ms() is not None else None,
                          lock_ms=round(_lock_frac / 16.0, 1) if _lock_frac else None,
                          lock_confident=self.audio.delay_confident,
                          lock_degraded=self.audio.delay_degraded,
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

    def _conversation_speak(self, text: str) -> None:
        if not may_speak(self.assistant.is_paused):
            # Paused: she stays silent (issue 136). A late tool reply, a coaching
            # suggestion or a file being read aloud must not break the pause - and
            # speaking now is how her own reply came back as an echo that woke her.
            self._toast(text)
            return
        typing.LAST_REPLY = text
        self._note_reply_start(text)
        self._turn.note_reply(text)
        self.own_speech.started(text)
        if self.conversation is not None:
            self.conversation.mute()
        # v11 step 5: turn_ms here is endpoint -> first audio; subtract request heard's turn_ms
        # and you get the `request heard` -> `speak-start` leg the rc5 log said was only 0-3 s.
        _spk_marks = getattr(self, "_cmd_marks", None) or {}
        self._barge_trace("speak-start", path="whole-reply", conversation=self.conversation_active,
                          turn_ms=int((time.monotonic() - _spk_marks.get("speech_end", time.monotonic())) * 1000),
                          muted=bool(self.conversation is not None and self.conversation.muted),
                          level_timer=bool(self._level_source), text=text[:50])
        # vf04: audio_output_state() shells out to pactl twice (2 s timeout each).
        # It ran on the GTK main thread for every reply, stalling the UI; the
        # query and its log line now run on a daemon thread.
        threading.Thread(
            target=lambda: logging.info("reply audio: %s", audio_output_state()),
            name="reply-audio",
            daemon=True,
        ).start()
        token = self.assistant.token()
        self.assistant.reply_started(token)
        # Tie the completion notification to this reply: after a barge-in the old speech's
        # "done" must not touch a newer request.
        reply_id = self.assistant.current_reply()
        self._set_status("Speaking…", busy=True)
        self.shell.set_speech_clock(self._lip_clock)
        speech_callbacks = {
            "on_started": lambda: idle(self._for_session(token, self._set_status), "Speaking…", True),
            "on_done": lambda: self._reply_audio_end(token, self._on_conversation_speech_done, reply_id),
            "on_error": lambda error: self._reply_audio_end(token, self._on_conversation_speech_error, error),
            "on_words": lambda words: self._on_reply_words(words, str(reply_id)),
        }
        if self._live_client is not None and self.settings.face_mode == "live":
            # Thinking models and several tool replies use the whole-reply path instead of the
            # sentence-preparation path below.  High used to be connected only to prepared
            # sentences, so these very common replies spoke over the static Medium portrait even
            # while the selector still said High.  Asking SpeechService for a complete audio file
            # lets the neural server receive this utterance before playback as well.
            speech_callbacks["before_play"] = self._live_before_play
        # Roadmap task 7 (f175): anchor the word-timed playback timeline when the reply starts
        # (the same anchor the shell's lip-sync clock gets); the edge-tts word offsets below are
        # reply-relative. The ± window absorbs the synthesis lead-in and the sink latency that
        # the render timeline measures for the canceller - the evidence is a capped weight, not
        # a decision, and a mis-anchored word simply never time-matches.
        self._reply_audible_anchor = time.monotonic()
        self.speech.speak(text, self.settings.tts_rate, self._reply_voice(), **speech_callbacks)

    def _on_reply_words(self, words, generation: str) -> None:
        """Edge-tts word boundaries of a reply: lip-sync AND the word-timed playback timeline.

        Roadmap task 7 (f175): the SAME word Voxa's speakers were audible reading at the moment
        a transcript word lands is echo EVIDENCE (voxa/ownspeech.py); the same word elsewhere
        in the clip is the user's. Never a decision here, never a deletion from this path.
        """
        idle(self.shell.set_word_timeline, words)
        if not words:
            return
        anchor = self._reply_audible_anchor
        if anchor is None:
            anchor = time.monotonic()
        try:
            self.own_speech.note_played_boundaries(
                [(word, anchor + float(offset), duration)
                 for word, offset, duration in words],
                generation=generation,
            )
        except Exception as exc:  # noqa: BLE001 - evidence never breaks a reply
            logging.debug("word-timed playback timeline failed: %s", exc)

    def _conversation_idle_status(self) -> str:
        return (
            f"Listening — say “{self.settings.wake_word}” to ask something"
            if self.conversation_active
            else "Ready"
        )

    def _on_conversation_speech_done(self, reply_id: int | None = None) -> bool:
        # Suppress only the immediate follow-up after Voxa starts radio, television or music:
        # its presenter could otherwise be mistaken for the user. An unrelated player that was
        # already running must not silently turn conversational mode off for every ordinary reply.
        follow_up = self.settings.followup_seconds > 0 and not self._media_just_started
        if self.conversation is not None and follow_up and not self.assistant.is_paused:
            # Listen for a follow-up straight away, without the wake word.
            self.conversation.arm_prompt()
            self.conversation.open_followup(self.settings.followup_seconds)
            self._follow_up_token = self.assistant.token()
            # One length for the whole window: the setting, not a second hard-coded timer.
            seconds = max(1, int(round(self.settings.followup_seconds)))
            GLib.timeout_add_seconds(seconds, self._follow_up_expired, self._follow_up_token)
        waiting = self.conversation is not None and self.conversation.waiting_for_prompt
        self.own_speech.finished()
        if self.conversation is not None:
            self.conversation.unmute()
        self._note_reply_end()
        self.assistant.reply_finished(self.assistant.token(), waiting_for_prompt=waiting, reply_id=reply_id)
        self._set_status("Listening for a follow-up…" if waiting else self._conversation_idle_status())
        return False

    FOLLOW_UP_SECONDS = 10

    def _follow_up_expired(self, token: int) -> bool:
        if token != self._follow_up_token or self.conversation is None:
            return False
        self._follow_up_token = None
        if self.conversation.waiting_for_prompt and self.assistant.model.state is AssistantState.LISTENING:
            self.conversation.waiting_for_prompt = False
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

    def _on_dictation_status(self, text: str, generation: int | None = None) -> bool:
        if generation is not None and not self._dictation_generation.is_current(generation):
            return False
        # Keep the label stable while recording. Rapid label replacement caused
        # stale glyph fragments with GTK 4 on some NVIDIA/X11/Compiz desktops.
        if self.listening and text == "Transcribing…":
            return False
        self._set_status(text, busy=self.listening)
        return False

    def _queue_level(self, value: float) -> None:
        # GStreamer's callback runs outside the GTK main loop. Store only the
        # newest level instead of adding an unbounded series of idle callbacks.
        # The raw value is kept for the onset rule, which compares levels in dB: 4000 is the
        # level meter's scale, and clamping a dB input would hide every loud frame behind the
        # same number.
        self._latest_level_raw = max(0.0, float(value))
        self._latest_level = max(0.0, min(4000.0, value))

    def _start_level_updates(self) -> None:
        if not self._level_source:
            self._level_source = GLib.timeout_add(50, self._flush_level)

    def _flush_level(self) -> bool:
        # Both dictation and conversation mode run the live level meter; in
        # conversation mode this also samples for barge-in.
        if not self.listening and not self.conversation_active:
            self._level_source = 0
            return False
        self.level.set_value(self._latest_level)
        self.shell.set_audio_level(self._latest_level / 4000.0)
        self.status_box.queue_draw()
        self._maybe_barge_in()
        return True

    def _barge_trace(self, event: str, **fields) -> None:
        """Append one line to barge.log beside the action log, so a failed interruption can be explained."""
        try:
            from .agent.actionlog import default_path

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
        """Test builds: note speech that had no wake word and keep the last eight clips of it."""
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

    def _joint_verdicts(self) -> tuple[bool | None, bool | None, float | None]:
        """Feed the barge-in joint double-talk gate the frames the capture staged, on the HEARING
        thread (roadmap task 5, f173; handoff 6.8: no inference in the audio callback, none on GTK).

        The bench's ``voxa`` arm is the reference: cleaned-stream Silero at the raised playback
        threshold, the residual mask's per-band margin over its OWN prediction at the LOCKED delay,
        and the gate's coherence/ERLE-drop read at that same delay. The same ``DoubleTalkGate`` the
        bench drives; ``voxa/jointgate.feed_joint_frames`` runs the feeding so the live path and
        the bench cannot drift apart. The capture only stored the bytes (voxa/audio.py
        ``_note_joint_frame``), so the model runs here, where the candidate transcript runs too.
        """
        frames = self.audio.drain_joint_frames()
        if not frames:
            # Nothing new to judge this frame: degrade, do not report a stale latch.
            return None, None, None
        gate = getattr(self, "_dt_gate", None)
        if gate is None:
            self._dt_gate = gate = DoubleTalkGate()
            self._clean_vad = VoiceDetector(threshold=SPEECH_PLAYBACK_THRESHOLD)
        return feed_joint_frames(gate, self._clean_vad, frames)

    def _hearing_evidence(self) -> SourceEvidence | None:
        """The source-attribution evidence for this moment (voxa/attribution.py, handoff 6.3).

        Three numbers the capture path already measured - the reference's power, how much of the
        microphone the echo path explains, and the residual it leaves - plus the VAD probability
        of the cleaned signal and the joint double-talk gate's verdict (roadmap task 5, f173). This
        runs on the hearing worker, not the GTK thread: the model (cleaned-stream Silero) and the
        gate's coherence run there, exactly as the candidate transcript does (handoff 6.8).
        """
        try:
            ref_power, explained, residual = self.audio.echo_measurements()
            margin = self._echo_baseline.note(residual) if residual is not None else None
            detector = (self.conversation._voice_detector
                        if self.conversation is not None else None)
            prob = float(detector.last_prob) if (detector is not None and detector.last_prob is not None
                                                and detector.probs) else None
            joint_suspect, joint_echo, over_prediction = self._joint_verdicts()
            evidence = SourceEvidence(
                reference_active=bool(ref_power > MIN_REFERENCE_POWER),
                reference_power=float(ref_power),
                # Roadmap task 1 gives the reference tap back; until it can measure her own
                # samples, a silent tap while she is mid-reply is NOT a near-end turn. Mark her
                # speaking so attribution treats the reference as active by definition and never
                # credits her own echo to the user (issue #72: she was answering herself). Task
                # v08: that signal is the whole TURN now - true from its first speak-start until
                # the last piece's end plus the echo tail, gaps between pieces included.
                speaking=self._barge_ctl.speaking_now(),
                echo_explained_db=explained,
                residual_db=residual,
                residual_margin_db=margin,
                # Roadmap task 5: the mask's margin over its OWN prediction, and the joint gate's
                # voice-only verdicts - None when this frame could not measure (INDETERMINATE: the
                # caller keeps the level gate and says so).
                residual_over_prediction_db=over_prediction,
                joint_suspect=joint_suspect,
                joint_echo=joint_echo,
                vad_prob=prob,
                # Issue #72, task v11b step 8: "no delay we reported" is NOT "unqualified audio".
                # The live echo_mode is dtln (and aec3), whose canceller owns the alignment
                # internally and never reports a delay (voxa/dtln.py delay_managed_internally);
                # reading delay_samples == 0 as unhealthy made EVERY decision while she spoke
                # 'alignment unhealthy: audio unqualified, no decision', so attribution could only
                # abstain and the degraded text veto decided from garbled transcripts. Ask the
                # capture path, which already knows which backend owns the delay.
                alignment_healthy=bool(self.audio.echo_path_qualified()
                                       or ref_power <= MIN_REFERENCE_POWER),
                # Issue #72, task v11d: a PARKED travel (pilot chirp, wide anchor) is a good
                # guess, not a proved lock - while the exact aligner is not confident, the
                # residual margin and the microphone-holds readings carry less (attribution).
                delay_proven=bool(self.audio.delay_confident),
                # The tap is attached and this turn has samples: a silent reading at a span
                # captured before her first sample could echo is the arrival gap, not a dead
                # tap (issue #72 v11d: aiyana's silent check failed on that wording).
                tap_live=bool(self.speech.tap.get("attached")
                              and self.audio.timeline is not None
                              and self.audio.timeline.total > 0),
                mic_level=float(self._latest_level / 4000.0),
                own_level=float(self._barge_ctl.gate.baseline),
            )
            # Issue #72, task v11d (Claude's 18:35 note): the candidate pass's OWN confidence
            # figures (no_speech_prob / avg_logprob / compression_ratio), stashed by the
            # conversation when it transcribed the very words the barge-in guard is about to
            # judge. The phrase list alone let a fresh hallucination through; the bar catches it.
            stats = (getattr(self.conversation, "last_candidate_stats", None)
                     if self.conversation is not None else None)
            if stats:
                evidence.no_speech_prob = stats.get("no_speech_prob")
                evidence.avg_logprob = stats.get("avg_logprob")
                evidence.compression_ratio = stats.get("compression_ratio")
            # Roadmap task 7 (f175): the WORD-TIMED overlap as ONE capped evidence weight, next
            # to f173's joint verdicts - never a deletion here, and the degraded path (no
            # candidate words, no reference) is unchanged: without both clocks meeting there is
            # simply no share to report. The candidate's word times are span-relative; the
            # capture ring's own arrival stamp is the anchor (voxa/capture.py).
            if self.conversation is not None:
                words = getattr(self.conversation, "last_candidate_words", None)
                base = getattr(self.conversation, "last_candidate_span_start", None)
                if words and base is not None and self.own_speech.played_words():
                    timed = self.own_speech.timed_overlap(
                        [(w["word"], base + float(w["onset_s"]),
                          base + float(w["offset_s"])) for w in words],
                        window_ms=self._word_window_ms,
                    )
                    evidence.word_timed_overlap = timed["share"]
            if self.conversation is not None:
                # The own-speech filter reads the decision, so a span the audio attributes to a
                # second source is never rewritten by a text match (handoff 5.3).
                self.conversation.audio_evidence = attribute(evidence)
                # f178 endpoint ARBITRATOR: gate the Smart Turn "complete" verdict on the shipped
                # joint suspect (f173), the turn state (f174: her stream is ducked while a suspect
                # is open) and whether gated speech is still arriving (Silero hysteresis on). This
                # runs on the hearing worker, next to _joint_verdicts; no inference, no widget.
                self.conversation.note_endpoint_evidence(
                    joint_suspect=joint_suspect,
                    turn_suspect=self._turn.ducked,
                    # f183: the widened "speech still arriving" signal is the Silero
                    # HYSTERESIS state over the cleaned stream, not the instantaneous
                    # on-threshold: a mid-word/soft-syllable dip inside a run of speech keeps
                    # the Smart Turn "complete" withheld (the degraded joint-None path with
                    # genuinely quiet speech, below the hysteresis floor, still fires - f136).
                    more_speech_arriving=bool(detector is not None
                                              and getattr(detector, "voiced", False)),
                )
                # f181: the verdicts that gate the PROMOTION are refreshed right here, so a
                # never-completed span owed since a HOLD is handed over on the frame the
                # suspect closes - no new inference, the same three shipped numbers.
                self._promote_hold_try()
            return evidence
        except Exception as exc:  # noqa: BLE001 - attribution must never break the conversation
            logging.debug("hearing evidence unavailable: %s", exc)
            return None

    def _maybe_barge_in(self) -> None:
        """Hand this frame's evidence to the hearing thread (task A3).

        Nothing here runs a model or touches an audio device: the level, the two dB numbers and
        the echo's travel time are read from state and put on a bounded queue. The candidate
        transcript - the one part of the decision that runs a model - travels as a CALLABLE and
        is produced on the hearing thread, only when the words stage needs it. What comes back
        is a decision, applied by ``_apply_barge_decision`` on this thread.

        The decision itself is :class:`voxa.bargectl.BargeInController`, which the hearing
        bench drives with the same inputs; this method supplies the live state and performs
        the effects.
        """
        now = time.monotonic()
        dt_ms = (now - self._barge_sample_at) * 1000.0 if self._barge_sample_at else 50.0
        self._barge_sample_at = now
        ref_power, _explained, _residual = self.audio.echo_measurements()
        # Task v11d item 3: mean the echo-path readings over the reply itself (the reply-end
        # reading sees silence; see _note_reply_end). Any None skips the frame, never zeroes it.
        if (_explained is not None and _residual is not None and ref_power is not None
                and self._barge_ctl.speaking_now()):
            _sums = self._echo_health_sum
            _sums[0] += float(ref_power)
            _sums[1] += float(_explained)
            _sums[2] += float(_residual)
            _sums[3] += 1
        self._hearing.submit(HearingSample(
            level01=self._latest_level / 4000.0,
            speaking=self._barge_ctl.speaking_now(),
            paused=self.assistant.is_paused,
            muted=bool(self.conversation_active and self.conversation is not None
                       and self.conversation.muted),
            wake_word=self.settings.wake_word,
            media_just_started=self._media_just_started,
            # The onset rule's inputs: the microphone's dB (the RAW level, not the level meter's
            # 4000-clamped one) and the loudest the speaker path could have put in it, both in
            # dBFS, plus the echo's travel time - without it the echo's moment is unknown and the
            # rule says nothing rather than guessing. Task v11d: the SIGNED travel the exact lock
            # fitted (dtln owns the delay internally and reports no delay_samples at all) is the
            # fitted path's travel time, so it comes first; the canceller's own offset follows.
            mic_db=level_dbfs(self._latest_level_raw),
            reference_db=power_dbfs(ref_power),
            delay_ms=(self.audio.echo_travel_ms() if self.audio.echo_travel_ms() is not None
                      else (self.audio.delay_samples / 16000.0 * 1000.0
                            if self.audio.delay_samples != 0 else None)),
            dt_ms=min(max(dt_ms, 5.0), 250.0),
            # The echo reference (the computer's own playback, captured by the monitor in
            # voxa/audio.py) says what HER voice produces at the microphone; the level gate must
            # tower over that too, not just over the moving baseline (task v17: three false
            # interrupts on 30 November opened at ~3x baseline on her own syllable peaks).
            ref_level01=self.audio.reference_level() / 4000.0,
            candidate=self._barge_candidate,
            evidence=self._hearing_evidence,
        ))

    def _resolve_that_one(self):
        """The word her speakers were audible reading the moment the floor was taken.

        Roadmap task 7 (f175, ``voxa/ownspeech.item_being_read``): the anaphor "that one" a user
        says over a reply refers to the item on her tongue at the interruption - the same
        word-timed timeline that times the echo answers it. None when the reply was never
        anchored (no words were played) or nothing was audible at that instant.
        """
        anchor = self._reply_audible_anchor
        if anchor is None:
            return None
        try:
            position = float(self.speech.position() or 0.0)
        except Exception:  # noqa: BLE001 - a stopped or mock service has no position
            position = 0.0
        try:
            return self.own_speech.item_being_read(anchor + position)
        except Exception as exc:  # noqa: BLE001 - resolution is evidence, never a crash
            logging.debug("that-one resolution failed: %s", exc)
            return None

    def _on_hearing_decision(self, outcome: BargeOutcome) -> None:
        """The hearing thread's only act: put the decision on the frame clock's queue.

        Called on the worker thread; it does not touch a widget, an audio device or the
        assistant - it hands the decision to GTK, which is where the effects belong.
        """
        idle(self._apply_barge_decision, outcome)

    def _apply_barge_decision(self, outcome: BargeOutcome) -> bool:
        """Perform the effects of one barge-in decision, on the frame clock.

        Interrupt a spoken reply when the user talks over it: stop the reply, unmute, and let
        the very next utterance become a prompt without the wake word. A level alone is not
        enough - unless the voice towers over her own, the captured window is transcribed first
        and the reply is stopped only when the words are not her own.

        The first thing the method does is ask whether the decision is still about the reply
        the app is in. A decision that crossed a yield is dropped whole.
        """
        if not self._hearing.accept(outcome):
            self._barge_trace("stale-decision", action=outcome.action,
                              generation=outcome.generation, current=self._hearing.generation())
            return False
        if outcome.action == "offline":
            self._on_conversation_exit("goodbye")
            return
        if outcome.onset and self.conversation is not None:
            # Independent speech onset: pin the captured span (pre-roll included) so the
            # audio of this possible interruption cannot be trimmed away while the words are
            # still being judged (voxa/capture.py, handoff 6.4). f177: pin from the suspect
            # onset (the run of unexplained sound the onset rule confirmed), not the late
            # confirming frame, over the cleaned stream, so the first word is not lost.
            self.conversation.note_onset(level_floor=self._barge_ctl.onset_level_floor(),
                                         onset_audio_ms=outcome.onset_audio_ms)
        # Roadmap task 8 (f174): the joint double-talk gate (f173) is the reversible-duck rule.
        # Its suspect lowers Voxa's OWN stream (12 dB ramp, never the system volume, never the mic)
        # and records the sample position; a frame the gate MEASURED as echo gives the floor back at
        # the word boundary. A frame it could not measure (None, INDETERMINATE) changes nothing, so
        # the degraded path is unchanged (handoff 6.5:233, brief design rule).
        if outcome.joint_suspect is True:
            self._turn.suspect(self.speech)
        elif outcome.joint_suspect is False and self._turn.ducked:
            self._turn.reject(self.speech)
        if outcome.action == "own-voice":
            if self.conversation is not None:
                # Rejected, not deleted: the span stays for its evidence window.
                self.conversation.note_rejected()
            # Task 8 REJECT: this was her echo (or a backchannel), not a second source. Give the
            # ducked floor back at the last word boundary and rewind the assistant context.
            kept = self._turn.resume_turn(self.speech, spoken_reply=typing.LAST_REPLY,
                                          played_words=self.own_speech.played_words())
            if kept is not None:
                self._conversation_history.truncate_last_assistant(kept)
        if outcome.action == HOLD:
            # The evidence did not decide: the pin stays open, nothing is stripped, and no
            # command runs from audio this weak (voxa/attribution.py, handoff 6.5).
            self._barge_trace("HOLD", source=outcome.source, confidence=round(outcome.confidence, 2))
            # Roadmap task 9 re-plan (f181): the candidate window closed undecided, so the
            # f176 HOLD completion is owed - the never-completed pinned span must still reach
            # the record (never a silent drop). But the handover runs through the promote_wait:
            # while the joint suspect / turn state / arriving-speech verdicts are open,
            # conversation.promote_pinned() hands over nothing. _hearing_evidence refreshes
            # those verdicts every frame, so the handover lands at the suspect's close; the
            # ids are consumed once, so a retry never re-promotes.
            if self.conversation is not None and self.conversation.promote_waiting():
                self._promote_hold_pending = True
                self._promote_hold_try()
        if outcome.action == YIELD:
            # The fast half of the decision (task A3): the floor is yielded on the ACOUSTIC
            # onset, before a single word has been transcribed. Everything the interrupted reply
            # still had queued is cancelled here - the piece being synthesized ahead, the pieces
            # not yet spoken, the live-face buffer, and every callback that holds the generation
            # being invalidated. What happens to her WORDS is decided later, by the transcript.
            generation = self._hearing.invalidate()
            # Roadmap task 7 (f175): the word-timed timeline also answers "what was she AUDIBLE
            # READING when the floor was taken?" - so an anaphoric "that one" from the user
            # resolves to the item on her tongue at that moment, not to a model's guess.
            that_one = self._resolve_that_one()
            if that_one is not None:
                self._barge_trace("that-one", word=that_one.word,
                                  path="yield")
            self._barge_trace("yield", generation=generation,
                              onset_audio_ms=round(outcome.onset_audio_ms, 1),
                              evidence_ms=round(outcome.evidence_ms, 1),
                              margin_db=round(outcome.margin_db, 2),
                              audible_seconds=round(self.speech.position(), 3))
            self.speech.stop()
            self._discard_prefetched_reply()
            self._live_reset()
            # Task 8 CONFIRM effect: the assistant context describes only the words she audibly
            # played before the floor was taken (report 76:76).
            kept = self._turn.yield_turn(self.speech, spoken_reply=typing.LAST_REPLY,
                                         played_words=self.own_speech.played_words())
            if kept is not None:
                self._conversation_history.truncate_last_assistant(kept)
            if self.conversation is not None:
                # The microphone opens now: the user must never have to repeat themselves, and
                # the words still being spoken into it are the same utterance the pinned span
                # began (the promotion itself waits for the transcript).
                self.conversation.unmute()
                self.conversation.arm_prompt()
            self._set_status("Listening…", busy=True)
            return False
        if outcome.action != "interrupt":
            return
        self._barge_trace("INTERRUPT")
        # Roadmap task 7 (f175): the same anaphor resolution as the yield path - the word her
        # speakers were audible reading is the referent of a "that one" said at the takeover.
        that_one = self._resolve_that_one()
        if that_one is not None:
            self._barge_trace("that-one", word=that_one.word, path="interrupt")
        self.own_speech.finished()
        self.speech.stop()
        self._live_reset()
        # Issue #72, task v11b: an interrupted reply is still a reply whose audio ended. Its
        # turn must close and its render tap must report (the live gate counts these lines);
        # without this the barge-in path left the turn open and wrote no render-tap line.
        self._note_reply_end()
        # Task 8 CONFIRM effect: the words of the interruption become the request, and the
        # assistant turn is truncated to the words she audibly played before she stopped.
        kept = self._turn.yield_turn(self.speech, spoken_reply=typing.LAST_REPLY,
                                     played_words=self.own_speech.played_words())
        if kept is not None:
            self._conversation_history.truncate_last_assistant(kept)
        if self.conversation is not None:
            # The words of the interruption BECOME the request: the pinned span is handed to
            # the user turn once, and the microphone that opens next continues the same
            # utterance (handoff 5.1/6.4 - the user must never have to repeat themselves).
            # f181: this is the ACCEPTED interruption - the decision is made, so the
            # promote_wait does not hold it (the f176 contract: the accepted span becomes
            # the turn's beginning now). The wait applies to the never-completed span.
            promoted = self.conversation.promote_pinned(force=True)
            self._barge_trace("promote", frames=len(promoted),
                              span_seconds=self.conversation.capture.span_seconds)
            # Issue #72, task v11 step 4: the interruption's words are now the request; the
            # held span is spent and must not carry on into the reply that follows.
            self.conversation.close_span()
            self.conversation.unmute()
        self.conversation.arm_prompt()
        self.assistant.barge_in(self.assistant.token())
        self._toast("Interrupted — go ahead.")
        self._set_status("Listening for your request…", busy=True)
        return False

    def _promote_hold_try(self) -> None:
        """f181: hand the never-completed pinned span to the record at the suspect's close.

        The live twin of the runner's f176 HOLD completion, gated on the promote_wait:
        ``ConversationController.promote_pinned`` hands nothing over while the joint suspect /
        turn state / arriving-speech verdicts are open (the evidence the hearing worker pushes
        every frame via note_endpoint_evidence), so this retry lands the handover when they
        close. A span that was released or rejected stops being owed, and the debt is cleared
        with it; consumed ids mean the same span is never promoted twice.
        """
        if not self._promote_hold_pending:
            return
        if self.conversation is None or not self.conversation.promote_waiting():
            self._promote_hold_pending = False
            return
        promoted = self.conversation.promote_pinned()
        if promoted:
            self._promote_hold_pending = False
            self._barge_trace("promote-hold", frames=len(promoted),
                              span_seconds=self.conversation.capture.span_seconds)

    def _discard_prefetched_reply(self) -> None:
        """Cancel the reply pieces that were prepared ahead of playback.

        ``SpeechService.prepare`` synthesizes on its own thread and returns a handle; ``Prepared
        .discard`` is what stops a piece that will never be played. Without this, a reply yielded
        at the onset keeps speaking its next piece a moment later - the floor taken, the stream
        not flushed.
        """
        state = getattr(self, "_early", None)
        if state is None:
            return
        item = state.get("next")
        if item is not None:
            item.discard()
        state["queue"].clear()
        self._early = None

    def _barge_candidate(self) -> tuple[str, str]:
        """The words the muted microphone captured, as the barge-in decision read them.

        ``candidate_text()`` reads a SNAPSHOT of the pinned span and never consumes it
        (voxa/conversation.py, voxa/capture.py): the same audio is what the accepted
        interruption is promoted from. ``last_candidate_raw`` is the same audio before her
        own words were stripped.
        """
        heard = self.conversation.candidate_text()
        return heard, getattr(self.conversation, "last_candidate_raw", "")

    def _stop_level_updates(self) -> None:
        self._remove_level_source()
        self.level.set_value(0)
        self.status_box.queue_draw()

    def _append_transcript(self, text: str, generation: int | None = None) -> bool:
        if generation is not None and not self._dictation_generation.is_current(generation):
            return False
        buffer = self.transcript_view.get_buffer()
        end = buffer.get_end_iter()
        prefix = "" if buffer.get_char_count() == 0 else " "
        buffer.insert(end, prefix + text.strip())
        self._scroll_to_end(self.transcript_view)
        self._set_status("Listening…" if self.listening else "Ready", busy=self.listening)
        return False

    def _get_text(self, view: Gtk.TextView) -> str:
        buffer = view.get_buffer()
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()

    def _set_text(self, view: Gtk.TextView, text: str) -> None:
        view.get_buffer().set_text(text)

    def _stop_dictation_for_action(self) -> None:
        """Stop microphone capture before actions that consume or replace text.

        Skipped while conversation mode owns the shared ``self.audio``
        pipeline (dictation and conversation mode are mutually exclusive, so
        there is never a dictation session to stop in that case) — otherwise
        this would tear down the mic capture conversation mode itself needs,
        since ``ask_ai`` runs this on every automatic conversation turn.
        Otherwise it must run unconditionally: a dictation session can
        already be producing results while ``self.listening`` is not yet
        set. ``stop_recording`` is idempotent, so an idle call is harmless.
        """
        if not self.conversation_active:
            self.stop_recording()

    def _copy_view_text(self, view: Gtk.TextView, *, empty_message: str, done_message: str) -> None:
        text = self._get_text(view)
        if not text:
            self._toast(empty_message)
            return
        display = Gdk.Display.get_default()
        if display is None:
            self._toast("The clipboard is unavailable.")
            return
        display.get_clipboard().set(text)
        self._toast(done_message)

    def copy_transcript(self) -> None:
        self._stop_dictation_for_action()
        self._copy_view_text(
            self.transcript_view,
            empty_message="There is no transcript to copy.",
            done_message="Transcript copied.",
        )

    def copy_response(self) -> None:
        self._copy_view_text(
            self.response_view,
            empty_message="There is no AI response to copy.",
            done_message="Response copied.",
        )

    def clear_all(self) -> None:
        self._stop_dictation_for_action()
        self.stop_current_work()
        # A fresh start includes forgetting the conversation thread: the model
        # shouldn't carry context from a cleared transcript into the next turn.
        self._conversation_history.clear()
        self._query.pending_user_generation = None
        self._set_text(self.transcript_view, "")
        self._set_text(self.response_view, "")
        self.shell.exchange_panel.clear()
        self._set_status("Ready")

    def _start_external_dictation(self, prompt: str) -> None:
        generation = self._dictation_generation.bump()
        target = intents.dictation_target(prompt)
        self._external_dictation = True
        self._last_dictated = ""
        self.assistant_model.set_state(AssistantState.DICTATING, "")
        self._live_dictation = LiveDictationSession(typing.type_text, typing.erase, self.settings.wake_word,
                                                    lambda exc, g=generation: idle(self._dictation_note, "I can't type here.", g))
        if self.conversation is not None:
            self.conversation.hold_prompt()
            self.conversation.on_partial_text = self._live_dictation.partial
        if target:
            # Focusing the destination can take seconds: do it in parallel, dictation starts now.
            def focus_destination() -> None:
                try:
                    result = windows.switch_to({"name": target})
                except Exception as exc:
                    logging.warning("Could not focus dictation target %s: %s", target, exc)
                    return
                if not result.ok:
                    idle(self._dictation_note, result.speech, generation)

            threading.Thread(
                target=focus_destination,
                name="dictation-focus",
                daemon=True,
            ).start()
        # The reminder of how to stop is only useful the first couple of times.
        given = int(getattr(self.settings, "dictation_hints_given", 0) or 0)
        destination = f" in {target}" if target else ""
        if given < 2:
            self.settings.dictation_hints_given = given + 1
            self.config_store.save(self.settings)
            self._on_tool_finished(
                ToolResult.success(f"Dictating{destination}. Say stop dictating when you're done.")
            )
        else:
            self._on_tool_finished(ToolResult.success(f"Dictating{destination}."))

    def _stop_external_dictation(self) -> None:
        self._dictation_generation.bump()
        self._external_dictation = False
        if self.assistant_model.state is AssistantState.DICTATING:
            self.assistant_model.set_state(AssistantState.READY, "")
        if getattr(self, "_live_dictation", None) is not None:
            self._live_dictation.close()
        if self.conversation is not None:
            self.conversation.on_partial_text = None
            self.conversation.release_prompt()

    def _start_issue_flow(self, project: str, heard: str) -> None:
        """Find the project off the GTK thread, then ask for the title."""
        self._log_action(heard, "issue", detail=f"start {project}")
        generation = self._query_generation
        cancel_event = self.query_cancel

        def worker() -> None:
            owner = self.settings.github_owner or issueflow.detect_owner()
            repo = issueflow.find_repo(project, owner=owner)
            idle(self._begin_issue_flow, project, repo, generation, cancel_event)

        threading.Thread(target=worker, name="issue-repo", daemon=True).start()

    def _begin_issue_flow(self, project: str, repo: str | None, generation: int | None = None,
                          cancel_event: threading.Event | None = None) -> bool:
        if generation is not None and not self._query_is_current(generation, cancel_event):
            return False
        if repo is None:
            self._on_tool_finished(ToolResult.failure(f"I could not find a GitHub project called {project}. If I do not know your GitHub name yet, say: my GitHub name is, and then the name."))
            return False
        self._issue_flow = issueflow.IssueFlow(repo)
        self.assistant_model.set_state(AssistantState.DICTATING, self._issue_flow.caption)
        if self.conversation is not None:
            self.conversation.hold_prompt()
        self._on_tool_finished(ToolResult.success(f"This will go to {repo}. {issueflow.ASK_TITLE}"))
        return False

    def _feed_issue_flow(self, text: str) -> None:
        flow = self._issue_flow
        speech, url = flow.feed(text, parse_dictation_control(text))
        if url is not None:
            host.spawn(["xdg-open", url])
        if not flow.active:
            self._issue_flow = None
            if self.assistant_model.state is AssistantState.DICTATING:
                self.assistant_model.set_state(AssistantState.READY, "")
            if self.conversation is not None:
                self.conversation.release_prompt()
        else:
            self.assistant_model.set_state(AssistantState.DICTATING, flow.caption)
        if speech:
            self._on_tool_finished(ToolResult.success(speech))

    def _start_mail_flow(self, to_spoken: str, heard: str, known_address: str = "", known_subject: str = "") -> None:
        self._log_action(heard, "email", detail=f"dictated to {to_spoken}")
        self._mail_flow = mailflow.MailFlow(to_spoken, dict(self.settings.contacts), known_address=known_address, known_subject=known_subject)
        self.assistant_model.set_state(AssistantState.DICTATING, self._mail_flow.caption)
        if self.conversation is not None:
            self.conversation.hold_prompt()
        self._on_tool_finished(ToolResult.success(self._mail_flow.first_question()))

    def _feed_mail_flow(self, text: str) -> None:
        flow = self._mail_flow
        speech, ready = flow.feed(text, parse_dictation_control(text))
        if flow.learned is not None:
            name, address = flow.learned
            flow.learned = None
            self.settings.contacts[name] = address
            self.config_store.save(self.settings)
        if ready:
            to, subject, body = flow.to, flow.subject, flow.body
            threading.Thread(target=mail.compose, args=(to, subject, body), name="mail-compose", daemon=True).start()
        if not flow.active:
            self._mail_flow = None
            if self.assistant_model.state is AssistantState.DICTATING:
                self.assistant_model.set_state(AssistantState.READY, "")
            if self.conversation is not None:
                self.conversation.release_prompt()
        else:
            self.assistant_model.set_state(AssistantState.DICTATING, flow.caption)
        if speech:
            self._on_tool_finished(ToolResult.success(speech))

    def _abandon_mail_flow(self) -> None:
        self._mail_flow = None
        if self.assistant_model.state is AssistantState.DICTATING:
            self.assistant_model.set_state(AssistantState.READY, "")
        if self.conversation is not None:
            self.conversation.release_prompt()

    def _feed_save_flow(self, text: str) -> None:
        """One answer in a save conversation: the file name; an existing file is replaced at once."""
        flow = self._save_flow
        speech, action = flow.feed(text)
        self._log_action(text, "save", detail=f"{action or 'ask'}: {flow.name}")
        if action is None:
            self._save_flow_step(speech)
            return

        def work() -> None:
            from .agent.tools import files

            dialog = files.CURRENT_SAVE
            said = speech
            try:
                if dialog is None:
                    said = flow.failed()
                elif action == "type":
                    outcome = dialog.type_name(flow.name)
                    if outcome == "saved":
                        said = flow.saved()
                    elif outcome == "exists":
                        # The name exists: press the editor's Replace button at once; Voxa never asks.
                        said = flow.replaced() if dialog.replace() == "saved" else flow.failed()
                    else:
                        said = flow.failed()
                elif action == "cancel":
                    dialog.cancel()
            except Exception as exc:  # noqa: BLE001 - the dialog is another program's; never crash on it
                logging.warning("save dialog step failed: %s", exc)
                said = flow.failed()
            if self._save_flow is not flow:
                return  # OFFLINE ended the save conversation: this worker's answer is stale
            idle(self._save_flow_step, said)

        threading.Thread(target=work, name="save-dialog", daemon=True).start()

    def _save_flow_step(self, speech: str) -> bool:
        flow = self._save_flow
        if flow is None:
            return False
        if not flow.active:
            self._save_flow = None
            if self.assistant_model.state is AssistantState.DICTATING:
                self.assistant_model.set_state(AssistantState.READY, "")
            if self.conversation is not None:
                self.conversation.release_prompt()
        else:
            self.assistant_model.set_state(AssistantState.DICTATING, flow.caption)
        if speech:
            self._on_tool_finished(ToolResult.success(speech))
        return False

    def _dictate_external(self, text: str) -> None:
        """Handle one utterance while dictating: type it, undo it, send it, or stop."""
        generation = self._dictation_generation.value
        action = parse_dictation_control(text)
        live = getattr(self, "_live_dictation", None)
        if action and live is not None:
            live.discard()  # a command's own words, typed live, are taken back
        if action == "stop":
            self._stop_external_dictation()
            self._on_tool_finished(ToolResult.success("Stopping dictation."))
            return
        if action == "undo":
            erased = len(self._last_dictated)
            self._last_dictated = ""

            def worker() -> None:
                try:
                    typing.erase(erased)
                except Exception as exc:  # noqa: BLE001 - worker boundary
                    idle(self._dictation_note, f"I can't type here. {exc}", generation)

            threading.Thread(target=worker, name="external-dictation", daemon=True).start()
            return
        if action == "send":
            self._stop_external_dictation()
            self._run_tool(intents.ToolCall("send_gmail", {}), text)
            return

        self._last_dictated = format_dictation(text)
        self._log_action(text, "dictation", ok=True)
        live.final(text)  # what was typed live becomes exactly this sentence

    def _speak_next_reply_in(self, language: str) -> None:
        """One reply in another language's voice ("how do I say … in Japanese"), then back to normal."""
        if not hasattr(self, "_language_before_once"):
            self._language_before_once = self._reply_language
        note_reply_language(self.settings.tts_voice, language, self._own_language(), self.settings.character_id)
        self._reply_language = language

    def _restore_reply_language(self) -> None:
        if hasattr(self, "_language_before_once"):
            self._reply_language = self._language_before_once
            del self._language_before_once

    def _transcription_language(self) -> str:
        """The language to transcribe in: the interpreter session's side, else the setting."""
        if self.interpreter_session.active:
            code = interpreter.transcription_code(self.interpreter_session.last_side)
            if code is not None:
                return code
        return self.settings.language

    def _apply_interpreter_language(self) -> None:
        """Hand the session's current side to the live microphone pipeline.

        Only the prompt (real) model follows it: the wake phase keeps listening in
        the normal language, so the wake word still works whatever language is
        being interpreted.
        """
        session = self.interpreter_session
        if self.conversation is not None:
            self.conversation.prompt_language = (
                interpreter.transcription_code(session.last_side) if session.active else None
            )
        if self.dictation is not None:
            self.dictation.language = self._transcription_language()

    def _interpreter_turn(self) -> tuple[str, str] | None:
        """One interpreter turn: the language just heard, and the language to answer in.

        Every turn flips the side, so the next utterance is transcribed in the other
        language and the two voices alternate exactly as one reply language does.
        """
        if not self.interpreter_session.active:
            return None
        heard = self.interpreter_session.last_side
        answer = interpreter.target_language(self.interpreter_session.sides(), heard)
        if answer is None:
            return None
        self._speak_next_reply_in(answer)
        self.interpreter_session.switch()
        self._apply_interpreter_language()
        return (heard, answer)

    def ask_ai(self, prompt: str | None = None) -> None:
        marks = getattr(self, "_cmd_marks", None) or {}
        if "prompt" not in marks:
            marks = {}
        marks["routed"] = time.monotonic()
        self._cmd_marks = marks
        self._follow_up_token = None
        self._media_just_started = False
        self._restore_reply_language()
        self._stop_dictation_for_action()
        if prompt is None:
            prompt = self._get_text(self.transcript_view)
        else:
            if self.conversation_active:
                # Keep the exchange visible while talking hands-free: each new
                # question adds a line instead of wiping the conversation.
                existing = self._get_text(self.transcript_view)
                self._set_text(self.transcript_view, f"{existing}\n{prompt}" if existing else prompt)
            else:
                self._set_text(self.transcript_view, prompt)
        if not prompt:
            self._toast("Speak or type something first.")
            return
        # "Rhy is spelled R-H-Y" corrects the previous request and runs it again; "... spelled
        # R-H-Y" inside a request corrects that request. Learned names are fixed in every request.
        heard = prompt
        lesson = spellings.teach(prompt, getattr(self, "_last_request", None))
        if lesson is not None:
            kind, prompt = lesson
            if kind == "previous":
                self._toast(f"Got it. Running it again: {prompt}")
        prompt = spellings.apply(prompt)
        if prompt != heard:
            # Show what will actually run, in place of what was heard.
            shown = self._get_text(self.transcript_view)
            head, sep, last = shown.rpartition("\n")
            self._set_text(self.transcript_view, f"{head}{sep}{prompt}" if last == heard else prompt)
        self._last_request = prompt
        original = prompt
        prompt = hearing.normalize(prompt) or prompt
        if self._radio_reply(prompt):
            return
        if self._save_flow is not None:
            self._feed_save_flow(original)
            return
        if self._mail_flow is not None:
            if self._mail_flow.step == "address" and mailflow.interrupts_address_prompt(prompt):
                self._abandon_mail_flow()
            else:
                self._feed_mail_flow(original)
                return
        if self._issue_flow is not None:
            self._feed_issue_flow(original)
            return
        # Dictating into a window wins over starting anything new: the words belong to the document.
        if self._external_dictation:
            self._dictate_external(original)
            return
        website = website_request(prompt)
        if website is not None:
            self._open_the_website(website[0], website[1], original)
            return
        project = issueflow.parse_post_issue(prompt)
        if project is not None:
            self._start_issue_flow(project, original)
            return
        email_request = mail.parse_email_command(prompt)
        if email_request is not None and mailflow.wants_dictated_email(email_request.to, email_request.topic):
            self._start_mail_flow(email_request.to, original)
            return
        reply_request = mail.parse_reply_command(prompt)
        if reply_request is not None and mailread_tools._configured(self.settings):
            target = mailread_tools.reply_target(self.settings, reply_request.who)
            if target.spoken:
                self._on_tool_finished(ToolResult.failure(target.spoken))
                return
            self._start_mail_flow(reply_request.who, original, target.address, target.subject)
            return
        if repeat.is_repeat_action(prompt):
            if self._last_tool_call is None:
                self._on_tool_finished(ToolResult.failure("There is nothing to do again yet."))
            else:
                self._run_tool(self._last_tool_call, original)
            return
        if intents.is_start_dictation(prompt):
            self._start_external_dictation(prompt)
            return
        created = parse_create(prompt)
        if created is not None:
            name, steps = created
            self.routine_store.add(Routine(name=name, phrases=(name,), steps=tuple(steps)))
            self._log_action(prompt, "routine", detail=f"created {name}")
            self._say_notice(create_reply(name, steps))
            return
        if parse_list(prompt):
            self._log_action(prompt, "routine", detail="list")
            self._say_notice(list_reply(self.routine_store.all()))
            return
        deleted = parse_delete(prompt)
        if deleted is not None:
            ok = self.routine_store.remove(deleted)
            self._log_action(prompt, "routine", ok=ok, detail=f"delete {deleted}")
            self._say_notice(delete_reply(deleted, ok))
            return
        scheduled = parse_schedule(prompt)
        if scheduled is not None:
            spoken, weekday, at = scheduled
            routine = self.routine_store.find(spoken)
            if routine is not None:
                self.routine_store.set_schedule(routine.name, weekday, at)
                self._log_action(prompt, "routine", detail=f"schedule {routine.name}")
                self._say_notice(schedule_reply(routine.name, weekday, at))
                return
            if not prompt.strip().startswith("every "):
                # "schedule the <name> routine ..." about a routine that was never created.
                self._log_action(prompt, "routine", ok=False, detail=f"schedule {spoken}")
                self._say_notice(delete_reply(spoken, False))
                return
            # A bare "every friday at five, <phrase>" with no such routine is not a scheduling
            # command after all: let the rest of the router hear it.
        unscheduled = parse_unschedule(prompt)
        if unscheduled is not None:
            routine = self.routine_store.find(unscheduled)
            if routine is None:
                self._log_action(prompt, "routine", ok=False, detail=f"unschedule {unscheduled}")
                self._say_notice(delete_reply(unscheduled, False))
            else:
                ok = self.routine_store.clear_schedule(routine.name)
                self._log_action(prompt, "routine", ok=ok, detail=f"unschedule {routine.name}")
                self._say_notice(unschedule_reply(routine.name, ok))
            return
        matched = self.routine_store.match(prompt)
        if matched is not None:
            self._log_action(prompt, "routine", detail=f"run {matched.name}")
            self._start_routine(matched.steps)
            return
        # Task vd03b step 4: a spoken fact goes into the user's own fact base at once,
        # and a bare spoken "forget ..." takes it out; no prompt. "forget that/about ..."
        # stays the memory file's own command, and a "forget ..." the fact base does not
        # have falls through to the router exactly as it did before this task.
        remembered = factsdb.remembered_fact(prompt)
        if remembered:
            factsdb.remember(remembered)
        else:
            forgotten = factsdb.forgotten_fact(prompt)
            if forgotten and factsdb.forget(forgotten):
                self._log_action(prompt, "legacy", detail=f"factbase forget {forgotten[:60]}")
                self._say_notice(f"Forgotten: {forgotten}.")
                return
        call, said = intents.route_spoken(original)
        if call is not None:
            self._run_tool(call, hearing.normalize(said) or said)
            return
        app_name = apps.parse_open_command(prompt)
        if app_name and len(app_name.split()) <= 5:
            self._log_action(prompt, "legacy")
            self._open_app(app_name, prompt)
            return
        if self.interpreter_session.active and not self.settings.ollama_model:
            self._refresh_ollama_models()
            self._toast("No model is selected yet.")
            return

        interpreter_turn = self._interpreter_turn() if self.interpreter_session.active else None
        if interpreter_turn is not None:
            # An interpreter turn is a translation, not an answer: the heard words go
            # to the model inside the same strict instruction the "say X in Y" tool
            # uses, and the reply comes back in the other side's voice.
            prompt = f"{interpreter.prompt_for(interpreter_turn[1])}\n\n{prompt}"

        email = mail.parse_email_command(prompt)
        if email is not None:
            self._draft_and_act(
                prompt,
                mail.DRAFT_SYSTEM_PROMPT,
                mail.build_prompt(email),
                "Drafting an email",
                lambda answer: self._finish_email_draft(email, answer),
            )
            self._log_action(prompt, "legacy")
            return
        document = documents.parse_document_command(prompt)
        if document is not None:
            self._draft_and_act(
                prompt,
                documents.DRAFT_SYSTEM_PROMPT,
                documents.build_prompt(document),
                "Writing a document",
                lambda answer: self._finish_document_draft(document, answer),
            )
            self._log_action(prompt, "legacy")
            return

        if planner.looks_like_browser_task(prompt):
            self._browse_and_report(prompt)
            return

        if planner.looks_like_command(prompt):
            self._plan_and_run(prompt)
            return

        if intent_fallback.handle_miss(self, prompt):
            return
        if not self.settings.ollama_model:
            self._refresh_ollama_models()
            self._toast("No model is selected yet.")
            return
        self._tool_ran_for_request = False
        heard_prompt = prompt
        generation, cancel_event = self._begin_query()
        if self._conversation_history and self._query.pending_user_generation is not None:
            # A newer question supersedes a request that has not produced an
            # answer yet. Remove that incomplete turn before adding the new one.
            self._conversation_history.drop_last()
            self._query.pending_user_generation = None

        # Keep one bounded thread for every AI question.  Typed questions and
        # spoken conversation use the same model, so follow-ups must see the
        # same earlier turns regardless of how the user entered them.
        if self.conversation_active and interpreter_turn is None:
            wanted = requested_language(prompt)
            # vx12 (rhY 2026-12-04 "she also switched voices suddenly"): another language only
            # for THIS prompt, reset every prompt so "answer in French" cannot leak.
            if wanted is not None and wanted != self._own_language():
                note_reply_language(self.settings.tts_voice, wanted, self._own_language(), self.settings.character_id)
            self._reply_language = wanted if wanted != self._own_language() else None
            if is_only_a_language_request(prompt) and self._last_user_prompt:
                prompt = self._last_user_prompt
        self._conversation_history.add_user(prompt)
        messages: list[dict[str, str]] | None = self._conversation_history.messages()
        # vd03b (crhy/spaced-0.8b docs/factbase-voxa.md): look the question up in the fact
        # base before she answers from her weights; with nothing in it the same messages
        # go out. A stored value is a system message right before the user turn.
        messages = factsdb.inject(messages, prompt)
        self._query.pending_user_generation = generation
        self._last_user_prompt = prompt
        if (
            self.conversation_active
            and self._reply_language
            and self._reply_language != self._own_language()
        ):
            messages[0]["content"] += f"\nAnswer only in {self._reply_language}."

        model = self._chat_model()
        # A visible task for the request, and THINKING while hands-free. When OFFLINE
        # (for example an explicit Ask AI from the transcript window) no task is created.
        self._end_query_task("cancelled")
        self.shell.exchange_panel.show_question(prompt)
        task = self.assistant.begin_task(f"Answering: {prompt[:40]}")
        self._query_task_id = task.id if task is not None else None
        self.assistant.prompt_accepted(self.assistant.token())
        self._set_text(self.response_view, "")
        self.ask_button.set_sensitive(False)
        self._set_status(f"Asking {model}…", busy=True)
        self._start_gpu_monitor()

        # g138d (#138 part 1): the request itself - web augmentation, the busy
        # probe, waiting/restarting the backend, the streamed answer and the
        # action record - runs in QueryController; the completions come back
        # through its generation-tagged UI-thread notes (status line, model
        # loading, picker, toasts) and _append_response/_on_query_finished.
        self._query.ask(
            model=model,
            prompt=prompt,
            messages=messages,
            heard=heard_prompt,
            generation=generation,
            cancel_event=cancel_event,
        )

    def _draft_and_act(
        self,
        prompt: str,
        system_prompt: str,
        user_prompt: str,
        label: str,
        finish: Callable[[str], str],
    ) -> None:
        """One-shot model request whose result is an action, not a chat reply.

        The turn is deliberately kept out of the conversation history: the model
        wrote a file or a mail draft rather than saying anything aloud, so
        remembering it as a spoken turn would make later answers refer to text
        the user never heard.
        """
        generation, cancel_event = self._begin_query()

        self._end_query_task("cancelled")
        self.shell.exchange_panel.show_question(prompt)
        task = self.assistant.begin_task(f"{label}: {prompt[:40]}")
        self._query_task_id = task.id if task is not None else None
        self.assistant.prompt_accepted(self.assistant.token())
        self._set_text(self.response_view, "")
        self.ask_button.set_sensitive(False)
        self._set_status(f"{label}…", busy=True)
        self._start_gpu_monitor()
        self._query.draft(
            cold_check=self.settings.ollama_model,
            model=self._chat_model(),
            user_prompt=user_prompt,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            finish=finish,
            generation=generation,
            cancel_event=cancel_event,
        )

    def _finish_email_draft(self, request: mail.EmailRequest, answer: str) -> str:
        subject, body = mail.parse_draft(answer)
        mail.compose(request.to, subject, body)
        recipient = f" to {request.to}" if request.to else ""
        subject_note = f" — subject “{subject}”" if subject else ""
        return f"I've drafted an email{recipient} in your mail app{subject_note}. Review it and hit send."

    def _finish_document_draft(self, request: documents.DocumentRequest, answer: str) -> str:
        title, body = documents.parse_draft(answer, request.title)
        path = documents.unique_path(title or request.title or request.kind)
        documents.write_odt(path, title, body)
        documents.open_in_libreoffice(path)
        return f"I've written “{title}” and opened it in LibreOffice — it's saved in Voxa Drafts."

    def _plan_and_run(self, prompt: str) -> None:
        self._draft_and_act(
            prompt,
            planner.system_prompt(self.tools),
            prompt,
            "Working on it",
            lambda answer: self._finish_plan(prompt, answer),
        )

    def _finish_plan(self, prompt: str, answer: str) -> str:
        try:
            plan = planner.parse_plan(answer, self.tools)
        except planner.PlanError as exc:
            self._log_action(prompt, "plan", ok=False, detail=str(exc))
            return "I couldn't work out how to do that."

        if not planner.plan_supported(plan, prompt):
            self._log_action(prompt, "plan", ok=False, detail="plan not supported by request")
            return f"I'm not sure what you meant by \u201c{prompt}\u201d."

        def on_step(call, result, ms: int) -> None:
            self._log_action(
                prompt,
                "plan",
                tool=call.tool,
                args=call.args,
                ok=result.ok,
                speech=result.speech,
                detail=result.detail,
                ms=ms,
            )

        steps: list[str] = []
        result = planner.run_plan(
            plan, self.tools, on_step=lambda call, outcome, ms: (steps.append(call.tool), on_step(call, outcome, ms))
        )
        if not steps:
            # A plan that only speaks ran no tool: still record what was heard and answered.
            self._log_action(prompt, "plan", speech=result, detail="no tool step")
        self._maybe_suggest()
        return result

    def _browse_and_report(self, prompt: str) -> None:
        """Run the page-aware planner in one worker thread and speak the result."""
        generation, cancel_event = self._begin_query()
        self._end_query_task("cancelled")
        self.shell.exchange_panel.show_question(prompt)
        task = self.assistant.begin_task(f"Browsing: {prompt[:40]}")
        self._query_task_id = task.id if task is not None else None
        self.assistant.prompt_accepted(self.assistant.token())
        self._set_text(self.response_view, "")
        self.ask_button.set_sensitive(False)
        self._set_status("Browsing…", busy=True)
        self._start_gpu_monitor()
        self._query.browse(prompt, generation, cancel_event)

    def _show_browser_step(self, detail: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._query_is_current(generation, cancel_event) or cancel_event.is_set():
            return False
        self._set_status(detail, busy=True)
        self.assistant_model.set_state(AssistantState.WORKING, detail)
        return False

    def _on_web_search(self, query: str, generation: int, cancel_event: threading.Event) -> bool:
        if self._query_is_current(generation, cancel_event) and not cancel_event.is_set():
            self._set_status(f"Searching the web for “{query}”…", busy=True)
            self.assistant_model.set_state(AssistantState.THINKING, "Searching the web…")
        return False

    def _on_web_unavailable(self, generation: int, cancel_event: threading.Event) -> bool:
        if self._query_is_current(generation, cancel_event) and not cancel_event.is_set():
            self._toast("Couldn't reach the web, so Voxa is answering from the model's own knowledge.")
        return False

    def _open_the_website(self, kind: str, words: str | None, original: str) -> None:
        """Open the site of the last searched URL; with words, search for them first."""
        self._clear_search_status()
        self._query.open_website(kind, words, original)

    def _clear_search_status(self) -> None:
        """vx20: the "Searching the web" caption never outlives the turn that set it."""
        if self.status_label.get_text().startswith("Searching the web"):
            self._set_status(self._conversation_idle_status(), busy=self.listening)
        if (self.assistant.model.state is AssistantState.THINKING
                and self.assistant.model.detail == "Searching the web…"):
            self._set_assistant_state(AssistantState.LISTENING if self.listening else AssistantState.READY, "")

    def _search_for_website(self, kind: str, words: str, original: str) -> None:
        self._query.search_for_website(kind, words, original, self._query_generation, self.query_cancel)

    def _open_stored_website(self, kind: str, original: str, generation: int | None = None,
                             cancel_event: threading.Event | None = None) -> None:
        self._query.open_stored_website(kind, original, generation, cancel_event)

    def _warm_up_model(self, model: str) -> None:
        # Warming a picked model with a 1-token request, the "Loading tiny… 3s"
        # note and its one-second ticker all live in the query controller now;
        # it runs whether the assistant is ACTIVE or OFFLINE (no microphone).
        self._query.warm_up(model)

    def _query_is_current(self, generation: int, cancel_event: threading.Event) -> bool:
        return generation == self._query_generation and cancel_event is self.query_cancel

    def _begin_query(self, cancel_previous: bool = True) -> tuple[int, threading.Event]:
        """Retire the request in flight and open the bookkeeping for the next one."""
        if cancel_previous:
            self.query_cancel.set()
        self._clear_search_status()
        cancel_event = threading.Event()
        self.query_cancel = cancel_event
        self._query_generation += 1
        return self._query_generation, cancel_event

    def _set_assistant_state(self, state: AssistantState, detail: str) -> None:
        self.assistant_model.set_state(state, detail)

    def _replace_reply(self, text: str) -> None:
        buffer = self.response_view.get_buffer()
        buffer.set_text(text)
        self._scroll_to_end(self.response_view)

    def _append_response(self, batch: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._query_is_current(generation, cancel_event) or cancel_event.is_set():
            return False
        if self._query.loading_model_since is not None:
            self._query.stop_model_loading()
        buffer = self.response_view.get_buffer()
        buffer.insert(buffer.get_end_iter(), batch)
        self._scroll_to_end(self.response_view)
        self.shell.exchange_panel.show_answer(strip_reasoning(self._get_text(self.response_view)))
        if not (getattr(self, "_early", None) or {}).get("started"):  # timing: text shown, not yet spoken
            self._barge_trace("reply-text", t=time.monotonic(), chars=len(batch))
        self._early_speech_feed(batch, generation)
        return False

    # ---- speak while the model is still writing -------------------------------------------------

    def _early_speech_feed(self, batch: str, generation: int) -> None:
        """Hand streamed text to the sentence feeder and start speaking the first complete sentence."""
        if not self.conversation_active:
            return
        state = getattr(self, "_early", None)
        if state is None or state["generation"] != generation:
            if state is not None and state.get("next") is not None:
                state["next"].discard()  # a piece prepared for an answer that was abandoned
            state = {
                "next": None,
                "generation": generation,
                "feeder": SentenceFeeder(),
                "raw": "",
                "queue": [],
                "playing": False,
                "finished": False,
                "started": False,
                # Ollama requests are sent with ``think: false``.  Do not
                # disable streaming speech merely because a capable model has
                # "qwen3" (or another reasoning-family name) in its tag: that
                # made Voxa wait for the complete response before speaking.
                # If a backend nevertheless emits a tagged scratchpad, the
                # runtime guard below still catches it before speech starts.
                "disabled": False,
                "token": None,
                "reply_id": None,
                # vx12 (rhY 2026-12-04): ONE reply, ONE voice at ONE rate, captured here.
                "rate": self.settings.tts_rate,
                "voice": self._reply_voice(),
            }
            self._early = state
        if state["disabled"]:
            return
        state["raw"] += batch
        if looks_like_reasoning(state["raw"]):
            # A scratchpad is streaming: nothing has been spoken yet (or it would not be here), so fall back
            # to speaking the cleaned answer at the end.
            if not state["started"]:
                state["disabled"] = True
            return
        state["queue"].extend(state["feeder"].feed(batch))
        self._early_speech_pump()

    def _early_speech_pump(self) -> None:
        """Play the next piece, or — while one is playing — fetch the one after it so there is no gap."""
        state = getattr(self, "_early", None)
        if state is None:
            return
        live = self._live_client is not None and self.settings.face_mode == "live"
        rate, voice = state["rate"], state["voice"]  # vx12: the pair captured at the reply's start
        if state["playing"]:
            if state.get("next") is None and state["queue"]:
                text = pop_next_speakable(state["queue"])
                if text:
                    state["next"] = self.speech.prepare(text, rate, voice, on_ready=self._live_prepare if live else None)
                    state["next_text"] = text
            return
        item = state.get("next")
        item_text = state.get("next_text") or ""
        state["next"] = None
        state["next_text"] = ""
        text = ""
        if item is None:
            text = pop_next_speakable(state["queue"])
            if not text:
                return
            if live or state["started"]:
                # High needs a complete audio piece so its neural frames can
                # be generated before playback.  Medium and Low may stream the
                # first piece immediately; later pieces are prepared ahead.
                item = self.speech.prepare(text, rate, voice, on_ready=self._live_prepare if live else None)
        state["playing"] = True
        piece = item_text or text
        if piece:
            if not state["started"]:
                # The reply's first piece opens the turn: one continuous render and one turn's
                # words from here (issue #72, task v08).
                self._note_reply_start(piece)
            else:
                self._hearing.piece_spoken(piece)
            self._turn.note_reply(piece)
            self.own_speech.started(piece)
            # Roadmap task 7 (f175): each prepared piece is its own edge-tts word-boundary
            # origin (offsets restart at 0), so the word-timed timeline is anchored per piece.
            self._reply_audible_anchor = time.monotonic()
        else:
            # The evidence restarts per piece: speaker onset is the loudest moment.
            self._hearing.piece_started()
        self._barge_trace("speak-start", path="piece", t=time.monotonic(), conversation=self.conversation_active,
                          muted=bool(self.conversation is not None and self.conversation.muted),
                          level_timer=bool(self._level_source), live=bool(live), text=(piece or "")[:50])
        if not state["started"]:
            state["started"] = True
            if self.conversation is not None:
                self.conversation.mute()
            state["token"] = self.assistant.token()
            self.assistant.reply_started(state["token"])
            state["reply_id"] = self.assistant.current_reply()
            self._set_status("Speaking…", busy=True)
        token, generation = state["token"], state["generation"]
        self._reset_word_timeline()
        self.shell.set_speech_clock(self._lip_clock)
        callbacks = {
            "on_started": lambda: idle(self._for_session(token, self._set_status), "Speaking…", True),
            "on_done": lambda: idle(self._for_session(token, self._early_speech_part_done), generation),
            "on_error": lambda error: idle(self._for_session(token, self._early_speech_part_done), generation),
            "on_words": lambda words: idle(self.shell.set_word_timeline, words),
        }
        if item is not None:
            self.speech.speak_prepared(item, before_play=self._live_activate if live else None, **callbacks)
        else:
            # Medium/Low, first piece: stream it, which starts soonest.
            self.speech.speak(text, rate, voice, **callbacks)
        if state["queue"]:
            # More text is already waiting: start fetching it now, while this piece plays.
            self._early_speech_pump()

    def _early_speech_part_done(self, generation: int) -> bool:
        state = getattr(self, "_early", None)
        if state is None or state["generation"] != generation:
            return False
        state["playing"] = False
        self._barge_trace("speak-end", t=time.monotonic(), queued=len(state["queue"]), next_ready=state.get("next") is not None)
        if state["queue"] or state.get("next") is not None:
            self._early_speech_pump()
        elif state["finished"]:
            self._early = None
            self._on_conversation_speech_done(state["reply_id"])
        # otherwise the model is still writing: the next complete sentence restarts playback
        return False

    def _early_speech_finish(self, spoken: str, generation: int) -> bool:
        """The answer is complete. True when early speech is handling it (the caller must not speak it again)."""
        state = getattr(self, "_early", None)
        if state is None or state["generation"] != generation or not state["started"]:
            self._early = None
            return False
        state["finished"] = True
        state["queue"].extend(state["feeder"].finish(spoken))
        if state["playing"] or state["queue"] or state.get("next") is not None:
            self._early_speech_pump()
        else:
            self._early = None
            self._on_conversation_speech_done(state["reply_id"])
        return True

    def _lip_clock(self) -> float:
        """The audio position the face should show: a little AHEAD of what the player reports, because the
        sound card and the screen each add delay and the lips otherwise trail the voice."""
        played = self.speech.position()
        return played + self.settings.lip_sync_lead_ms / 1000.0 if played > 0.0 else 0.0

    def _reset_word_timeline(self) -> None:
        """Each spoken piece has its own clock starting at zero: forget the previous piece's word times."""
        view = getattr(self.shell, "assistant_view", None)
        renderer = getattr(view, "_photo_renderer", None) if view is not None else None
        reset = getattr(renderer, "reset_word_timeline", None)
        if reset is not None:
            reset()
        self.shell.reset_word_timeline()

    def speak_response(self) -> None:
        text = self._get_text(self.response_view) or self._get_text(self.transcript_view)
        if not text:
            self._toast("There is no text to speak.")
            return
        self._set_status("Starting speech…", busy=True)
        self.shell.set_speech_clock(self._lip_clock)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: idle(self._set_status, "Speaking…", True),
            on_done=lambda: idle(self._set_status, "Ready"),
            on_error=lambda error: idle(self._speech_error, error),
            on_words=lambda words: idle(self.shell.set_word_timeline, words),
        )

    def _speech_error(self, error: str) -> bool:
        self._set_status("Speech playback failed.")
        self._toast(error)
        return False

    def stop_current_work(self) -> None:
        # The OFFLINE kill switch: stops the microphone, wake-word monitoring, dictation,
        # speech and the running request, cancels tasks, and makes late callbacks stale.
        compiz.stop_spin()
        self.assistant.go_offline()
        if self.listening:
            self.stop_recording()
        self._stop_external_dictation()
        getattr(self, "_welcome_cancel", threading.Event()).set()
        self._issue_flow = None
        self._save_flow = None
        self._mail_flow = None
        self._stop_ai_server_async()
        if self._installing:
            self._install_cancel.set()
        self.ask_button.set_sensitive(True)
        self._query.stop_model_loading()
        self._live_reset()
        self._set_status("Stopped.")

    @staticmethod
    def _gtk_theme_prefers_dark() -> bool:
        if host_theme_is_dark():
            return True
        gtk_settings = Gtk.Settings.get_default()
        if gtk_settings is None:
            return False
        if gtk_settings.find_property("gtk-application-prefer-dark-theme") is not None:
            if bool(gtk_settings.get_property("gtk-application-prefer-dark-theme")):
                return True
        if gtk_settings.find_property("gtk-theme-name") is not None:
            theme_name = str(gtk_settings.get_property("gtk-theme-name") or "")
            return "dark" in theme_name.casefold()
        return False

    def _apply_appearance(self) -> None:
        appearance = self.settings.appearance
        if appearance == "dark":
            scheme = Adw.ColorScheme.FORCE_DARK
        elif appearance == "light":
            scheme = Adw.ColorScheme.FORCE_LIGHT
        elif self.style_manager.get_system_supports_color_schemes():
            # A Spaced desktop theme is authoritative for the "system" case: match
            # the desktop like Spaced RGB does, rather than the portal's preference.
            spaced_dark = getattr(self._spaced_palette, "theme_dark", None)
            if spaced_dark is True:
                self.style_manager.set_color_scheme(Adw.ColorScheme.FORCE_DARK)
                return
            if spaced_dark is False:
                self.style_manager.set_color_scheme(Adw.ColorScheme.FORCE_LIGHT)
                return
            # Let libadwaita use the portal's actual system preference.  A
            # preference here can conflict with the host GTK theme inherited
            # by a Flatpak, leaving dark foregrounds on a light surface (or
            # the reverse).
            scheme = Adw.ColorScheme.DEFAULT
        elif self._gtk_theme_prefers_dark():
            scheme = Adw.ColorScheme.PREFER_DARK
        else:
            scheme = Adw.ColorScheme.PREFER_LIGHT
        self.style_manager.set_color_scheme(scheme)




    def do_close_request(self) -> bool:
        self._closing = True
        getattr(self, "_welcome_cancel", threading.Event()).set()
        self._hearing.stop()
        self.shell.close_focus_window()
        self._live_generation = getattr(self, "_live_generation", 0) + 1
        self._release_face_server()
        self.stop_current_work()
        self._stop_gpu_monitor()
        self.audio.stop()
        self.config_store.save(self.settings)
        # Give a voice download in flight a moment to close its network session; a thread killed
        # mid-stream at exit printed "Unclosed client session" and "Task was destroyed".
        deadline = time.monotonic() + 1.0
        for thread in threading.enumerate():
            if thread.name.startswith("natural-speech") and thread is not threading.current_thread():
                thread.join(max(0.0, deadline - time.monotonic()))
        return False
