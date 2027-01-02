from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from voxa.ui.avatars import get_avatar

from .agent.secrets import SecretStore, default_store
from .hardware import parse_device_id

FACE_MODES = ("live", "prerendered", "still")
WEB_SEARCH_MODES = ("auto", "always", "never")
ECHO_MODES = ("dtln", "voxa", "aec3", "webrtc", "off")
# The echo modes whose reference is Voxa's OWN playback (the render timeline, voxa/timeline.py):
# no foreign stream can ever be cancelled by them, because it is not in the reference. "webrtc"
# is the opposite: it listens to the monitor of the whole output sink and cancels everything on
# the speakers - another application's music AND VoxaTest's spoken test voice.
SELF_REFERENCE_ECHO_MODES = ("dtln", "voxa", "aec3")
# The exchanges voxa/agent/exchange.py knows how to talk to (issue #46).
EXCHANGE_NAMES = ("kraken", "coinbase", "bitstamp")
# The big-brain providers of crhy/voxa#137 (task vx01): the local OpenAI-compatible
# server, Anthropic's Claude, and OpenAI's ChatGPT endpoint. vc137 added Google's
# Gemini (its own OpenAI-compatible address) and a company's own endpoint. Anything
# else is today's "local".
BIG_BRAIN_PROVIDERS = ("local", "claude", "openai", "gemini", "custom")
# Opus 5.5's reasoning efforts, sent as output_config.effort.
BIG_BRAIN_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_TTS_RATE = 220
LEGACY_DEFAULT_TTS_RATES = (180, 225, 230, 250)
# vdict9 (crhy/voxa#188, release blocker, owner decision 2026-12-19): every user
# speaks with a local Kokoro voice by default. 0.1.15 removed the online voices altogether;
# a profile that still names one moves to the character that had it.
DEFAULT_TTS_VOICE = "local:maggie"
EDGE_VOICE_CHARACTERS = {
    "en-US-GuyNeural": "jack", "en-US-AriaNeural": "grace", "en-IE-ConnorNeural": "seamus",
    "en-IE-EmilyNeural": "maggie", "en-GB-RyanNeural": "oliver", "en-GB-SoniaNeural": "charlotte",
    "es-MX-JorgeNeural": "juan", "es-MX-DaliaNeural": "valentina", "fr-FR-HenriNeural": "etienne",
    "fr-FR-DeniseNeural": "camille", "de-DE-ConradNeural": "klaus", "de-DE-KatjaNeural": "greta",
    "ja-JP-KeitaNeural": "hiroshi", "ja-JP-NanamiNeural": "sakura", "ar-SA-HamedNeural": "omar",
    "ar-SA-ZariyahNeural": "layla", "en-IN-PrabhatNeural": "arjun", "en-IN-NeerjaNeural": "priya",
    "en-US-ChristopherNeural": "koda", "en-US-JennyNeural": "aiyana", "en-NG-AbeoNeural": "chidi",
    "en-NG-EzinneNeural": "amara",
}


def local_voice_for(voice: str | None) -> str:
    """``voice`` when this computer speaks it ("local:...", "espeak:..."), else the local voice of
    the character that used to have that online voice; Maggie for one nobody had."""
    voice = voice or ""
    if voice.startswith(("local:", "espeak:")):
        return voice
    character = EDGE_VOICE_CHARACTERS.get(voice)
    return f"local:{character}" if character else DEFAULT_TTS_VOICE


def designed_local_voice(character_id: str | None = "") -> str:
    """The designed local voice of a character (vdict9): "local:<id>"; Aoife's is Maggie.

    An unknown or empty character (the Classic badge) speaks with Maggie too.
    """
    avatar = get_avatar(character_id) if character_id else None
    if avatar is None or avatar.id == "aoife":
        return "local:maggie"
    return f"local:{avatar.id}"


def normalize_gpu_choice(value: object) -> str:
    """Keep a graphics card choice to "auto", "cpu" or "gpu:<index>".

    A card index that no longer exists is not repaired here: the choice is
    remembered so a card added later still gets it, and the Preferences row
    shows when the saved card is not present on this machine.
    """
    choice = str(value or "").strip().casefold()
    if choice in {"auto", "cpu"}:
        return choice
    if not choice.startswith("gpu:"):
        return "auto"
    try:
        index = int(choice[4:])
    except ValueError:
        return "auto"
    return f"gpu:{index}" if index >= 0 else "auto"


def gpu_choice_index(choice: str) -> int | None:
    """The card index a choice names; None for "auto" and for "cpu"."""
    choice = normalize_gpu_choice(choice)
    if not choice.startswith("gpu:"):
        return None
    return int(choice[4:])


def normalize_gpu_device(value: object) -> str:
    """Keep a graphics card choice to "auto", "cpu" or "<vendor>:<index>".

    The id is the one ``hardware.GpuDevice.device_id`` gives ("nvidia:1"),
    because an index alone names different cards on the Nvidia and the AMD
    side. Whether the id still names a card that exists is decided where the
    server is launched, not here: hardware changes between launches, and a
    saved card that is missing today should still be used the day it comes
    back. Anything else (a hand-edited or stale config) becomes "auto".
    """
    choice = str(value or "").strip().casefold()
    if choice in {"auto", "cpu"}:
        return choice
    parsed = parse_device_id(choice)
    if parsed is None:
        return "auto"
    return f"{parsed[0]}:{parsed[1]}"


@dataclass(slots=True)
class Settings:
    microphone_id: str = ""
    microphone_name: str = ""
    # Task v11e step 3b: the microphone INPUT gain Voxa set, per microphone_id, so she
    # can hear on a quiet far mic. Each entry is {"volume_percent": int, "user_picked":
    # bool}; user_picked means the user set it by hand and auto-adjust is off for that mic.
    mic_levels: dict = field(default_factory=dict)
    # #72 item 11: "Calibrate hearing" results, keyed "speaker -> microphone" (voxa/hearingcal.py).
    hearing_calibration: dict = field(default_factory=dict)
    whisper_model: str = "base"
    # vdict1 (issue #188): the user picked this Whisper model by hand (Preferences).
    # The GPU auto-upgrade never overrides a choice, only an untouched default: a
    # config without this marker that still holds "base" counts as untouched.
    whisper_user_picked: bool = False
    # The GPU model a past upgrade attempt could not load here (CUDA out-of-memory,
    # or it landed on the processor with a model too heavy for it): recorded so the
    # upgrade is not retried every launch (issue #188).
    whisper_upgrade_failed: str = ""
    # Measured real-time factors (seconds of processing per second of speech) per model on this computer.
    whisper_rtf: dict[str, float] = field(default_factory=dict)
    whisper_benchmarked: bool = False
    # Task vdict0 (#186): the default brain is Spaced 0.8b-facts
    # (smallbrain.DEFAULT_OLLAMA_MODEL); a fresh install thinks with it on Ollama
    # too, created locally by braininstall from the pinned GGUF.
    ollama_model: str = "spaced:0.8b-facts"
    # vdict0: the user picked this Ollama model by hand (the picker or Preferences).
    # The default-brain migration never overrides a choice, only an untouched old
    # default: a config without this marker that still holds "qwen2.5:0.5b" counts
    # as untouched (the whisper_user_picked pattern, vdict1).
    ollama_model_user_picked: bool = False
    ollama_url: str = "http://127.0.0.1:11434"
    # Task vdict11 (#185): the Ollama binary the update flow pinned for the
    # user — choice (b) runs Voxa's own Ollama on its own port, and the pin
    # is what makes the manager start THAT binary after a restart, never the
    # host's PATH program. Empty means no pin: voxa/server.py falls back to
    # installer.ollama_program() (host PATH first). Nothing but the update
    # flow writes this.
    managed_ollama_binary: str = ""
    ai_backend: str = "llamacpp"
    # A profile on Ollama without Voxa's own brain is offered it once.
    own_brain_offered: bool = False
    llamacpp_url: str = "http://127.0.0.1:8781"
    # The GGUF path of the brain this install thinks with; empty while no brain has
    # been picked or downloaded yet (the welcome flow downloads the default brain
    # and fills this in).
    llamacpp_model: str = ""
    # vdict0: the same contract as ollama_model_user_picked - an untouched empty
    # default migrates to the default brain's path, an explicit pick never does.
    llamacpp_model_user_picked: bool = False
    # Which graphics card the local AI runs on (crhy/voxa#9). Three forms:
    #   "auto"   - leave it to the backend, exactly as before this feature;
    #   "cpu"    - "Processor only": no card is used;
    #   "gpu:<index>" - the card with that index in hardware.detect_gpus().
    # Anything else (a hand-edited or stale config) falls back to "auto".
    gpu_choice: str = "auto"
    # Which graphics card Voxa's brain runs on (crhy/voxa#113). Three forms:
    #   "auto"              - leave it to the backend, as before this feature;
    #   "cpu"               - no card is used;
    #   "<vendor>:<index>"  - the card ``hardware.detect_gpu_devices`` names,
    #                           for example "nvidia:1".
    # Empty or unknown values fall back to "auto"; the honest reason for the
    # card actually chosen is worked out at launch and spoken by gpu_status.
    gpu_device: str = "auto"
    strata_url: str = "http://127.0.0.1:8080"
    # An OpenAI-compatible gateway (ChatGPT or a corporate endpoint). The key is
    # never stored here: only the NAME of the environment variable that holds it.
    openai_compatible_url: str = ""
    openai_compatible_model: str = ""
    openai_compatible_key_env: str = "VOXA_OPENAI_API_KEY"
    # The big brain of crhy/voxa#116: an OpenAI-compatible server the small brain hands hard or
    # detailed turns to (Strata on this machine, http://127.0.0.1:8080/v1). The URL is the API
    # base, so it ends in /v1; an empty model means "whichever model the server's /models lists
    # first". No key is stored or asked for: a local endpoint needs none. Speed is the point
    # (#69), so big_brain_first_token_s is the wait before the small brain takes the turn back.
    big_brain_enabled: bool = False
    big_brain_url: str = "http://127.0.0.1:8080/v1"
    big_brain_model: str = ""
    big_brain_first_token_s: float = 2.5
    # vb06 (rhY 2026-12-02, "we want thinking on for the big brain"): the big brain thinks by
    # default. Its reasoning deltas keep the stream alive but are never spoken; the wait for
    # its first CONTENT delta is capped by big_brain_max_think_s, past which the small brain
    # answers. Turning thinking off sends chat_template_kwargs enable_thinking false plus
    # reasoning_effort "none", exactly as the llama.cpp/Strata small-brain client does.
    big_brain_thinking: bool = True
    big_brain_max_think_s: float = 45.0
    # crhy/voxa#137 (task vx01): which big brain answers. "local" is today's behaviour
    # and stays the default: the OpenAI-compatible server on big_brain_url, no key.
    # "openai" is https://api.openai.com/v1 with model big_brain_openai_model, and
    # "claude" is Anthropic's API with model big_brain_claude_model and reasoning
    # effort big_brain_claude_effort. Neither key is ever stored here: they live in
    # the system keyring under "openai api key" and "anthropic api key"
    # (voxa/agent/secrets.py), pasted into Settings and only ever reported back as
    # "key saved".
    big_brain_provider: str = "local"
    big_brain_openai_url: str = "https://api.openai.com/v1"
    big_brain_openai_model: str = "gpt-5"
    # vc137 (crhy/voxa#137): Google's Gemini speaks OpenAI's language at its own
    # address (https://ai.google.dev/gemini-api/docs/openai), so the same connector
    # reaches it with a key from the keyring under "google gemini api key". The model
    # is today's strongest reasoning model, gemini-4-carbon
    # (https://ai.google.dev/gemini-api/docs/models). "custom" is a company's own
    # OpenAI-compatible endpoint: an address and a key ("company ai api key"), no
    # defaults to guess at.
    big_brain_gemini_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    big_brain_gemini_model: str = "gemini-4-carbon"
    big_brain_custom_url: str = ""
    big_brain_custom_model: str = ""
    big_brain_claude_model: str = "claude-opus-5-5"
    # low|medium|high|xhigh|max; Opus 5.5 thinks adaptively, so effort is the only
    # knob sent (no temperature, no top_p, no thinking parameter).
    big_brain_claude_effort: str = "medium"
    # A cloud big brain pays per token and starts far slower than a loopback server:
    # its first-delta liveness window is big_brain_cloud_first_token_s (the local one
    # stays big_brain_first_token_s), its /models probe waits 3 s instead of 0.3 and
    # is trusted for 60 s instead of 30. The 0.8 s bridge line, the 8 s status line
    # and the big_brain_max_think_s cap are the same for every provider.
    big_brain_cloud_first_token_s: float = 20.0
    # vb04's background review would send every small-brain answer to a paid API.
    # Off by default; the settings label says what turning it on costs.
    big_brain_review_cloud: bool = False
    # Issue #117 (task vd02b): models fetched over the BitTorrent swarm are seeded
    # back while Voxa runs, at an upload cap. Never on a metered connection.
    p2p_seed: bool = True
    p2p_upload_kbps: int = 2048
    language: str = "en"
    character_id: str = ""
    face_mode: str = "prerendered"
    # Location override set by saying "I'm in X"; empty means detect it from the web.
    home_location: str = ""
    # The place worked out from the network for the local weather and news, and the
    # day it was worked out; re-detected once the day has passed. (#101)
    location_detected: str = ""
    location_detected_on: str = ""
    # Subtract the computer's own sound (Voxa's voice, music) from the microphone.
    echo_cancel: bool = True
    # How to remove the computer's own sound: "dtln" = the DTLN-aec neural echo stage (Hearing 2 h04;
    # the strongest measured candidate - 24.41 dB echo removal for 7.86 dB of user damage; falls back
    # to "voxa" when onnxruntime or the shipped weights are missing), "voxa" = Voxa's own canceller
    # (listens to the output's monitor; adds no device and never changes the audio output), "aec3" =
    # WebRTC AEC3 running in this process against Voxa's own render (roadmap task 2; falls back to
    # "voxa" without the pywebrtc-audio binding), "webrtc" = the WebRTC echo canceller inside the
    # GStreamer capture pipeline (experimental), "off" = none.
    # ``echo_cancel`` is a deprecated alias: False maps to "off".
    echo_mode: str = "aec3"  # removes music and video sound before she listens; off when unavailable
    # True once the user has chosen an echo mode by hand (voxa/window.py). A 0.1.8 profile stored
    # ``echo_mode: "webrtc"`` (then the default); in 0.1.9 the default is "dtln", so a profile that
    # never picked one migrates webrtc -> dtln, but a profile that explicitly chose webrtc is left
    # alone. The marker is what tells the two apart.
    echo_mode_user_picked: bool = False
    # #72 item 6: the moment she hears her name, other apps' playback drops to 30 % of its own
    # volume until she has answered (voxa/musicduck.py). Never the system volume, never her own sound.
    duck_music_on_wake: bool = True
    # Milliseconds the lips run ahead of the reported audio position (compensates sound-card and display delay).
    lip_sync_lead_ms: int = 160
    tts_rate: int = DEFAULT_TTS_RATE
    # vdict9 (#188): the release default is a local Kokoro voice, never a Microsoft one.
    tts_voice: str = DEFAULT_TTS_VOICE
    # vdict9 (#188, like vdict1's whisper_user_picked): True once the user picked a
    # voice by hand (Preferences or the character picker). Only an untouched profile
    # migrates off the shipped Edge defaults; an explicit choice is never overridden.
    tts_voice_user_picked: bool = False
    appearance: str = "system"
    auto_speak: bool = True
    # vx21: when his fact base has notes that answer a question, Voxa reads them
    # out as his own notes ("Your notes say: ...") before the model answers.
    read_notes_aloud: bool = True
    web_search: str = "auto"
    silence_ms: int = 700
    voice_threshold: int = 450
    # Use the streaming voice detector (Silero VAD) to find pauses instead of the
    # loudness rule; falls back to the rule when the detector is unavailable.
    voice_detector: bool = True
    # The longest single request Voxa will listen to. 6 s (the old default) cut people off mid-sentence.
    max_segment_seconds: float = 20.0
    wake_word: str = "voxa"
    early_silence_ms: int = 300
    early_final_pass: bool = False
    # Roadmap task 9: the Smart Turn v3.1 endpoint model. Empty uses the
    # packaged weights (flatpak / bench data root), "off" disables the probe,
    # anything else is a path to the ONNX file.
    smart_turn_model: str = ""
    # "patience", like Siri's Pause Time: how long Voxa waits at a pause before
    # it takes the floor. default / longer / longest.
    endpoint_patience: str = "default"
    suggestions_enabled: bool = True
    followup_seconds: float = 10.0
    dictation_hints_given: int = 0
    welcomed: bool = False
    # Until this moment (Unix time) what she hears may be kept for troubleshooting; see voxa/speechtrace.py.
    trace_speech_until: float = 0.0
    github_owner: str = ""
    youtube_channel: str = ""
    contacts: dict[str, str] = field(default_factory=dict)
    # The personal profile: plain facts, said out loud and read back. Anything secret
    # (a password, a code) belongs in the system keyring, never in this file.
    name: str = ""
    home_address: str = ""
    phone_number: str = ""
    # crhy/voxa#116 §6: log every turn (request kind, which brain answered, time to
    # the first spoken word, escalation decision, review verdict, corrections and
    # barge-ins) so real use can be measured. Local only, nothing leaves this machine;
    # "show my turn log" views it and "clear my turn log" deletes it.
    turn_log: bool = False
    home_assistant_url: str = ""
    # The long-lived access token: kept in the system keyring under
    # "home_assistant_token" (voxa/agent/secrets.py), never written to this
    # file (issue #176).
    home_assistant_token: str = ""
    # crhy/voxa#55: a plain .ics calendar URL the calendar_sync tool pulls events from
    # (HTTP(S) GET, stdlib urllib). Empty means sync is not set up: Voxa says how to set it
    # and does nothing. A URL may carry user:password credentials, so it is never spoken
    # or logged in full.
    calendar_sync_url: str = ""
    # The user's own IMAP account, read hands-free by voxa/agent/mailread.py (#56).
    # ``mail_password`` is that account's own password: kept in the system keyring
    # under "mail_password", never written to this file (issue #176). Backups that
    # still carry it are redacted by ``SECRET_KEY_BASES`` in voxa/backup.py
    # ("password"). An empty triple means "mail is not set up": Voxa says so
    # and does not connect anywhere.
    mail_host: str = ""
    mail_user: str = ""
    mail_password: str = ""
    # Bitcoin exchange for issue #46 (issue #46's read-only slice: price, balance,
    # recent orders). The key must be restricted to trading with withdrawals
    # disabled - see voxa/agent/exchange.py. ``exchange_key`` and ``exchange_secret``
    # are kept in the system keyring ("exchange key", "exchange secret"), never
    # written to this file (issue #176); older backups are redacted by
    # backup.py SECRET_KEY_BASES ("secret" / "exchange_key").
    exchange_name: str = ""
    exchange_key: str = ""
    exchange_secret: str = ""

    def normalized(self) -> Settings:
        self.tts_rate = max(80, min(350, int(self.tts_rate)))
        if self.appearance not in {"system", "light", "dark"}:
            self.appearance = "system"
        self.tts_voice = (self.tts_voice or DEFAULT_TTS_VOICE).strip()
        self.silence_ms = max(300, min(4000, int(self.silence_ms)))
        self.early_silence_ms = max(150, min(800, int(self.early_silence_ms)))
        self.voice_threshold = max(50, min(5000, int(self.voice_threshold)))
        if float(self.max_segment_seconds) == 6.0:
            self.max_segment_seconds = 20.0  # the old default, saved in existing profiles
        self.max_segment_seconds = max(2.0, min(30.0, float(self.max_segment_seconds)))
        self.followup_seconds = max(0.0, min(20.0, float(self.followup_seconds)))
        self.ollama_url = self.ollama_url.rstrip("/") or "http://127.0.0.1:11434"
        self.llamacpp_url = self.llamacpp_url.rstrip("/") or "http://127.0.0.1:8781"
        self.strata_url = self.strata_url.rstrip("/") or "http://127.0.0.1:8080"
        self.openai_compatible_url = self.openai_compatible_url.rstrip("/")
        self.openai_compatible_model = self.openai_compatible_model.strip()
        self.openai_compatible_key_env = (self.openai_compatible_key_env or "VOXA_OPENAI_API_KEY").strip()
        self.big_brain_url = self.big_brain_url.strip().rstrip("/")
        self.big_brain_model = self.big_brain_model.strip()
        self.big_brain_first_token_s = max(0.3, min(30.0, float(self.big_brain_first_token_s)))
        self.big_brain_max_think_s = max(2.0, min(600.0, float(self.big_brain_max_think_s)))
        if self.big_brain_provider not in BIG_BRAIN_PROVIDERS:
            self.big_brain_provider = "local"
        self.big_brain_openai_url = self.big_brain_openai_url.strip().rstrip("/") or "https://api.openai.com/v1"
        self.big_brain_openai_model = self.big_brain_openai_model.strip() or "gpt-5"
        self.big_brain_gemini_url = (
            self.big_brain_gemini_url.strip().rstrip("/") or "https://generativelanguage.googleapis.com/v1beta/openai"
        )
        self.big_brain_gemini_model = self.big_brain_gemini_model.strip() or "gemini-4-carbon"
        self.big_brain_custom_url = self.big_brain_custom_url.strip().rstrip("/")
        self.big_brain_custom_model = self.big_brain_custom_model.strip()
        self.big_brain_claude_model = self.big_brain_claude_model.strip() or "claude-opus-5-5"
        if self.big_brain_claude_effort.strip().casefold() not in BIG_BRAIN_CLAUDE_EFFORTS:
            self.big_brain_claude_effort = "medium"
        else:
            self.big_brain_claude_effort = self.big_brain_claude_effort.strip().casefold()
        self.big_brain_cloud_first_token_s = max(3.0, min(120.0, float(self.big_brain_cloud_first_token_s)))
        if self.ai_backend not in {"llamacpp", "ollama", "strata", "openai"}:
            self.ai_backend = "ollama"
        self.gpu_choice = normalize_gpu_choice(self.gpu_choice)
        self.gpu_device = normalize_gpu_device(self.gpu_device)
        self.language = (self.language or "en").strip()[:16]
        self.wake_word = (self.wake_word or "voxa").strip()[:32] or "voxa"
        self.character_id = (self.character_id or "").strip().lower()
        if self.character_id and get_avatar(self.character_id) is None:
            self.character_id = ""
        if self.face_mode not in FACE_MODES:
            self.face_mode = "prerendered"
        if self.web_search not in WEB_SEARCH_MODES:
            self.web_search = "auto"
        self.exchange_name = (self.exchange_name or "").strip().casefold()
        if self.exchange_name not in EXCHANGE_NAMES:
            self.exchange_name = ""
        self.exchange_key = (self.exchange_key or "").strip()
        self.exchange_secret = (self.exchange_secret or "").strip()

        # Calibrate hearing (#72 item 11): keep only well-formed entries, dropping a bad one, never the map.
        if isinstance(self.hearing_calibration, dict):
            self.hearing_calibration = {
                str(pair)[:300]: entry
                for pair, entry in self.hearing_calibration.items()
                if isinstance(entry, dict) and entry.get("best_mode") in ECHO_MODES
            }
        else:
            self.hearing_calibration = {}
        # Per-microphone input gain (task v11e): keep only well-formed entries; a
        # hand-edited or stale value for one microphone is dropped, never the whole map.
        clean_levels: dict[str, dict] = {}
        if isinstance(self.mic_levels, dict):
            for mic_id, entry in self.mic_levels.items():
                if not isinstance(mic_id, str) or not mic_id or not isinstance(entry, dict):
                    continue
                try:
                    pct = max(0, min(150, int(entry.get("volume_percent", 0))))
                except (TypeError, ValueError):
                    continue
                clean_entry = {"volume_percent": pct,
                               "user_picked": bool(entry.get("user_picked"))}
                # The level "Set level for me" came from (#192), so undo survives a restart.
                if "undo_percent" in entry:
                    try:
                        clean_entry["undo_percent"] = max(0, min(150, int(entry["undo_percent"])))
                    except (TypeError, ValueError):
                        pass
                clean_levels[mic_id] = clean_entry
        self.mic_levels = clean_levels

        if self.echo_mode not in ECHO_MODES:
            self.echo_mode = "voxa"
        if not self.echo_cancel:
            self.echo_mode = "off"
        # Profile lines are short spoken facts; collapse the spaces dictation left behind.
        self.name = " ".join(self.name.split())[:200]
        self.home_address = " ".join(self.home_address.split())[:200]
        self.phone_number = " ".join(self.phone_number.split())[:200]
        return self


# The Settings fields that hold credentials (issue #176). They never appear in
# config.json: ConfigStore keeps them in the system keyring (voxa/agent/secrets.py)
# under exactly these names and refills them into memory on load, so every
# consumer keeps reading ``settings.<field>`` as before.
SECRET_FIELDS = ("home_assistant_token", "mail_password", "exchange_key", "exchange_secret")


class ConfigStore:
    """Small JSON settings store using the XDG configuration directory.

    The credential fields (SECRET_FIELDS) are the one exception to "settings live
    in this file": they are kept in the system keyring and only ever exist in
    memory here. A config.json still carrying them in plaintext (written before
    issue #176) is migrated to the keyring on the first load.
    """

    def __init__(self, path: Path | None = None, secrets: SecretStore | None = None) -> None:
        if path is None:
            base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
            path = base / "voxa" / "config.json"
        self.path = path
        self.legacy_path = Path.home() / ".voice_config.json"
        self.secrets = secrets if secrets is not None else default_store()

    def load(self, *, migrate: bool = True) -> Settings:
        if migrate:
            self._migrate_legacy_file()
            self._migrate_legacy_config_dir()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return Settings()
        if not isinstance(payload, dict):
            return Settings()
        if migrate:
            payload = self._migrate_secret_fields(payload)

        accepted = {field.name for field in fields(Settings)}
        clean: dict[str, Any] = {key: value for key, value in payload.items() if key in accepted}

        # Compatibility with the pre-0.4 configuration keys.
        if "selected_model" in payload and "ollama_model" not in clean:
            clean["ollama_model"] = payload["selected_model"]
        if "avatar" in payload and "character_id" not in clean:
            clean["character_id"] = payload["avatar"]
        if "microphone_name" in payload:
            clean["microphone_name"] = payload["microphone_name"]
        # Configs written before the llama.cpp backend existed have no
        # ``ai_backend`` key; those users stay on Ollama, today's behaviour.
        if "ai_backend" not in clean:
            clean["ai_backend"] = "ollama"
        # 0.1.8 shipped "webrtc" as the echo_mode default; 0.1.9 ships "dtln" (Hearing 2 h04, the
        # DTLN-aec neural stage). A profile that never picked an echo mode by hand (no
        # ``echo_mode_user_picked`` marker) and still carries the old default moves to "dtln". A
        # profile that explicitly chose "webrtc" carries the marker and is left untouched.
        if "echo_mode_user_picked" not in payload and payload.get("echo_mode") == "webrtc":
            clean["echo_mode"] = "dtln"
        # 0.1.15 (#72, 2026-12-31): AEC3 with WebRTC's double-talk tuning is the default (the
        # bench: double-talk penalty 43.5 vs DTLN's 142.7 on smoke). A profile that never picked
        # an echo mode by hand and carries the old default moves; a hand-picked mode stays.
        if not payload.get("echo_mode_user_picked") and clean.get("echo_mode", payload.get("echo_mode")) == "dtln":
            clean["echo_mode"] = "aec3"
        # The online voices are gone (0.1.15). A profile that never picked its voice by hand
        # moves to its character's own voice; a picked one to the character that had that voice.
        saved_voice = payload.get("tts_voice")
        if isinstance(saved_voice, str) and saved_voice.endswith("Neural"):
            clean["tts_voice"] = (local_voice_for(saved_voice) if "tts_voice_user_picked" in payload
                                  else designed_local_voice(clean.get("character_id")))
        # Profiles from before early endpointing persisted 900 ms, which was
        # then the default. Keeping that legacy value adds a perceptible pause
        # after every request. The absence of ``early_silence_ms`` identifies
        # those profiles; a current profile that explicitly chooses 900 ms is
        # left alone.
        if "early_silence_ms" not in payload and payload.get("silence_ms") == 900:
            clean["silence_ms"] = Settings().silence_ms
        # Move profiles still carrying a previously shipped default to today's
        # conversational pace; other custom rates remain untouched.
        if not payload.get("shared_tts_rate") and payload.get("tts_rate") in LEGACY_DEFAULT_TTS_RATES:
            clean["tts_rate"] = DEFAULT_TTS_RATE
        # Task vdict0 (#186): the default brain is Spaced 0.8b. A profile that
        # never picked a model by hand (no ``*_user_picked`` marker, the
        # whisper_untouched contract of vdict1) and still carries the old default
        # moves to the new one; an explicit pick stays.
        if not payload.get("ollama_model_user_picked") and clean.get("ollama_model") == "qwen2.5:0.5b":
            clean["ollama_model"] = Settings().ollama_model
        if not payload.get("llamacpp_model_user_picked") and not clean.get("llamacpp_model"):
            # The llama.cpp brain is a file on disk: the untouched default points
            # at the default brain's pinned GGUF, which the welcome flow fetches.
            from . import smallbrain  # smallbrain -> engine -> config: the cycle is only safe at call time

            clean["llamacpp_model"] = str(smallbrain.path_for(smallbrain.DEFAULT_BRAIN))

        # Apply fields one at a time so a single invalid value (e.g.
        # "tts_rate": "fast") only resets that field to its default instead
        # of discarding every saved setting.
        settings = Settings()
        for name, value in clean.items():
            try:
                candidate = Settings(**asdict(settings))
                setattr(candidate, name, value)
                settings = candidate.normalized()
            except (TypeError, ValueError, AttributeError):
                continue
        # The credential fields live in the keyring now (issue #176): refill
        # them into memory so every consumer keeps reading settings as before.
        for field_name in SECRET_FIELDS:
            value = self.secrets.lookup(field_name)
            if value:
                setattr(settings, field_name, value)
        return settings

    def save(self, settings: Settings) -> None:
        settings.normalized()
        payload = asdict(settings)
        payload["shared_tts_rate"] = True  # Never migrate an explicitly saved rate again.
        # The credential fields go to the keyring, never into the file
        # (issue #176). A machine with no keyring refuses and keeps nothing
        # anywhere - the same refusal voxa/agent/secrets.py makes, with no
        # plaintext fallback on disk. Forgetting one is the save_secret/
        # forget_secret voice tools' job, not a side effect of every save.
        for field_name in SECRET_FIELDS:
            value = str(payload.pop(field_name, "") or "").strip()
            if value:
                self.secrets.store(field_name, value)
        # Issue #178: keys this build does not know are carried over from the
        # file on disk, so an older build never silently strips a newer
        # config's settings on the next save.
        payload.update(self._unknown_fields_from_disk())
        self._write_config_file(payload)

    def _unknown_fields_from_disk(self) -> dict[str, Any]:
        """The config-file keys this build does not know, kept verbatim.

        A config written by a newer Voxa can hold settings this build has no
        field for. Dropping them on save would destroy them; they are read
        back from the file being replaced and written out again unchanged.
        """
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(existing, dict):
            return {}
        accepted = {field.name for field in fields(Settings)}
        return {key: value for key, value in existing.items() if key not in accepted}

    def _write_config_file(self, payload: dict[str, Any]) -> None:
        """Write the settings JSON atomically, owner-only (issue #176).

        The mode is set on the temporary file before the rename, so the config
        file is never world-readable - not even between the write and the
        rename.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.chmod(temp_path, 0o600)
        temp_path.replace(self.path)

    def _migrate_secret_fields(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One-time migration of the plaintext credential fields (issue #176).

        A config.json written before this change carries the four credentials in
        the clear. They move to the keyring and are stripped from the file: no
        plaintext copy is left behind. A value that is only the backup's
        redaction marker (restored from an archive) is not a secret and is not
        kept. With no keyring helper on the machine nothing is persisted - the
        values are refused, exactly like voxa/agent/secrets.py.
        """
        found = {name: payload.pop(name) for name in SECRET_FIELDS if name in payload}
        if not found:
            return payload
        from .backup import REDACTED_MARKER  # noqa: PLC0415 - backup imports this module's graph

        for field_name, value in found.items():
            if isinstance(value, str) and value.strip() and value.strip() != REDACTED_MARKER:
                self.secrets.store(field_name, value.strip())
        try:
            self._write_config_file(payload)
        except OSError:
            # The rewrite is best-effort: the secrets are already out of the
            # payload and the next load tries the migration again.
            pass
        return payload

    def _migrate_legacy_file(self) -> None:
        if self.path.exists() or not self.legacy_path.exists():
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.legacy_path, self.path)
            os.chmod(self.path, 0o600)
        except OSError:
            # Migration is best-effort; load() will fall back to defaults.
            return

    def _migrate_legacy_config_dir(self) -> None:
        """Move settings from the pre-0.6 ``.config/voice2text-ai`` directory."""
        if self.path.exists() or self.path.parent.name != "voxa":
            return
        old_path = self.path.parent.parent / "voice2text-ai" / "config.json"
        if not old_path.exists() or old_path == self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_path, self.path)
            os.chmod(self.path, 0o600)
        except OSError:
            # Migration is best-effort; load() will fall back to defaults.
            return
