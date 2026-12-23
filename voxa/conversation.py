from __future__ import annotations

import contextlib
import hashlib
import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from difflib import SequenceMatcher

from . import spellings
from .agent.intents import is_start_dictation, route
from .capture import CaptureRing, Frame
from .dictation import AUDIO_QUEUE_CHUNKS, DICTATION_CHUNK_SECONDS, TRAILING_PAD_SECONDS, segment_stream
from .endpoint import (
    EndpointPolicy,
    SmartTurn,
    arbitrate_endpoint,
    ends_dangling,
    followup_needs_wake,
    is_complete,
    is_followup,
    smart_turn_model_path,
)
from .pausewords import is_pause_mishearing, is_pause_request
from .transcription import WhisperService, dictation_prompt
from .vocabulary import build_hint, refresh_app_names

# Issue #148 (vrel22): the pause pass is a HEAD START, not a requirement (issue #69). The
# turn waits for it only so the head start is not wasted; on a machine that is already
# behind, that wait used to be unbounded and could hold the worker well past the point the
# reply was due. The wait is now bounded: if the pass has not landed shortly after the turn
# ended, the head start is lost anyway, so the turn moves on to the final pass. Generous
# enough that a normal pass (which had the whole pause window to run) is still reused.
PAUSE_PASS_WAIT_SECONDS = 2.0

# A polite opener before the wake word ("hey", "ok", "okay") still addresses her, and the
# wake word itself may contain one ("hey voice assistant"): both count as an address.
_OPENER_PREFIX = re.compile(r"^(?:okay|ok|hey)\b[\s,]*", re.IGNORECASE)


def _trace_dictation_final(seconds: float) -> None:
    """One ``dictation-final`` line in barge.log per dictated segment (task vdict2,
    issue #188 step 3): the final pass's own wall time. The field report measured it
    at 1.4-8.5 s while the live partial passes shared the Whisper lock; the line is
    timings only, never the words. Never raises: tracing is no reason for dictation
    to fail."""
    try:
        from .agent.actionlog import default_path

        path = default_path().with_name("barge.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} dictation-final ms={int(seconds * 1000)}\n")
    except Exception:  # noqa: BLE001 - tracing must never disturb dictation
        logging.debug("dictation-final trace failed", exc_info=True)


def strip_wake_word(text: str, wake_word: str) -> str | None:
    """Return the text after the wake word, or ``None`` when it does not address her.

    The utterance must START with the wake word (after an optional polite opener like
    "hey" or "okay"): a mid-sentence mention ("…a lot of work on Voxa.") is never an
    address. The request is what follows. When a later sentence starts with the wake word
    again, the request is that one: "Voxa can do so many things. Voxa, list them." The remainder has leading punctuation trimmed; a bare wake word
    gives "". Close misspellings at the start are matched fuzzily as before.
    """
    wake = wake_word.casefold().strip()
    if not wake:
        return None
    name = rf"(?:(?:okay|ok|hey)\b[\s,]*)?{re.escape(wake)}"
    start = re.match(rf"\s*{name}", text, re.IGNORECASE)
    if start is None:
        return _fuzzy_strip(text, wake)
    request = text[start.end():]
    # A later sentence that starts with her name begins the request anew, and so does her name said twice.
    # Anywhere else it is part of the request: "search for Voxa reviews", "restart my computer" (#214).
    for later in list(re.finditer(rf"[.!?]\s+{name}(?!\w)", request, re.IGNORECASE))[-1:]:
        request = request[later.end():]
    while again := re.match(rf"[\s,.!?]*{name}(?=\s*(?:[,.!?]|$))", request, re.IGNORECASE):
        request = request[again.end():]
    return request.strip(" ,.!?—-\t\n")


def _fuzzy_strip(text: str, wake: str) -> str | None:
    """Match a wake word the tiny Whisper model spelled slightly differently.

    Only the start of the utterance is checked (wake words come first), and a
    word or word pair must be very close to the wake word, so ordinary speech
    is not mistaken for it.
    """
    words = list(re.finditer(r"[\w']+", text))
    for count in (1, 2):
        window = words[:count]
        if len(window) < count:
            continue
        candidate = "".join(m.group().casefold() for m in window)
        if len(candidate) < 3:
            continue
        matched = SequenceMatcher(None, candidate, wake).ratio() >= 0.65
        if not matched and candidate[0] in _SOFT_ONSETS and wake[0] in _SOFT_ONSETS:
            # Said in one breath with the command, the first consonant is what Whisper gets wrong
            # ("Box open Pluma", "Laksa, what's the weather" for "Voxa"). Soft first consonants are
            # treated as the same sound, and "ks"/"cks" as "x".
            sounded = _sound(wake[0] + candidate[1:])
            matched = SequenceMatcher(None, sounded, _sound(wake)).ratio() >= 0.65
        if matched:
            end = window[-1].end()
            trailing = words[count] if len(words) > count else None
            if (
                trailing is not None
                and trailing.group().casefold() in ("a", "ah", "uh")
                and wake.endswith("a")
                and not candidate.endswith("a")
            ):
                end = trailing.end()  # "Locks a open …": the wake word's last syllable written apart
            return text[end:].strip(" ,.!?—-\t\n")
    # Issue #72, task v11e: the tiny model also mis-hears "Voxa" as "Vatza", "Bazaar",
    # "Voxo", "Boxa" or "Fox a" - shapes the SequenceMatcher above misses. This narrow
    # phonetic pass only ever looks at the START of the utterance and never wakes on an
    # ordinary word that merely rhymes; it is the loose matcher's only extension.
    return _phonetic_strip(text, wake)


_SOFT_ONSETS = frozenset("bvflwp")


def _sound(word: str) -> str:
    return re.sub(r"cks|ks|cs", "x", word)


# Ordinary words that merely rhyme with the default wake word: a start-of-sentence
# "box"/"fox"/"voice" never addresses her. None of them is a wake word a character uses.
_WAKE_BLOCK_WORDS = frozenset({"box", "fox", "pox", "voxel", "voice", "forget", "we"})


def _wake_sound(word: str) -> str:
    """Reduce a word to the rough sound a tiny ASR model confuses for the wake word.

    Vowels collapse (the model keeps that one is there, not which), every hard or
    sibilant cluster ("x"/"ks"/"z"/"c"/"ck"/"tz") becomes one "s", the labial/
    fricative/liquid onsets v-b-f-w-l blur, and a trailing r/l is dropped, so "Voxa",
    "Boxa", "Voxo", "Vatza" and "Bazaar" collapse to the same key and "Vox"/"Fox" to
    the same key without the final vowel.
    """
    w = re.sub(r"[^a-z]", "", word.casefold())
    w = re.sub(r"[aeiou]+", "a", w)
    w = w.replace("x", "ks")
    w = re.sub(r"ck|cs|cz|ks|kz|tz|ds|z|s|j|g|c|k", "s", w)
    if w and w[0] in "vbfwl":
        w = "v" + w[1:]
    return re.sub(r"[rl]$", "", w)


def _phonetic_strip(text: str, wake: str) -> str | None:
    """A start-of-utterance phonetic near-miss of the wake word, or None.

    Exact collapse only (never a similarity ratio, which let "forget"/"voice" slip
    through), at the START only, and never on an ordinary word that merely rhymes.
    """
    wake_key = _wake_sound(wake)
    wake_open = re.sub(r"a$", "", wake_key)  # the wake word without its final schwa
    if not wake_key:
        return None
    matches = list(re.finditer(r"[\w']+", text))
    if not matches:
        return None
    first = matches[0].group().casefold()
    if len(first) < 3 or first in _WAKE_BLOCK_WORDS:
        return None
    first_key = _wake_sound(first)
    if first_key != wake_key and first_key != wake_open:
        return None
    # "Fox a" / "Vox a": the wake word's final syllable heard apart from it.
    if first_key == wake_open and wake.casefold().endswith("a") and len(matches) > 1 \
            and matches[1].group().casefold() in ("a", "ah", "uh"):
        return text[matches[1].end():].strip(" ,.!?—-\t\n")
    return text[matches[0].end():].strip(" ,.!?—-\t\n")


# Utterances that end a conversation turn, matched exactly (whitespace and
# punctuation normalized) so a normal question can never be mistaken for one.
# "cancel" abandons the current question and returns to listening for the
# wake word; "goodbye" ends conversation mode altogether.
_CANCEL_PHRASES = frozenset(
    {
        "cancel",
        "cancelled",
        "never mind",
        "nevermind",
        "forget it",
    }
)
_STOP_PHRASES = frozenset({"stop", "stop talking", "stop it", "stop dictation", "stop listening"})
_GOODBYE_PHRASES = frozenset(
    {
        "go offline",
        "go off line",
        "offline",
        "turn off",
        "shut down",
        "go to sleep",
        "goodbye",
        "bye",
        "goodbye for now",
        "see you",
        "see ya",
        "that's all",
        "thats all",
        "done",
    }
)

_POLITE_OFFLINE_PHRASES = frozenset(
    {
        "can you go offline",
        "could you go offline",
        "would you go offline",
        "will you go offline",
        "go offline now",
        "turn yourself off",
        "shut yourself down",
    }
)


def _text_digest(text: str) -> str:
    """A short, non-revealing fingerprint of a transcript for the debug log (issue #183).

    The debug log used to carry the user's own words; it now carries only the character count and
    the first bytes of the text's sha256, enough to correlate a line across runs without putting
    what was said on disk.
    """
    return f"{len(text)} chars, sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}"


def detect_exit_phrase(text: str, wake_word: str = "") -> str | None:
    """Return "cancel", "stop" or "goodbye" if the utterance ends the conversation.

    A leading configured wake word is ignored, because the natural one-breath
    command is "Voxa, go offline". Comparison remains exact after that and
    after punctuation/politeness normalization, so a sentence which merely
    mentions going offline cannot trip the kill switch.
    """
    if wake_word:
        addressed = re.sub(r"^\s*(?:hey|ok|okay)\b[\s,]*", "", text, flags=re.IGNORECASE)
        remainder = strip_wake_word(addressed, wake_word)
        if remainder is not None:
            text = remainder
    normalized = " ".join(re.sub(r"[^a-z0-9'\s]", " ", text.casefold()).split())
    if normalized.startswith("please "):
        normalized = normalized.removeprefix("please ")
    if normalized in _GOODBYE_PHRASES or normalized in _POLITE_OFFLINE_PHRASES:
        return "goodbye"
    if normalized in _STOP_PHRASES:
        return "stop"
    if normalized in _CANCEL_PHRASES:
        return "cancel"
    return None


def detect_addressed_exit_phrase(text: str, wake_word: str) -> str | None:
    """Detect an exit command only when the utterance explicitly addresses Voxa.

    This stricter form is used while Voxa is speaking. Requiring her wake word
    prevents an echoed fragment of her own reply from accidentally taking the
    assistant offline, while still making "Voxa, go offline" a kill switch.
    """
    addressed = re.sub(r"^\s*(?:hey|ok|okay)\b[\s,]*", "", text, flags=re.IGNORECASE)
    remainder = strip_wake_word(addressed, wake_word)
    if remainder is None:
        return None
    return detect_exit_phrase(remainder)


# --------------------------------------------------------------------------- task vfix3
# rhY (2026-12-11): she must hear nothing unless her name is spoken, AND answer when it is.
# Whisper writes "Voxa" as "Vloksa", "Voxel", "Vox a", "Fox" and "Box" - but the same sounds
# occur in ordinary narration ("Fox News said...", "Voxel art is fun.", "Box the leftovers
# before the party."). A near-name only counts when what follows reads as a request: a
# question to her, a known command phrase, or an imperative. A statement or a noun phrase is
# narration and never wakes her. The exact name always counts: it was spoken.

# Words that open a question to her: an interrogative or an auxiliary.
_QUESTION_STARTS = frozenset(
    {
        "who", "what", "when", "where", "why", "how",
        "is", "are", "was", "were", "am",
        "can", "could", "do", "does", "did",
        "will", "would", "shall", "should", "may", "might",
        "has", "have", "had",
    }
)
# A finite verb right after the first word makes the utterance a statement, not a request
# ("art is fun", "News said the box is here").
_FINITE_VERBS = frozenset(
    {
        "is", "are", "was", "were", "am",
        "has", "have", "had",
        "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might",
    }
)
# Irregular past tenses that are never an imperative ("News said...", "Fox went home").
# Words whose base and past are alike ("set", "put", "read", "cut") stay out: they are valid
# commands.
_PAST_TENSES = frozenset(
    {
        "said", "went", "made", "gave", "took", "came", "saw", "told", "kept", "left",
        "built", "bought", "brought", "caught", "thought", "found", "held", "heard",
        "met", "ran", "sang", "sat", "sent", "spoke", "wrote", "grew", "flew", "knew",
        "drew", "ate", "fell", "hung", "rode", "rose", "became", "forgot", "meant",
        "slept", "stood", "understood", "began", "drank", "drove", "wore", "tore",
        "chose", "froze",
    }
)
# Words a request never starts with: determiners, pronouns, prepositions, conjunctions.
_NON_REQUEST_STARTS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "i", "you", "he", "she", "it", "we", "they", "there",
        "i'm", "you're", "he's", "she's", "it's", "we're", "they're", "that's", "there's",
        "of", "in", "on", "at", "to", "for", "with", "without", "into", "onto", "from",
        "and", "but", "or", "so", "because", "if", "when", "while", "after", "before",
        "until", "unless", "since", "as", "than", "then",
    }
)


def reads_as_request(text: str) -> bool:
    """True when what follows the name reads as a request to her (task vfix3).

    A question (an interrogative or auxiliary opener, or a "?"), a known command phrase (a
    routed tool call, a stop/exit phrase, a pause request), or an imperative. A bare
    remainder - the name alone - counts: she wakes and waits for the request. A statement (a
    determiner or pronoun opener, a past tense or gerund, a finite verb after the first word)
    or a noun phrase is narration and never counts.
    """
    if not text.strip():
        return True
    bare = " ".join(re.sub(r"[^a-z0-9'\s]", " ", text.casefold()).split())
    words = bare.split()
    if not words:
        return True
    opener = words[0].split("'")[0]
    if opener in _QUESTION_STARTS or bare.endswith("?"):
        return True
    if route(text) is not None:
        return True
    if bare in _STOP_PHRASES or bare in _GOODBYE_PHRASES or bare in _CANCEL_PHRASES:
        return True
    if is_pause_request(bare, media_playing=False):
        return True
    if words[0] in _NON_REQUEST_STARTS or words[0] in _PAST_TENSES or words[0].endswith(("ed", "ing")):
        return False
    if len(words) > 1 and (words[1] in _FINITE_VERBS or words[1] in _PAST_TENSES
                           or words[1].endswith("ed")):
        return False
    return True


def strip_addressed_wake(text: str, wake_word: str) -> str | None:
    """The request this utterance addresses to her, or ``None`` when it does not (task vfix3).

    :func:`strip_wake_word` finds the name - exactly, or as a real mishearing at the start of
    the utterance. This adds rhY's rule for the mishearings: a near-name only counts when what
    follows reads as a request (:func:`reads_as_request`). The exact name (after an optional
    polite opener) always counts, and the vfix1c pause-mishearing shape ("Box of paws." =
    "Voxa, pause") counts as the known command phrase it is.
    """
    remainder = strip_wake_word(text, wake_word)
    if remainder is None:
        return None
    wake = wake_word.casefold().strip()
    lowered = text.casefold()
    exact = lowered.startswith(wake) or _OPENER_PREFIX.sub("", lowered).startswith(wake)
    if exact or is_pause_mishearing(text) or reads_as_request(remainder):
        return remainder
    return None


class ConversationHistory:
    """The system prompt plus a bounded list of user/assistant turns.

    The system prompt is stored separately from the turns so it survives the
    turn cap: a single list holding it would evict it once the conversation
    grows past the limit.

    Past the limit the oldest third goes at once. The brain keeps what it has read only while the beginning stays the
    same: dropping one turn each time made it read the whole conversation again for every answer (#230).
    """

    def __init__(self, system_prompt: str, max_turns: int) -> None:
        self.system_prompt = system_prompt
        self._max_turns = max_turns
        self._turns: list[dict[str, str]] = []

    def _add(self, role: str, content: str) -> None:
        self._turns.append({"role": role, "content": content})
        if len(self._turns) > self._max_turns:
            del self._turns[: max(1, self._max_turns // 3)]

    def add_user(self, content: str) -> None:
        self._add("user", content)

    def add_assistant(self, content: str) -> None:
        self._add("assistant", content)

    def drop_last(self) -> None:
        if self._turns:
            self._turns.pop()

    def answer_interrupted(self, heard: str, answer: str | None = None) -> None:
        """The user talked over the newest answer: keep only the part they heard (roadmap task 8).

        ``answer`` is the complete text when it was already stored here; without it, the newest question is still
        waiting for its answer. A question of which no answer was heard goes too. Older turns never change (#228).
        """
        if answer is not None:
            if not self._turns or self._turns[-1] != {"role": "assistant", "content": answer}:
                return
            self._turns.pop()
        if heard:
            self.add_assistant(heard)
        elif self._turns and self._turns[-1]["role"] == "user":
            self._turns.pop()

    def clear(self) -> None:
        self._turns.clear()

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}, *self._turns]

    def __bool__(self) -> bool:
        return bool(self._turns)


class ConversationController:
    """Listens for a wake word, then captures the next utterance as a prompt.

    Reuses the same speech-pause segmentation as :class:`DictationController`
    (via :func:`segment_stream`), so no dedicated wake-word model is required
    — a small, always-loaded Whisper model transcribes each utterance heard
    while waiting, and the result is checked for the configured wake word.
    Once woken, the caller's real (possibly much larger) model transcribes
    the actual command, since accuracy matters there but not during idle
    listening. A dedicated low-latency wake-word engine could replace the
    wake phase later without changing the caller contract (``feed``/
    ``start``/``stop`` plus the four callbacks).
    """

    PROMPT_TIMEOUT_SECONDS = 12.0  # longer than the follow-up window, so silence never cuts that short
    # Task v11e: the largest silence gap that still counts as ONE breathless turn. A
    # pause this short never cuts the wake word off its request: the segment before it
    # (holding "Voxa") is joined onto the segment after it.
    JOIN_TURN_GAP_SECONDS = 1.0

    def __init__(
        self,
        *,
        wake_whisper: WhisperService,
        prompt_whisper: WhisperService,
        language: str,
        wake_word: str,
        threshold: int,
        silence_ms: int,
        max_segment_seconds: float,
        early_silence_ms: int = 300,
        early_final_pass: bool = False,
        voice_detector: bool = True,
        smart_turn_model: str = "",
        endpoint_patience: str = "default",
        on_woken: Callable[[], None],
        on_prompt: Callable[[str], None],
        on_status: Callable[[str], None],
        on_error: Callable[[str], None],
        on_exit: Callable[[str], None] | None = None,
        on_timing: Callable[[str], None] | None = None,
        on_transcribe_timing: Callable[[str, float, float], None] | None = None,
    ) -> None:
        # The wake phase runs constantly in the background, so it uses a small,
        # dedicated model (see WAKE_WHISPER_MODEL in window.py) instead of
        # whatever (possibly much larger) model the user picked for real
        # transcription — that model is only needed once actually woken.
        self.wake_whisper = wake_whisper
        self.prompt_whisper = prompt_whisper
        self.language = language
        # Interpreter mode (#66): the language of the side speaking now. Only the
        # prompt (real) model follows it; the wake phase keeps listening in `language`,
        # so the wake word is still recognised whatever language is interpreted.
        self.prompt_language: str | None = None
        self.wake_word = wake_word
        self.threshold = threshold
        self.silence_seconds = silence_ms / 1000.0
        self.early_silence_seconds = early_silence_ms / 1000.0
        self.early_final_pass = early_final_pass
        self.max_segment_seconds = max_segment_seconds
        # Streaming voice detector: when it loads it replaces the loudness rule in
        # segment_stream, so background music no longer blocks pause detection.
        # Created once per session; a detector that raises falls back to the loudness
        # rule for the rest of the session (see _voice_check).
        self._voice_detector: VoiceDetector | None = None
        self._voice_fell_back = False
        if voice_detector:
            try:
                from .voicedetect import VoiceDetector

                self._voice_detector = VoiceDetector()
            except Exception as exc:  # noqa: BLE001 - optional detector
                # Issue #175: a detector that never loads means the loudness rule runs for
                # the whole session - a warn, not a debug line nobody reads. (The user
                # announcement lives in _voice_check: the callbacks are not wired yet here.)
                logging.warning("voice detector unavailable: %s", exc)
                self._voice_detector = None
        # Roadmap task 9: the acoustic endpoint decision. The weights ship with the
        # flatpak (or the bench data root); without them the pause rules stay as
        # they were. The session is shared process-wide, inference stays off the
        # UI thread (this controller's worker thread segments).
        self._endpoint_policy = EndpointPolicy(endpoint_patience)
        self._smart_turn: SmartTurn | None = None
        model_path = smart_turn_model_path(smart_turn_model)
        if model_path:
            engine = SmartTurn.shared(model_path)
            if engine.available:
                self._smart_turn = engine
            else:
                logging.debug("smart turn model unavailable: %s", engine.error)
        # f178: the shipped joint double-talk suspect (f173) and the explicit turn
        # state (f174), pushed by the live path (voxa/window.py) so the endpoint
        # probe can gate is_complete on them - never on the Smart Turn probability
        # alone. ``None`` joint suspect = INDETERMINATE/degraded, which adds no
        # veto (f136's pure-model behaviour is preserved on the degraded path).
        self._joint_suspect: bool | None = None
        self._turn_suspect = False
        self._more_speech_arriving = False
        self.on_woken = on_woken
        self.on_prompt = on_prompt
        self.on_status = on_status
        self.on_error = on_error
        self.on_exit = on_exit or (lambda _kind: None)
        self.on_timing = on_timing or (lambda _stage: None)
        # Optional hook: (model name, audio seconds, processing seconds) after every
        # real prompt transcription, so the UI can watch the true dictation speed.
        self.on_transcribe_timing = on_transcribe_timing
        self.queue: queue.Queue[tuple[bytes, float, float] | None] = queue.Queue(maxsize=AUDIO_QUEUE_CHUNKS)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        # Issue #173: serialises the worker handle and tracks the prompt-hint thread, so a
        # restart can neither orphan a live worker nor pile a second hint builder on top of one
        # that is still running.
        self._thread_lock = threading.Lock()
        self._hint_thread: threading.Thread | None = None
        self._muted = threading.Event()
        # Held while a frame is stored and queued, so the microphone can open without losing or repeating one.
        self._feed_lock = threading.Lock()
        self._voice_state: dict = {}
        self._recognising = False
        # An utterance currently heard becomes a prompt without requiring the
        # wake word first (set by the caller after a barge-in, so the user can
        # just keep talking after interrupting a spoken reply).
        self.waiting_for_prompt = False
        # Dictation mode: every utterance is a prompt, no wake word needed, until
        # the user says "stop dictating".
        self.keep_prompt = False
        # Live dictation (voxa/livedictation.py): the text of the utterance so far, about
        # every 0.7 s while dictating, so words are typed before the pause. One pass at a time.
        self.on_partial_text: Callable[[str], None] | None = None
        self._partial_running = threading.Event()
        # Task vdict2 (issue #188 step 2): the final pass never waits behind the live
        # partial passes. ``_final_pass_pending`` is set when a segment ends and stays
        # set until the final pass is done, so no new partial starts in between; a
        # partial already running finishes, but ``_final_generation`` retires its
        # result when it lands - the final pass is newer and must never be overwritten.
        self._final_pass_pending = threading.Event()
        self._final_generation = 0
        # Task vdict2 (issue #188 step 1): the text dictated so far in this session
        # (window._last_dictated), set by the window while dictating, so the dictation
        # final pass decodes with context. None when there is nothing to carry.
        self.dictation_context: Callable[[], str] | None = None
        # Quick transcript captured at the early pause, reused by _run when the
        # utterance ended early and early_final_pass is False.
        self._early_text: str | None = None
        # issue #69 (task f631): bumped per utterance. The early check may now run
        # past its deadline and land after the segmenter moved on; its verdict must
        # never set _early_text or fire on_woken for the next utterance.
        self._early_epoch = 0
        # Set when _early_check already fired on_woken for a bare wake word at the
        # early pause, so _run does not acknowledge the same wake word twice.
        self._woken_early = False
        # Issue #147 (vrel24): the acoustic endpoint verdict for the pause in
        # progress, cached by _endpoint_probe and read by _early_check: a
        # transcript that looks complete must not cut a turn Smart Turn says
        # is unfinished. None = no verdict this pause.
        self._endpoint_verdict: bool | None = None
        # Vocabulary hint for prompt transcription, built off the listening
        # thread at start so it never blocks the mic (see _build_prompt_hint).
        self._prompt_hint = ""
        # issue #69 (task vs01): prompt-model passes over the pending turn started
        # while a pause still waits, keyed by the exact (segment, language, hint)
        # they were read from and reused only when the turn ended on exactly that
        # audio (see _pause_transcribe).
        self._pause_lock = threading.Lock()
        self._pause_transcriptions: dict[tuple[bytes, str, str], dict] = {}
        # Monotonic deadline for the follow-up window: while it is in the future
        # an utterance without the wake word may still be delivered as a prompt
        # (see open_followup). None means no window is open.
        self.followup_deadline: float | None = None
        # Task vconv1 fix 3: the window's time ran out while an utterance was still in
        # flight (expire_followup). The window stops being open, but the onset record is
        # kept so the sentence that started inside it is still heard when it finishes.
        self._followup_closed = False
        # Task vfix1c rule A: when the window opened, and when the speech of the segment
        # most recently completed began / whether it continued a clip the max-segment
        # limit cut. Only an utterance whose speech STARTED inside the window counts as a
        # wake-word-free follow-up.
        self.followup_started: float | None = None
        self._last_segment_onset: float | None = None
        self._last_after_limit = False
        # The raw utterance most recently heard (before wake-word stripping), so
        # the caller can still see the wake word for pause/resume phrasing.
        self.last_heard: str = ""
        # Issue #72, task v11e: the last utterance that HELD the wake word, with the
        # moment it ended, so a fragment that follows within JOIN_TURN_GAP_SECONDS is
        # joined onto it (the pause never cuts the wake word off its request).
        self._recent_wake_turn: tuple[str, float] | None = None
        # Bounded timestamped capture of the microphone with pinning (voxa/capture.py):
        # every frame gets a sequence id, speech onset pins the span, and reading it never
        # consumes it. This replaces the old five-second ``_barge_buf``, which ``candidate_text()``,
        # ``mute()`` and ``unmute()`` all destroyed, so the words that proved an interruption
        # never reached the request (handoff 5.1).
        self.capture = CaptureRing(clock=time.monotonic)
        # The transcript of the pinned span last inspected, with the span it came from, so the
        # same audio is never transcribed twice while nothing new has arrived.
        self._candidate_cache: tuple[int, int, str] | None = None
        # vx07: the newest frame the capture path put on the worker queue. When the utterance
        # it ends becomes a request, everything queued for it is spent (consume_request).
        self._last_enqueued_seq = -1
        # Transcript of the captured span before her own words were stripped, so the caller
        # can see what the echo filter removed (the barge-in trace and the bench keep it).
        self.last_candidate_raw = ""
        # Word timings of that same candidate pass, when the transcription service reports them.
        self.last_candidate_words: list[dict] = []
        # Roadmap task 7 (f175): the arrival time the candidate's word times are relative to
        # (the capture ring's clock), so the word-timed playback timeline can meet them.
        self.last_candidate_span_start: float | None = None
        # Issue #72, task v11d (Claude's 18:35 note): the confidence figures of the candidate
        # pass itself (WhisperService.last_stats of THAT transcription), so a hallucination can
        # be dropped by the model's own bar, not only by the phrase list. None = not measured.
        self.last_candidate_stats: dict | None = None
        # The candidate's own words, so promoting the span can carry them into the turn once.
        self._candidate_text = ""
        # What the capture path currently knows about the source of the microphone (a
        # voxa.attribution.SourceDecision, or None when there is no reference to compare with).
        # The own-speech filter reads it, so a span the audio attributes to a second source is
        # never rewritten by a text match.
        self.audio_evidence = None
        # The own-speech filter's text-overlap diagnostic for the last transcript (traced, never
        # used to delete anything on its own).
        self.last_filter_features: dict = {}
        # The turn in progress that began with a promoted span: its stable transcript prefix
        # and how many bytes of audio that prefix already accounts for.
        self._turn_prefix_text = ""
        self._turn_prefix_bytes = 0
        self._turn_prefix_words: list[dict] = []
        # f189: True while the prompt about to be handed to ``on_prompt`` began from an ACCEPTED
        # overlap - a span the barge-in decision promoted (the joint-open / confirmed_user path).
        # handoff 6.4: an accepted overlap becomes the request exactly once, so the f184
        # self-command hold (window._prompt_is_self_echo) must never hold it; a raw wake/followup
        # utterance (not promoted) is not an accepted overlap and can be. Mirrored in the bench by
        # ``ClipRunner._delivered_span_accepted``.
        self.turn_from_accepted_overlap = False
        # The prefix belongs to the turn in progress: the UI thread promotes while the worker
        # thread takes, so the handover is guarded.
        self._turn_lock = threading.Lock()
        self.on_ignored = None
        # Task vdict3 (issue #188 cause 4, #87): set by the window so a wake-word-free
        # dictation start ("start dictation") is traced to barge.log as its own event.
        self.on_wakeless_dictation: Callable[[str], None] | None = None
        # Issue #136: set by the window to the assistant's pause state. Paused, only the
        # wake word may act, so the wake-word-free dictation acceptance below is skipped.
        # None = never paused (tests and the bench build the controller directly).
        self.is_paused: Callable[[], bool] | None = None
        # Optional echo filter (see voxa/ownspeech.py): set by the window so a
        # transcript that is (part of) what Voxa was saying is dropped, not fed
        # to the wake check, the prompt or a barge-in candidate. None = off.
        self.own_speech = None
        # Issue #148 (vrel22): set by the window to the RTF guard's verdict on the prompt
        # model. True = this machine is transcribing behind real time, so the OPTIONAL
        # accuracy passes (the wake refinement + its hintless retry, and the endpoint
        # probe) are skipped for the turn rather than spending passes the machine may not
        # finish. None = never slow (tests and the bench build the controller directly).
        self.slow_machine: Callable[[], bool] | None = None
        # The slow-machine skip is logged once per turn (reset in _next_segment), so a slow
        # turn does not spam the log with every optional pass it decided to drop.
        self._slow_skip_logged = False
        # Issue #148 (vrel22): the endpoint probe and the early check read the pending turn
        # with the SAME wake route (wake_whisper + language + the wake hint/hotword). The
        # probe's transcript is cached here so the early check reuses it when the audio
        # matches exactly, rather than transcribing the same route a second time. Guarded
        # because the probe runs on the segmenter thread and the early check on its own.
        self._wake_transcript_lock = threading.Lock()
        self._wake_transcript_cache: tuple[bytes, str] | None = None

    @property
    def muted(self) -> bool:
        return self._muted.is_set()

    def start(self) -> None:
        # Issue #173: the old start() overwrote self.thread unconditionally and spawned a fresh
        # prompt-hint builder every time, so a restart (or a double start) left a superseded
        # conversation-worker and hint builder running next to the new pair - the old worker's
        # segment_stream loop still polled the SHARED stop_event, which clearing it here would
        # have resurrected. A worker that is already running and has not been asked to stop is
        # left alone; one that was asked to stop but has not exited yet is joined here, so the
        # restart blocks until it is gone and then spawns exactly one replacement. The fresh
        # per-session stop_event means a superseded loop can never be brought back to life by
        # clearing a shared event, and the hint handle is tracked the same way.
        with self._thread_lock:
            thread = self.thread
            if thread is not None and thread.is_alive():
                if not self.stop_event.is_set():
                    return
                thread.join()
            self.stop_event = threading.Event()
            self._muted.clear()
            self.waiting_for_prompt = False
            self.thread = threading.Thread(target=self._run, name="conversation-worker", daemon=True)
            self.thread.start()
            hint = self._hint_thread
            if hint is not None and hint.is_alive():
                # A hint build from the superseded session is still running: let it finish
                # before starting this session's, so the two never race on _prompt_hint.
                hint.join(timeout=2.0)
            self._hint_thread = threading.Thread(
                target=self._build_prompt_hint, name="prompt-hint-builder", daemon=True)
            self._hint_thread.start()

    def _build_prompt_hint(self) -> None:
        try:
            self._prompt_hint = build_hint(refresh_app_names(), self.wake_word, people=spellings.names())
        except Exception as exc:  # noqa: BLE001 - hint boundary, never fatal
            logging.debug("prompt hint build failed: %s", exc)

    def _dictation_context_text(self) -> str:
        """The text dictated so far in this session (task vdict2); "" when there is none.

        A hook that raises loses the context, never the transcription pass itself."""
        if self.dictation_context is None:
            return ""
        try:
            return self.dictation_context() or ""
        except Exception:  # noqa: BLE001 - context boundary, never fatal
            logging.debug("dictation context hook failed: ", exc_info=True)
            return ""

    def feed(self, pcm: bytes, level: float, seq: int | None = None, *,
             raw: bytes | None = None) -> None:
        """Capture one frame, then queue it only when the microphone is open.

        Capture runs in EVERY state (handoff 6.5: AEC/capture keep running across turn
        states): while muted the frame still gets a sequence id and stays in the ring, so
        the audio of an interruption survives the decision about what to do with it. Only
        the QUEUE is gated: her own spoken reply is never picked back up as an utterance
        until the caller promotes the pinned span into one.
        """
        if self.stop_event.is_set():
            return None
        with self._feed_lock:
            frame = self.capture.add(pcm, level, seq=seq, raw=raw)
            if self._muted.is_set():
                return frame
            if self.capture.was_consumed(frame.seq):
                # Already handed to the user turn by promote_pinned(): appending it twice
                # would make the user's words reach the request twice.
                return frame
            self._enqueue(frame.pcm, frame.level)
            self._last_enqueued_seq = frame.seq
            return frame

    def _enqueue(self, pcm: bytes, level: float) -> None:
        item = (pcm, level, time.monotonic())
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                pass

    def mute(self) -> None:
        """Stop queueing the microphone. Capture and any pinned span are untouched."""
        self._muted.set()

    def unmute(self) -> None:
        """Let the microphone through again. A pinned span is never dropped here:
        the audio that proved the interruption is still owed to the user turn.
        """
        self._muted.clear()

    def give_floor(self, *, words_judged: bool) -> int:
        """The user talked over her: open the microphone, starting with what they already said.

        The words that made her stop were spoken while the microphone was closed (issue #231). They go into the
        queue first, and the live sound follows without a gap. ``words_judged`` is False when she stopped at the
        first sound, before any words were recognised: text left from an earlier check is not theirs.
        Returns how many stored frames were handed over.
        """
        with self._feed_lock:
            if not words_judged:
                self._candidate_text = ""
            frames = self.promote_pinned(force=True)
            self.close_span()
            self._muted.clear()
        self.arm_prompt()
        return len(frames)

    def hearing_someone(self) -> bool:
        """True while a voice is coming in, or while its words are still being recognised."""
        # A few waiting frames are normal. More are stored sound that has not been listened to yet.
        return self._recognising or bool(self._voice_state.get("speaking")) or self.queue.qsize() > 5

    def note_onset(self, seq: int | None = None, *, level_floor: float | None = None,
                   onset_audio_ms: float | None = None) -> bool:
        """Speech onset: pin the span, from the onset back over the run of speech it belongs
        to, plus :data:`voxa.capture.PRE_ROLL_SECONDS` before it.

        Called by the UI and the bench when the barge-in gate opens. Pinning is what stops a
        rolling trim from overwriting an utterance that is still being judged.

        ``onset_audio_ms`` (roadmap task 6 re-plan, f177) is the run of the user's OWN sound the
        onset rule had to hold before confirming; the pin starts at the suspect onset that run
        began at, over the cleaned (post-AEC) frames, so the first word of an interruption that
        started with her playback is not lost behind the confirming frame.
        """
        return self.capture.pin(seq, level_floor=level_floor, onset_audio_ms=onset_audio_ms)

    def note_rejected(self) -> None:
        """A candidate the classifier did not accept: its audio stays for the evidence window.

        Rejection releases the PIN after that window; it never deletes the frames.
        """
        self.capture.note_rejected()

    def close_span(self) -> None:
        """Turn boundary (issue #72, task v11 step 4): drop the held capture span.

        Her reply end, a promoted request and an accepted barge-in all end a turn; the
        pinned span must not survive into the next one, and its transcript cache must not
        re-transcribe a span that already holds a previous request. The frames themselves
        stay in the bounded rolling window until a trim takes them; only the pin (the span a
        classifier reads) and its cached transcript are closed here.
        """
        self.capture.release()
        self._candidate_cache = None
        self._candidate_text = ""

    def arm_prompt(self) -> None:
        """Skip the wake word: the next utterance becomes a prompt directly.

        Called by the UI after the user barge-in interrupts a spoken reply,
        so they can keep talking without repeating the wake word.
        """
        self.waiting_for_prompt = True

    def hold_prompt(self) -> None:
        """Keep listening for prompts: every utterance is one, wake word or not."""
        self.keep_prompt = True
        self.waiting_for_prompt = True
        self.followup_deadline = None

    def release_prompt(self) -> None:
        """Go back to wake-word-gated listening."""
        self.keep_prompt = False
        self.waiting_for_prompt = False

    def open_followup(self, seconds: float) -> None:
        """Open a window where follow-ups without the wake word are accepted.

        A non-positive ``seconds`` disables the window. The deadline is cleared
        by the first accepted follow-up, by :meth:`stop`, and by dictation mode.
        """
        # A reply (or explicit close) ends the previous request. Even a very
        # fast reply must not let the next speaker inherit its wake word.
        self._recent_wake_turn = None
        self._followup_closed = False
        if seconds <= 0:
            self.followup_deadline = None
            self.followup_started = None
        else:
            self.followup_started = time.monotonic()
            self.followup_deadline = self.followup_started + seconds

    def expire_followup(self) -> None:
        """Task vconv1 fix 3: the window's time ran out while an utterance was in flight.

        The window stops being open, but the onset record is kept, so a sentence whose speech
        began inside the window is still delivered when it finishes. A full close (pause, media,
        screen lock) is :meth:`open_followup` with a non-positive ``seconds``, which erases the
        record entirely.
        """
        self._followup_closed = True

    def _followup_open(self) -> bool:
        return (not self._followup_closed
                and self.followup_deadline is not None
                and time.monotonic() < self.followup_deadline)

    def _onset_in_followup_window(self) -> bool:
        """True when the last completed segment's speech began inside the open window.

        Task vfix1c rule A: a clip whose speech started before the window opened (or
        after it closed), and a continuation of a clip the max-segment limit cut, never
        count as a wake-word-free follow-up.
        """
        onset = self._last_segment_onset
        if onset is None or self._last_after_limit:
            return False
        started = self.followup_started
        deadline = self.followup_deadline
        if started is None or deadline is None:
            return False
        return started <= onset < deadline

    def _join_recent_turn(self, fragment: str, now: float) -> str | None:
        """Join a fragment onto the wake-word turn that just preceded it.

        Issue #72, task v11e: when the previous utterance HELD the wake word but a pause
        endpointed it, and this fragment (no wake word of its own) follows within
        :data:`JOIN_TURN_GAP_SECONDS`, they were one spoken request. Return the joined
        utterance (the first segment carrying "Voxa" plus this fragment) so the whole
        request is delivered; ``None`` when the gap has closed or there is nothing to join.
        """
        recent = self._recent_wake_turn
        if not recent or not fragment.strip():
            return None
        first_text, first_end = recent
        if now - first_end > self.JOIN_TURN_GAP_SECONDS:
            return None
        if route(fragment) is not None:
            # A fragment that routes on its own is a fresh command, not the tail of
            # the previous turn; let the normal follow-up/ignored path judge it.
            return None
        joined = f"{first_text} {fragment}".strip()
        if strip_wake_word(joined, self.wake_word) is None:
            return None
        self._recent_wake_turn = (joined, now)  # keep growing: a third fragment joins too
        return joined

    def stop(self) -> None:
        self.stop_event.set()
        self.waiting_for_prompt = False
        self.followup_deadline = None
        self.followup_started = None
        self._followup_closed = False
        with self._pause_lock:
            self._pause_transcriptions.clear()
        self._recent_wake_turn = None
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        # Issue #173: the old stop() returned without joining, so the caller could not tell when
        # the worker was actually gone and an immediate restart could overlap it. Wait for the
        # worker here - unless stop() was called FROM the worker itself (the transcription
        # callback does exactly that), where joining the current thread would raise. The handle
        # is left in place either way: if this join timed out the worker is still alive, and a
        # following start() joins it before spawning, so the two never overlap.
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _next_segment(self, idle_timeout_seconds: float | None) -> bytes | None:
        self._early_text = None
        self._woken_early = False
        # Issue #147 (vrel24): the verdict belongs to the utterance about to
        # start; one from the previous utterance must not veto its early check.
        self._endpoint_verdict = None
        # issue #148 (vrel22): the slow-machine skip and the wake-transcript cache belong
        # to the turn about to start; a verdict or a transcript from the previous utterance
        # must not carry over.
        self._slow_skip_logged = False
        with self._wake_transcript_lock:
            self._wake_transcript_cache = None
        # issue #69 (task f631): every utterance gets its own epoch, so an early
        # check that overran its deadline and lands now can only touch THIS turn.
        self._early_epoch += 1
        epoch = self._early_epoch
        early = not self.keep_prompt

        # Read on every chunk, not once here: this loop is already collecting the
        # next utterance when the UI switches dictation on, and that first dictated
        # utterance used to run to the full 20 s command limit before anything was
        # typed.  Dictation must apply to the utterance in progress straight away.
        def max_segment_seconds() -> float:
            if self.keep_prompt:
                return min(self.max_segment_seconds, DICTATION_CHUNK_SECONDS)
            return self.max_segment_seconds

        def early_check(segment: bytes) -> bool:
            # Commands only: a dictated sentence is never a wake-word command.
            return not self.keep_prompt and self._early_check(segment, epoch)

        # Task vfix1c rule A: the segment stream reports when THIS clip's speech began
        # and whether it was a continuation of a clip the max-segment limit cut; the
        # follow-up window only counts onsets inside the open window.
        voice_state = self._voice_state = {}

        for segment in segment_stream(
            self.queue,
            self.stop_event,
            threshold=self.threshold,
            silence_seconds=self.silence_seconds,
            max_segment_seconds=max_segment_seconds,
            idle_timeout_seconds=idle_timeout_seconds,
            early_silence_seconds=self.early_silence_seconds if early else None,
            early_check=early_check if early else None,
            is_voice=self._voice_check if self._voice_detector is not None else None,
            endpoint_probe=self._endpoint_probe if self._smart_turn is not None else None,
            endpoint_policy=self._endpoint_policy,
            pause_transcribe=self._pause_transcribe if early else None,
            on_partial=self._dictation_partial,
            voice_state=voice_state,
            on_vad_end=lambda: self.on_timing("vad_end"),
        ):
            self._last_segment_onset = voice_state.get("onset")
            self._last_after_limit = bool(voice_state.get("after_limit"))
            return segment
        return None

    def _dictation_partial(self, segment: bytes) -> None:
        """Read the utterance so far while dictating and hand its text on (live dictation)."""
        callback = self.on_partial_text
        if not self.keep_prompt or callback is None or self.stop_event.is_set():
            return
        if self._partial_running.is_set():
            return  # the previous pass is still reading; never pile passes on the model
        if self._final_pass_pending.is_set():
            # Task vdict2 (issue #188 step 2): the segment ended - the final pass owns
            # the model from here on. No new partial starts until it is done.
            return
        self._partial_running.set()
        # Task vdict2: the final pass's generation at the start of this pass. When the
        # segment ends before it lands, its result is stale and is dropped: the final
        # pass is newer and must never be overwritten by it.
        generation = self._final_generation
        language = self.prompt_language or self.language
        hint = self._prompt_hint

        def run() -> None:
            try:
                text = (self.prompt_whisper.transcribe(segment, language, hint)
                        if hint else self.prompt_whisper.transcribe(segment, language))
                if text and self.keep_prompt and generation == self._final_generation:
                    callback(text)
            except Exception:  # noqa: BLE001 - a lost partial only delays typing
                logging.debug("live dictation pass failed", exc_info=True)
            finally:
                self._partial_running.clear()

        threading.Thread(target=run, name="dictation-partial", daemon=True).start()

    def _pause_transcribe(self, segment: bytes) -> None:
        """Start the prompt-model pass over the pending turn while the pause waits
        (issue #69) - transcribing while the user still has not spoken.

        This decides nothing, only caches: the text is reused by ``_run`` only if
        the turn ended on exactly this audio (see _take_pause_transcription). If
        more speech arrived, the cached text is dropped and the final pass reads
        the whole utterance as before.
        """
        if self.keep_prompt or self.stop_event.is_set():
            return
        language = self.prompt_language or self.language
        hint = self._prompt_hint
        entry = {"event": threading.Event(), "text": None}
        with self._pause_lock:
            # One partial pass at a time: on a sentence with several 300 ms
            # pauses, re-arming per pause must not pile pass on pass, because
            # the whole-utterance pass at the end waits behind every one of
            # them on the model's lock.
            if any(not running["event"].is_set() for running in self._pause_transcriptions.values()):
                return
            self._pause_transcriptions[(segment, language, hint)] = entry

        def run() -> None:
            try:
                text = (self.prompt_whisper.transcribe(segment, language, hint)
                        if hint else self.prompt_whisper.transcribe(segment, language))
            except Exception:  # noqa: BLE001 - a failed cache pass must not lose a pause
                logging.debug("pause transcription pass failed", exc_info=True)
                text = ""
            # A stop while the pass is in flight must not let its text through.
            entry["text"] = "" if self.stop_event.is_set() else text
            entry["event"].set()

        threading.Thread(target=run, name="pause-transcription", daemon=True).start()

    def _take_pause_transcription(self, segment: bytes, language: str, hint: str) -> str | None:
        """The pause pass whose audio is a prefix of this turn, waited for here -
        the head start is the point, re-running the pass is not.

        The pause pass reads the audio as it stood at the early pause; the turn
        ends at the silence floor, and the only thing added in between is the
        trailing silence those pauses put on the segment. A pass whose audio
        matches up to that extra slice covers the whole utterance, so its text
        is reused; more audio than the silence floor could add means a different
        utterance, and the whole-utterance pass has to re-read it.
        """
        cap = int((self.silence_seconds - max(self.early_silence_seconds, TRAILING_PAD_SECONDS)
                   + 0.1) * 32000)
        chosen: tuple[bytes, dict] | None = None
        with self._pause_lock:
            for (heard, lang, heard_hint), entry in self._pause_transcriptions.items():
                if lang != language or heard_hint != hint:
                    continue
                if segment.startswith(heard) and 0 <= len(segment) - len(heard) <= cap \
                        and (chosen is None or len(heard) > len(chosen[0])):
                    chosen = (heard, entry)
            self._pause_transcriptions.clear()
        if chosen is None:
            return None
        # Issue #148 (vrel22): bounded wait. The head start is only worth waiting for while
        # it is nearly done; past :data:`PAUSE_PASS_WAIT_SECONDS` the machine is behind and
        # the turn moves on to the final pass rather than blocking the worker on the pause.
        if not chosen[1]["event"].wait(PAUSE_PASS_WAIT_SECONDS):
            return None
        return chosen[1]["text"] or None

    def note_endpoint_evidence(self, *, joint_suspect: bool | None = None,
                               turn_suspect: bool = False,
                               more_speech_arriving: bool = False) -> None:
        """Push the shipped joint double-talk suspect (f173) and turn state (f174)
        to the endpoint probe, so it can gate ``is_complete`` on them (f178).

        Called from the live hearing worker (voxa/window.py), the same place that
        already drains the joint frame ring; no inference runs here. A ``None``
        joint suspect means INDETERMINATE/degraded and adds no veto.
        """
        self._joint_suspect = joint_suspect
        self._turn_suspect = turn_suspect
        self._more_speech_arriving = more_speech_arriving

    def _skip_for_slow_machine(self) -> bool:
        """Issue #148 (vrel22): True when the RTF guard says this machine is transcribing
        behind real time, so an OPTIONAL accuracy pass should be skipped for this turn.

        The optional passes (the wake refinement + its hintless retry, and the endpoint
        probe) buy accuracy the user may never notice; on a CPU-only machine that is
        already behind they are passes it may not finish before the reply is due. The
        decision is logged once per turn (the flag is reset in :meth:`_next_segment`), so a
        slow turn drops the passes quietly. A hook that raises is treated as "not slow": a
        broken hook must never be what costs the turn its accuracy.
        """
        if self.slow_machine is None:
            return False
        try:
            slow = bool(self.slow_machine())
        except Exception:  # noqa: BLE001 - a broken hook must not skip passes
            return False
        if slow and not self._slow_skip_logged:
            self._slow_skip_logged = True
            logging.info("slow machine: skipping optional refine/retry/endpoint-probe "
                         "passes for this turn")
        return slow

    def _endpoint_probe(self, segment: bytes) -> bool | None:
        """Roadmap task 9: is the WHOLE turn heard so far acoustically finished?

        Smart Turn v3.1's own verdict decides; a transcript ending on a
        conjunction, filler or preposition (report 186) vetoes a "complete"
        answer, because a first valid command match is not completeness. The
        small always-loaded model does the text check, exactly like
        :meth:`_early_check`. The f178 endpoint ARBITRATOR then gates that verdict
        on the shipped joint suspect / turn state / still-arriving speech, without
        ever retuning the model probability.
        """
        # Issue #147 (vrel24): every verdict this probe gives is cached for the
        # pause it was read on; _early_check vetoes a transcript-only "complete"
        # answer when the cached verdict is False.
        self._endpoint_verdict = None
        if self._smart_turn is None:
            return None
        # Issue #148 (vrel22): on a machine already behind, the probe is an optional pass;
        # skipping it falls back to the plain silence timing rather than spending a pass.
        if self._skip_for_slow_machine():
            return None
        complete = self._smart_turn.is_complete(segment)
        if complete is not True:
            self._endpoint_verdict = complete
            return complete
        try:
            text = self.wake_whisper.transcribe(segment, self.language,
                                                f"{self.wake_word.strip().capitalize()}.",
                                                self.wake_word.strip().capitalize())
        except Exception as exc:  # noqa: BLE001 - a probe must not lose the turn
            logging.debug("endpoint probe transcript failed: %s", exc)
            self._endpoint_verdict = True
            return True
        # Issue #148 (vrel22): the early check reads this same turn with this same wake
        # route; hand the transcript over so the early check does not pay for it twice.
        with self._wake_transcript_lock:
            self._wake_transcript_cache = (segment, text)
        model_verdict = not ends_dangling(text)
        verdict = arbitrate_endpoint(model_verdict,
                                     joint_suspect=self._joint_suspect,
                                     turn_suspect=self._turn_suspect,
                                     more_speech_arriving=self._more_speech_arriving)
        self._endpoint_verdict = verdict
        return verdict

    def _voice_check(self, pcm: bytes, level: float) -> bool:
        """Detector verdict for one chunk; falls back to the loudness rule on error.

        Once the detector has raised, the fallback stays for the rest of the
        session: the failure is logged at warn and announced once through
        ``on_status`` (issue #175), never on every chunk.
        """
        if self._voice_detector is None or self._voice_fell_back:
            return level >= self.threshold
        try:
            return self._voice_detector.feed(pcm)
        except Exception as exc:  # noqa: BLE001 - detector boundary
            # Issue #175: detector death was a debug line and the user was never told - the
            # session silently ran the loudness rule for the rest of its life. This branch
            # runs exactly once (the guard above holds the fallback from here on), so the
            # status announcement fires once per session: a warn in the log, a word to the user.
            self._voice_fell_back = True
            logging.warning("voice detector failed; using the loudness rule: %s", exc)
            self.on_status("Voice detector failed - using the loudness rule")
            return level >= self.threshold

    def _filter_own_speech(self, text: str, *, evidence=None, confirmed_user: bool = False,
                           heard_with_times=None, joint_closed_at=None) -> str | None:
        """Strip echoes of Voxa's own voice from a transcript.

        Returns the text to use, or ``None`` when the whole utterance is her own voice (drop it).
        Never raises: a filter bug must not lose the user's speech, so the original text is
        returned and the failure logged.

        ``evidence`` is the attribution decision for that span and ``confirmed_user`` marks an
        utterance already established as the user's: either one of them stops a text match from
        rewriting anything (handoff 5.3 - the user may repeat Voxa's words on purpose). The
        overlap is still measured and kept in :attr:`last_filter_features` as a diagnostic.
        With ``heard_with_times`` (roadmap task 7's re-plan, f175) the deletion narrows to the
        word-timed rule: only a word that time-matches one of her played words while the joint
        double-talk gate measured echo is dropped; without word times the text path is
        unchanged (the degraded path, handoff 6.5).
        """
        if self.own_speech is None or not self.own_speech.active():
            return text
        try:
            ev = evidence if evidence is not None else self.audio_evidence
            self.last_filter_features = self.own_speech.features(text, protect=[self.wake_word])
            if self.own_speech.is_echo(text, protect=[self.wake_word],
                                        evidence=ev, confirmed_user=confirmed_user):
                logging.debug("ignored her own words: %s", _text_digest(text))
                return None
            stripped, _share = self.own_speech.strip(text, protect=[self.wake_word],
                                                     evidence=ev, confirmed_user=confirmed_user,
                                                     heard_with_times=heard_with_times,
                                                     joint_closed_at=joint_closed_at)
            return stripped
        except Exception as exc:  # noqa: BLE001 - echo filter must never lose speech
            logging.debug("own-speech filter failed: %s", exc)
            return text

    def _early_check(self, segment: bytes, epoch: int) -> bool:
        """Quick look at the audio so far with the small wake model.

        Never raises: an exception here must not break listening, so it is
        logged at debug level and reported as "not complete".

        ``epoch`` is the utterance the check was armed for (issue #69, task f631:
        the check may run past its deadline and land after the segmenter moved
        on); a stale verdict must not touch this or the next utterance's state.
        """
        if self.stop_event.is_set():
            return False
        hint = f"{self.wake_word.strip().capitalize()}."
        # Issue #148 (vrel22): the endpoint probe reads this same turn with this same wake
        # route. When its transcript is already cached for exactly this audio, reuse it
        # rather than paying for the pass a second time; any other audio is transcribed.
        with self._wake_transcript_lock:
            cached = self._wake_transcript_cache
        text = cached[1] if cached is not None and cached[0] == segment else None
        if text is None:
            try:
                text = self.wake_whisper.transcribe(segment, self.language, hint,
                                                    self.wake_word.strip().capitalize())
            except Exception as exc:  # noqa: BLE001 - early-check boundary
                logging.debug("early completion check failed: %s", exc)
                return False
        text = self._filter_own_speech(text)
        if text is None:
            return False
        if epoch != self._early_epoch:
            # The utterance moved on while the tiny model read: the turn already
            # ended on its own path, so nothing here belongs to it any more.
            logging.debug("early check landed on a stale utterance: %s", _text_digest(text))
            return False
        if is_complete(text, self.wake_word):
            # Issue #147 (vrel24): the acoustic verdict owns this pause. When the
            # endpoint probe said the turn is NOT finished, a transcript that
            # reads as complete is a mid-sentence pause: keep the turn open for
            # the speaker to resume. The user's own way out - stop, cancel,
            # goodbye - stays exempt and must never wait for the pause floor.
            if (
                self._endpoint_verdict is False
                and detect_exit_phrase(text, self.wake_word) is None
            ):
                logging.debug("early completion vetoed by the endpoint verdict: %s", _text_digest(text))
                return False
            self._early_text = text
            return True
        # A bare wake word (exact, not fuzzy) heard at the early pause: acknowledge now so the
        # user can keep talking, instead of waiting for the full silence to end the utterance.
        normalized = " ".join(re.sub(r"[^a-z0-9'\s]", " ", text.casefold()).split())
        if normalized == self.wake_word.strip().casefold():
            self._woken_early = True
            # The caller's pause gate reads last_heard to decide whether this wake
            # word ends a pause: it must see THIS utterance, not the previous one.
            self.last_heard = text
            self.on_woken()
            self._early_text = text
            return True
        return False

    def _transcribe(self, segment: bytes, whisper: WhisperService, hint: str = "",
                    hotwords: str = "") -> str:
        if self.stop_event.is_set():
            return ""
        try:
            self.on_status("Transcribing…")
            prompt_model = whisper is self.prompt_whisper
            start = time.perf_counter() if prompt_model else 0.0
            language = self.prompt_language if prompt_model and self.prompt_language else self.language
            # Task vdict2 (issue #188 cause 2): while dictating, the final pass is
            # decoded with the dictation profile - a wider beam and the text dictated
            # so far as context - so a segment no longer decodes cold. The wake and
            # command passes keep exactly the old call.
            dictation = prompt_model and self.keep_prompt
            if dictation:
                hint = dictation_prompt(hint, self._dictation_context_text())
                text = whisper.transcribe(segment, language, hint, hotwords, mode="dictation")
            elif hint:
                text = whisper.transcribe(segment, language, hint, hotwords)
            else:
                text = whisper.transcribe(segment, language)
            if prompt_model:
                self._report_timing(whisper, len(segment) / 32000.0, time.perf_counter() - start)
        except Exception as exc:  # noqa: BLE001 - worker boundary
            if not self.stop_event.is_set():
                self.on_error(str(exc))
            return ""
        # A stop pressed while the transcription was in flight must not
        # deliver its result to the UI.
        return "" if self.stop_event.is_set() else text

    def _wake_hint(self) -> str:
        return f"{self.wake_word.strip().capitalize()}."

    def _refine_wake_utterance(
        self,
        segment: bytes,
        wake_text: str,
        wake_remainder: str | None,
    ) -> tuple[str, str | None]:
        """Verify and refine a one-breath wake word plus command.

        The tiny always-on model is quick, but it can omit a short word at the
        start of connected speech (notably ``Voxa``).  Give the configured
        prompt model the same audio once.  A missed wake word is accepted only
        when that second transcript contains it, so background conversation
        does not become a command.  Once the quick model has already confirmed
        the wake word, the second transcript may safely supply just the more
        accurate command text.
        """
        if self.prompt_whisper is self.wake_whisper:
            return wake_text, wake_remainder
        # Issue #148 (vrel22): on a machine already behind, the refinement (and the hintless
        # retry inside it) is an optional accuracy pass; skipping it keeps the quick model's
        # transcript rather than spending a pass the machine may not finish in time.
        if self._skip_for_slow_machine():
            return wake_text, wake_remainder

        hint = self._prompt_hint or f"{self.wake_word.strip().capitalize()}."
        refined = self._transcribe(segment, self.prompt_whisper, hint=hint)
        refined = self._filter_own_speech(refined) if refined else None
        if not refined:
            return wake_text, wake_remainder

        refined_remainder = strip_addressed_wake(refined, self.wake_word)
        if wake_remainder is None:
            # Neither model found the wake word: preserve the original text so
            # follow-up handling and missed-wake diagnostics remain unchanged.
            if refined_remainder is None:
                # The vocabulary hint itself can pull the wake word towards a listed name
                # ("Bazaar, what windows…"), and with VAD in the way even the short wake
                # hint can make Whisper swallow the wake word outright ("Voxa, nice to
                # meet you" -> "Nice to meet you"). vf04: ONE retry, with no hint, and
                # only when the first pass used a hint -- the two vf02 retries doubled
                # the prompt-model Whisper cost of every TV/background segment.
                if hint:
                    plain = self._transcribe(segment, self.prompt_whisper, hint="")
                    plain = self._filter_own_speech(plain) if plain else None
                    if plain:
                        plain_remainder = strip_addressed_wake(plain, self.wake_word)
                        if plain_remainder is not None:
                            return plain, plain_remainder
            if refined_remainder is None:
                return wake_text, wake_remainder
            return refined, refined_remainder

        # The fast model already proved that this was addressed to Voxa.  Some
        # larger-model transcripts omit the wake word but retain a better
        # command, so in that case the complete refined text is the command.
        if refined_remainder is None:
            return refined, refined
        if refined_remainder:
            return refined, refined_remainder
        return wake_text, wake_remainder

    def _report_timing(self, whisper: WhisperService, audio_seconds: float, processing_seconds: float) -> None:
        """Hand one real prompt transcription's speed to the UI guard; a raising hook is swallowed."""
        if self.on_transcribe_timing is None:
            return
        try:
            self.on_transcribe_timing(whisper.model_name, audio_seconds, processing_seconds)
        except Exception:  # noqa: BLE001 - optional hook boundary
            pass

    def candidate_text(self) -> str:
        """Transcribe a SNAPSHOT of the captured span, as a prompt would be.

        Called by the UI when the level gate opens, to check the words before her reply is
        stopped. Reading is non-destructive: the span stays in the ring, keeps its sequence
        ids, and becomes the request when the interruption is accepted (handoff 5.1: the
        words that proved the interruption must not be consumed by the check). The snapshot is
        the part of the span not yet handed to a user turn, so a second candidate judges only
        the audio that arrived since the first was accepted. "" when nothing was captured; the
        same span is not transcribed twice while no new frame arrived.
        """
        start, end = self.capture.span_bounds()
        segment = self.capture.snapshot()
        if not segment:
            self.last_candidate_raw = ""
            self.last_candidate_words = []
            self.last_candidate_span_start = self.capture.span_start_time()
            self.last_candidate_stats = None
            return ""
        cached = self._candidate_cache
        if cached is not None and cached[0] == start and cached[1] == end:
            return cached[2]
        raw, words = self._transcribe_span(segment)
        self.last_candidate_span_start = self.capture.span_start_time()
        self.last_candidate_raw = raw or ""
        self.last_candidate_words = words
        # The stats of THIS pass (issue #72, task v11d): stashed here rather than read from the
        # service later, because a wake-word pass on the SAME service could overwrite them
        # between this transcription and the guard that judges these words.
        self.last_candidate_stats = getattr(self.prompt_whisper, "last_stats", None)
        # The candidate is judged on the WHOLE transcript: her own words are not stripped out of
        # it first, because the stripping is a decision about a SOURCE and the source is exactly
        # what is still being decided (handoff 5.3: the user may repeat Voxa's words, and a
        # repetition stripped here can never be attributed afterwards).
        text = raw or ""
        self._candidate_cache = (start, end, text)
        self._candidate_text = text
        return text

    def _transcribe_span(self, segment: bytes) -> tuple[str, list[dict]]:
        """One ASR pass over a captured span, keeping word timings when the service reports them.

        The candidate pass and the turn prefix want the same audio transcribed once, with its
        words; a service that only returns text (the live ``WhisperService`` today) simply yields
        no timings, and nothing else changes.
        """
        hook = getattr(self.prompt_whisper, "transcribe_words", None)
        if hook is not None:
            try:
                found = hook(segment, self._prompt_hint)
                return str(found.get("text") or ""), list(found.get("words") or [])
            except Exception as exc:  # noqa: BLE001 - word-timed pass is optional, text is not
                logging.debug("word-timed pass failed: %s", exc)
        return self._transcribe(segment, self.prompt_whisper, hint=self._prompt_hint), []

    def promote_pinned(self, *, enqueue: bool = True, force: bool = False) -> list[Frame]:
        """Make the pinned span the beginning of the user turn, exactly once.

        The frames keep their sequence ids and are marked consumed, so the frames that arrive
        after the interruption are appended as the continuation of the SAME utterance instead
        of the span being transcribed again or the same audio queued twice. The words already
        recognised from exactly that audio become the turn's stable transcript prefix (handoff
        6.4: a stable prefix and a revisable suffix, never a second command from partial ASR),
        and only the audio after the span is transcribed from now on.

        ``enqueue=False`` is for a caller that drives the speech-pause rules itself (the hearing
        bench) and wants the frames back to feed them onward instead of putting them on the
        worker queue. Returns the promoted frames, oldest first, ids intact.

        Roadmap task 9 re-plan (f181): the live twin of the promote_wait. The endpoint
        evidence f178 already pushes here (:meth:`note_endpoint_evidence`, refreshed every
        frame by the hearing worker) now gates the PROMOTION too, not just the endpoint:
        while the joint double-talk suspect is open, the turn is in a suspect/duck state, or
        gated speech is still arriving, a never-completed pinned span is NOT handed over
        mid-speech - the call returns nothing and consumes nothing, and the same call hands
        the span over once when the suspect closes. A caller whose decision is already made
        (the accepted barge-in, the hard cap) passes ``force=True``: the wait never holds an
        accepted decision, and it never drops a span.
        """
        frames = self.capture.promote_pinned(
            joint_suspect=self._joint_suspect, turn_suspect=self._turn_suspect,
            more_speech_arriving=self._more_speech_arriving, force=force)
        if not frames:
            return frames
        for frame in frames:
            if enqueue:
                self._enqueue(frame.pcm, frame.level)
        with self._turn_lock:
            self._turn_prefix_bytes += sum(len(frame.pcm) for frame in frames)
            self._turn_prefix_text = f"{self._turn_prefix_text} {self._candidate_text}".strip()
            self._turn_prefix_words = [*self._turn_prefix_words, *self.last_candidate_words]
        return frames

    def consume_request(self) -> None:
        """The utterance just handed to ``on_prompt`` WAS the request, so every frame the
        capture path queued for it is spent (vx07).

        Without this the pin keeps every earlier utterance until the 120 s cap, so the next
        barge-in ``INTERRUPT`` promotes - and the candidate check re-transcribes - turns the
        user already asked and already got answers for, and she "interrupts herself" on
        answered speech. Marking them consumed starts the next pinned span at the first
        speech AFTER the request; frames captured while the microphone was closed (her own
        reply, a barge-in still being judged) are not part of the request and stay unconsumed,
        and a pinned span still owed to the record keeps its pin.
        """
        self.capture.consume_through(self._last_enqueued_seq)

    def promote_waiting(self) -> bool:
        """A pinned span still owed to the user turn or the record (f181): the promote_wait
        holds its handover while a shipped verdict is open; this says the span is waiting."""
        return self.capture.promote_waiting()

    def take_turn_prefix(self) -> tuple[str, int, list[dict]]:
        """Take the stable prefix of the turn in progress (empty when the turn started normally).

        Text, the number of audio bytes it already accounts for, and its word timings when the
        transcription service reported them. Taken once: the same prefix never heads two turns.
        """
        with self._turn_lock:
            prefix = (self._turn_prefix_text, self._turn_prefix_bytes, self._turn_prefix_words)
            self._turn_prefix_text = ""
            self._turn_prefix_bytes = 0
            self._turn_prefix_words = []
        return prefix

    def _run(self) -> None:
        """Keep :meth:`_listen` going until she is stopped or told goodbye.

        Issue #213: an error in one utterance used to end this thread, and with it her hearing,
        without a word to the user. The utterance is lost, the listening is not.
        """
        told = False
        while not self.stop_event.is_set():
            try:
                self._listen()
                return
            except Exception:  # noqa: BLE001 - one bad utterance must never end her hearing
                logging.exception("the listening loop failed on one utterance; listening again")
                self.waiting_for_prompt = self.keep_prompt
                self.take_turn_prefix()
                if not told:
                    told = True
                    with contextlib.suppress(Exception):
                        self.on_status("Something went wrong with that one - please say it again.")
                self.stop_event.wait(0.25)  # a lasting fault must not spin

    def _listen(self) -> None:
        while not self.stop_event.is_set():
            # Task vdict2 (issue #188 step 2): the previous segment's final pass is
            # done - the next utterance's live partial passes may run again.
            self._final_pass_pending.clear()
            keep = self.keep_prompt
            # Dictation mode never times out: the user keeps talking until they
            # say "stop dictating".
            idle_timeout = None if keep else (self.PROMPT_TIMEOUT_SECONDS if self.waiting_for_prompt else None)
            self._recognising = False
            segment = self._next_segment(idle_timeout)
            self._recognising = segment is not None
            # Re-read after the segment: a barge-in can arm the prompt state
            # while the user is mid-utterance, and that utterance must be the
            # prompt, not a wake-word candidate.
            waiting_for_prompt = self.waiting_for_prompt or self.keep_prompt
            if segment is None:
                if waiting_for_prompt and not self.stop_event.is_set():
                    self.on_status(f"Didn't catch that — say “{self.wake_word}” again.")
                self.waiting_for_prompt = False
                continue

            self.on_timing("speech_end")

            # Task vconv1 fix 1: a segment whose speech began inside the follow-up window is a
            # wake-word-free request, so the full transcription model hears it - the small wake
            # model stays for wake detection outside the window. Onset-based, so a sentence that
            # crosses the deadline is still heard by the accurate model (fix 3).
            followup_capture = self._onset_in_followup_window()

            if self.keep_prompt:
                # Task vdict2 (issue #188 step 2): the segment ended - the final pass
                # owns the model from here on. No new partial pass starts until it is
                # done, and the one already running has its result retired when it
                # lands (the final pass is newer).
                self._final_pass_pending.set()
                self._final_generation += 1

            prefix_text, prefix_bytes, _prefix_words = self.take_turn_prefix()
            prefixed = bool(prefix_text)
            # f189: the prompt this utterance will hand to on_prompt rides an accepted overlap only
            # when it began from a promoted span (prefixed). The f184 self-command hold skips it.
            self.turn_from_accepted_overlap = prefixed
            # She stopped for these words: the sentence is recognised once, as a whole. Joining the words that
            # stopped her to a second pass over the rest cut a word in two and lost what was said meanwhile (#231).
            interrupted = prefixed and waiting_for_prompt
            if prefixed and not interrupted:
                # The turn began with audio promoted out of the capture ring: its words were
                # already recognised once, from exactly that audio, at the moment the interruption
                # was accepted. Only the audio that arrived AFTER the span is transcribed here,
                # so the user's words reach the request once - not twice, and not not at all
                # (handoff 6.4: a stable transcript prefix and a revisable suffix).
                tail = segment[prefix_bytes:] if len(segment) >= prefix_bytes else b""
                whisper = self.prompt_whisper if waiting_for_prompt else self.wake_whisper
                tail_raw = self._transcribe(
                    tail,
                    whisper,
                    hint=self._prompt_hint if waiting_for_prompt else f"{self.wake_word.strip().capitalize()}.",
                    hotwords="" if waiting_for_prompt else self.wake_word.strip().capitalize(),
                ) if tail else ""
                tail_text = (self._filter_own_speech(tail_raw, confirmed_user=True)
                             or "") if tail_raw else ""
                text = f"{prefix_text} {tail_text}".strip()
            elif (not self.early_final_pass and self._early_text is not None
                    and not followup_capture and not interrupted):
                text = self._early_text
            else:
                # Task vconv1 fix 1: inside an open follow-up window the full transcription
                # model reads the segment; the small wake model stays outside the window.
                full_model = waiting_for_prompt or followup_capture
                whisper = self.prompt_whisper if full_model else self.wake_whisper
                hint = self._prompt_hint if full_model else f"{self.wake_word.strip().capitalize()}."
                hotwords = "" if full_model else self.wake_word.strip().capitalize()
                cached = None
                if whisper is self.prompt_whisper:
                    cached = self._take_pause_transcription(
                        segment, self.prompt_language or self.language, hint
                    )
                # The pause pass is a cache keyed on the exact audio: a miss simply
                # falls through to the final pass over the whole utterance.
                dictation_final = self.keep_prompt and whisper is self.prompt_whisper
                final_started = time.perf_counter()
                text = (cached if cached is not None
                        else self._transcribe(segment, whisper, hint=hint, hotwords=hotwords))
                if dictation_final:
                    # Task vdict2 step 3 (issue #188): the field report's 1.4-8.5 s
                    # outliers were final passes waiting behind the live partials;
                    # the per-segment wall time now lands in barge.log, timings only.
                    _trace_dictation_final(time.perf_counter() - final_started)
                if interrupted:
                    text = (self._filter_own_speech(text, confirmed_user=True) if text else "") or prefix_text
            if not text:
                continue
            self.on_timing("transcribed")
            self.last_heard = text
            if not prefixed:
                filtered = self._filter_own_speech(text)
                if filtered is None:
                    continue
                text = filtered
                if not text:
                    continue
            if self.stop_event.is_set():
                break

            if not self.keep_prompt:
                exit_kind = detect_exit_phrase(text, self.wake_word)
                if (exit_kind == "goodbye" and not (waiting_for_prompt or followup_capture or prefixed)
                        and detect_addressed_exit_phrase(text, self.wake_word) is None):
                    # Issue #212: "Bye." from the room, the television or Whisper's own imagination
                    # is not said to her. Without her name it goes on as ordinary speech; the wake
                    # check below still finds a name that only the accurate model hears.
                    exit_kind = None
                if exit_kind is not None:
                    # The user is ending things: abandon any in-flight prompt and
                    # either go back to waiting for the wake word (cancel) or
                    # leave conversation mode entirely (goodbye — the caller stops
                    # us when it hears that).
                    self.waiting_for_prompt = False
                    if not self.stop_event.is_set():
                        self.on_exit(exit_kind)
                    if exit_kind == "goodbye":
                        break
                    continue
                if is_pause_mishearing(text):
                    # Task vfix1c case C: "Voxa, pause" mis-heard as a short rhyme shape
                    # ("Box of paws."). Hand the heard text to the prompt path — the
                    # window pauses on exactly this text. Checked BEFORE the wake path:
                    # a fuzzy wake match would otherwise deliver only "of paws".
                    if self.stop_event.is_set():
                        break
                    self.on_prompt(text)
                    continue

            if not waiting_for_prompt:
                # Task vfix3: a near-name only wakes her when what follows reads as a
                # request; narration that merely sounds like her name is ignored.
                remainder = strip_addressed_wake(text, self.wake_word)
                # The fast model has already proved this request is addressed to
                # Voxa. Acknowledge it before the slower accuracy pass so the UI
                # reacts immediately instead of appearing stuck in transcription.
                if remainder is not None and not self._woken_early:
                    self._woken_early = True
                    self.on_woken()
                # A command spoken immediately after the wake word is one audio
                # segment.  Verify a tiny-model miss, or refine the command it
                # found, using the accurate prompt model without asking the user
                # to pause and repeat themselves.
                # A destination-qualified dictation request is already
                # unambiguous. Avoid a second, slower transcription pass so
                # "Voxa, start dictation in Pluma" reacts like bare dictation.
                # An in-window follow-up already used the full model above.
                # Re-running wake detection here can transcribe it twice more
                # and replace a valid question with a wake-biased guess.
                # A promoted prefix only transcribed the tail, so keep its
                # existing whole-utterance verification.
                already_full = followup_capture and not prefixed
                if not already_full and (remainder is None or (remainder and not is_start_dictation(remainder))):
                    text, remainder = self._refine_wake_utterance(segment, text, remainder)
                    self.last_heard = text
                    if remainder and detect_exit_phrase(remainder) == "goodbye":
                        self.on_exit("goodbye")
                        break
                if remainder is None:
                    # Issue #72, task v11e: a pause must never cut the wake word off its
                    # request. When a previous utterance that HELD the wake word was
                    # endpointed and this next segment follows within a short gap, the two
                    # are ONE turn: the first segment (carrying "Voxa") is joined onto this
                    # fragment, not dropped. This is the h-pause shape
                    # ("voxa open the map for walking directions" | pause | "to the library…").
                    joined = self._join_recent_turn(text, time.monotonic())
                    if joined is not None:
                        text = joined
                        remainder = strip_wake_word(text, self.wake_word)
                        self.last_heard = text
                if remainder is None:
                    # Task vdict3 (issue #188 cause 4, #87 regression): in conversation
                    # mode ONE request needs no wake word - a whole-utterance dictation
                    # start ("start dictation", "dictation", "start dictation in Pluma"),
                    # exact phrase only and punctuation-insensitive; nothing else is
                    # wake-word-free. Paused (#136) stays wake-word-only, so the pause
                    # state is checked here rather than left to the window's prompt gate.
                    if (is_start_dictation(text)
                            and not (self.is_paused is not None and self.is_paused())):
                        if self.stop_event.is_set():
                            break
                        if self.on_wakeless_dictation is not None:
                            self.on_wakeless_dictation(text)
                        self.on_prompt(text)
                        continue
                    # No wake word: accept it as a follow-up only when its speech began INSIDE
                    # the follow-up window - onset-based (task vconv1 fix 3), so a sentence that
                    # crosses the deadline is still heard - it is clearly addressed to Voxa (at
                    # least two words and a routed call, continuation or question), and it is not
                    # a monologue or narration about her. The first accepted follow-up clears the
                    # window.
                    if (
                        self._onset_in_followup_window()
                        and len(text.split()) >= 2
                        and is_followup(text)
                        and not followup_needs_wake(text)
                    ):
                        self.followup_deadline = None
                        self.followup_started = None
                        if self.stop_event.is_set():
                            break
                        self.on_prompt(text)
                    elif self.on_ignored is not None:
                        # Heard, but no wake word found: reported so a missed "Voxa, …" can be explained.
                        with contextlib.suppress(Exception):
                            self.on_ignored(text, segment)
                    continue
                if self.stop_event.is_set():
                    break
                # A woken utterance is the base of a possible pause-joined turn: remember it
                # (and its end) so a fragment that follows within the gap reuses its wake word.
                self._recent_wake_turn = (text, time.monotonic())
                if not self._woken_early:
                    self._woken_early = True
                    self.on_woken()
                if remainder:
                    self.on_prompt(remainder)
                else:
                    self.on_status("Listening for your request…")
                    self.waiting_for_prompt = True
            else:
                if self.stop_event.is_set():
                    break
                self.on_prompt(text)
                # While dictating the next utterance is a prompt too; otherwise
                # we go back to waiting for the wake word.
                self.waiting_for_prompt = self.keep_prompt
