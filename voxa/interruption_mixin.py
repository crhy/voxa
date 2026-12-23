"""Being talked over (#227, #228): she stops at once, and holds the rest of her answer until she knows why.

The first loud sound stops her, before any word is recognised. It can be the user, or a cough or a door.

- The user says something: the rest is dropped, the model stops writing, and she remembers of that answer only
  what was really heard. Earlier answers stay as they are.
- Nobody says anything, or only "mm-hm" (#229): she carries on, from the start of the clause she was cut off in.

MainWindow inherits this; it uses only MainWindow state.
"""

from __future__ import annotations

import re
import time

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib  # noqa: E402

from .bargectl import _has_interrupt_words, is_acknowledgement  # noqa: E402
from .conversation import strip_wake_word  # noqa: E402
from .speakstream import SentenceFeeder  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402

# Quiet for this long after she stopped means nobody wanted the floor.
RESUME_AFTER_SECONDS = 1.2
# "Um…" is somebody looking for words: she waits this much longer.
HESITATION_SECONDS = 2.0
_CHECK_MS = 200
# After this many stops for nothing in one answer, only recognised words stop her. Otherwise a noisy room, or her
# own voice where the echo is not removed well, would make her stop and start for ever.
MAX_FALSE_STOPS = 2

# A clause ends at its punctuation when a space follows, or anywhere after the marks of languages without spaces.
_CLAUSE_END = re.compile(r"[.!?;:,…][\"'”’)\]]*\s+|\s[—–-]\s+|[。！？；：，、]")
# Chinese and Japanese write no spaces between words, so there every sign counts by itself.
_UNIT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]|[^\s\u3040-\u30ff\u3400-\u9fff]+")
_NO_SPACES = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_LETTERS_PER_WORD = 4.5


class SpokenPiece:
    """The text she is saying now, with each word's start and end when the voice reports them."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.words: list[tuple[str, float, float]] = []

    def note_words(self, words) -> None:
        self.words.extend((str(word), float(start), float(start) + float(length)) for word, start, length in words)

    def split(self, seconds: float, rate: int) -> tuple[int, int]:
        """Where her voice stopped after ``seconds``, and where to pick up again: two positions in the text."""
        if not self.words:
            stopped = self._position(seconds * rate / 60 * _LETTERS_PER_WORD)
            return stopped, self._clause_start(stopped)
        # A word that has started was heard. One that was cut short is said again, with its clause.
        started = sum(_size(word) for word, start, _end in self.words if start < seconds)
        finished = sum(_size(word) for word, _start, end in self.words if end <= seconds)
        return self._position(started), self._clause_start(self._position(finished))

    def _position(self, letters: float) -> int:
        """The end of the last word that fits in this many spoken letters."""
        position, gone = 0, 0.0
        for unit in _UNIT.finditer(self.text):
            gone += _size(unit.group())
            if gone > letters + 0.01:
                break
            position = unit.end()
        return position

    def _clause_start(self, stopped: int) -> int:
        start = 0
        for end in _CLAUSE_END.finditer(self.text):
            if len(self.text[: end.end()].rstrip()) > stopped:
                break
            start = end.end()
        return start


def _size(word: str) -> float:
    """How long a word takes to say, in letters. One sign of Chinese or Japanese takes as long as a syllable."""
    return sum(2.5 if _NO_SPACES.match(letter) else 1.0 for letter in word if letter.isalnum())


class InterruptionMixin:
    # What she is saying right now, or None. Set where a piece starts to play.
    _speaking: SpokenPiece | None = None
    # The answer being spoken while the model still writes it, or the answer being held.
    _early: dict | None = None
    # She was stopped at a question of her own, so "yeah" is the answer to it.
    _cut_question = False

    def _new_reply_state(self, generation: int) -> dict:
        """The bookkeeping of one answer spoken in pieces."""
        return {
            "next": None,
            "next_text": "",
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
            # runtime guard in the feed still catches it before speech starts.
            "disabled": False,
            "token": None,
            "reply_id": None,
            # vx12 (rhY 2026-12-04): ONE reply, ONE voice at ONE rate, captured here.
            "rate": self.settings.tts_rate,
            "voice": self._reply_voice(),
            "said": [],  # the text that was heard completely
            "cut_off": "",  # heard too, but said again if she carries on
            "answer": None,  # the whole answer, once it is in the conversation's memory
            "held": False,
            "quiet_since": 0.0,
            "false_stops": 0,
        }

    def _stop_for_user(self, *, words_judged: bool) -> int:
        """Stop speaking, hold the rest of the answer, and open the microphone with what was already said into it.

        Returns how many stored frames of the user's voice were handed over.
        """
        seconds = self.speech.position()
        # ``SpeechService.stop()`` never fires the done callback, so the end of the reply is noted here.
        self.own_speech.finished()
        self.speech.stop()
        self._hold_reply(seconds)
        self._live_reset()
        # Before the reply is closed, because closing it lets go of the stored sound (#231).
        frames = self.conversation.give_floor(words_judged=words_judged) if self.conversation is not None else 0
        self._note_reply_end()
        self._turn.yield_turn(self.speech, spoken_reply="", played_words=())
        return frames

    def _stopped_in_vain(self) -> bool:
        """Sounds that were nobody's words have stopped this answer often enough."""
        return self._early is not None and self._early.get("false_stops", 0) >= MAX_FALSE_STOPS

    def _hold_reply(self, seconds: float) -> None:
        """Keep everything she had not said yet, starting with the clause she was cut off in."""
        piece, self._speaking = self._speaking, None
        state = self._early
        if state is not None and state["generation"] != self._query_generation:
            if state["next"] is not None:
                state["next"].discard()
            state = self._early = None  # left over from an older question
        if state is None:
            if piece is None:
                return
            # An answer spoken in one go, such as a tool's result.
            state = self._early = self._new_reply_state(self._query_generation)
            state["finished"], state["answer"] = True, piece.text
        left = []
        self._cut_question = "?" in " ".join([*state["said"][-1:], piece.text if piece is not None else ""])
        if piece is not None:
            stopped, again = piece.split(seconds, state["rate"])
            state["said"].append(piece.text[:again])
            state["cut_off"] = piece.text[again:stopped]
            left.append(piece.text[again:])
        if state["next"] is not None:
            state["next"].discard()
            left.append(state["next_text"])
        state["next"], state["next_text"] = None, ""
        state["queue"][:0] = left
        state["playing"] = state["started"] = False
        state["held"], state["quiet_since"] = True, time.monotonic()
        GLib.timeout_add(_CHECK_MS, self._held_reply_tick, state)

    def _held_reply_tick(self, state: dict) -> bool:
        """Carry on once it stayed quiet. Runs every 200 ms while an answer is held."""
        if self._early is not state or not state["held"]:
            return False
        now = time.monotonic()
        if self.conversation is not None and self.conversation.hearing_someone():
            state["quiet_since"] = max(now, state["quiet_since"])
        elif now - state["quiet_since"] >= RESUME_AFTER_SECONDS:
            # One turn of the main loop later, so words that were recognised just now are read first.
            idle(self._resume_reply, state)
            return False
        return True

    def _resume_reply(self, state: dict) -> None:
        if self._early is not state or not state["held"]:
            return
        if (self.conversation is None or not self.conversation_active or self.assistant.is_paused
                or state["generation"] != self._query_generation):
            self._let_go_of_reply()
            return
        self._barge_trace("carry-on", pieces=len(state["queue"]))
        state["held"], state["cut_off"] = False, ""
        state["false_stops"] += 1
        self._cut_question = False
        self.conversation.waiting_for_prompt = False
        if state["finished"] and not any(text.strip() for text in state["queue"]):
            self._early = None
            self._on_conversation_speech_done()
            return
        self.assistant.prompt_accepted(self.assistant.token())  # the state she speaks from
        self._early_speech_pump()

    def _let_go_of_reply(self) -> None:
        """The user took the floor: drop the held answer, and remember only what was heard of it."""
        state = self._early
        if state is None or not state.get("held"):
            return
        self._early = None
        heard = " ".join(text.strip() for text in (*state["said"], state["cut_off"]) if text.strip())
        if self._query.pending_user_generation == state["generation"]:
            # The model is still writing: nobody will hear it.
            self.query_cancel.set()
            self._query_generation += 1
            self._query.pending_user_generation = None
            self._query.finish_action_record(state["generation"], speech=heard, detail="interrupted")
            self._end_query_task("cancelled")
            self.ask_button.set_sensitive(True)
            self._conversation_history.answer_interrupted(heard)
        elif state["answer"]:
            self._conversation_history.answer_interrupted(heard, state["answer"])

    def _only_a_sound(self, heard: str) -> bool:
        """What the user said while she holds an answer. True when it takes the floor from nobody."""
        state = self._early
        if state is None or not state.get("held"):
            return False
        if is_acknowledgement(heard) and not self._cut_question:
            self._resume_reply(state)
            return True
        wake_word = self.settings.wake_word
        if strip_wake_word(heard, wake_word) is None and not _has_interrupt_words(heard, "", wake_word):
            self.conversation.arm_prompt()
            state["quiet_since"] = time.monotonic() + HESITATION_SECONDS
            return True
        self._let_go_of_reply()
        return False
