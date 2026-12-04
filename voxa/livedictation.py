"""Dictation that types while the user is still talking, then corrects the sentence.

rhY 2026-12-04: "dictation [must] start instantly, and then just fix the sentence after
the fact with contextual clues". Whisper re-reads the growing utterance every ~0.7 s
(``on_partial`` in dictation.segment_stream). A word is typed as soon as two passes in a
row agree on it (the usual local-agreement rule for streaming Whisper: the newest word is
still changing, the ones before it have settled). When the utterance ends, the final pass
reads the whole sentence with full context; the typed text is backspaced to where it
first differs and the corrected rest is typed.

Pure logic: ``type_text`` and ``erase`` are injected, so tests need no display and the
window can run them on one serial worker (keystrokes must never interleave).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable

from .agent.spoken_text import _SEND, _STOP, _UNDO, format_dictation

#: Phrases that are commands while dictating. Words that could still become one of them
#: are never typed early: "stop" might be the start of "stop dictating".
CONTROL_PHRASES = tuple(sorted(_STOP | _UNDO | _SEND))


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class LiveDictation:
    """Types settled words of the utterance in progress; corrects them at its end."""

    def __init__(
        self,
        type_text: Callable[[str], None],
        erase: Callable[[int], None],
        wake_word: str = "",
    ) -> None:
        self._type = type_text
        self._erase = erase
        self._wake = _norm(wake_word)
        self._lock = threading.Lock()
        self.typed = ""  # what this utterance has put on screen so far
        self._previous: list[str] = []

    def _could_be_control(self, words: list[str]) -> bool:
        said = " ".join(_norm(w) for w in words).strip()
        if not said:
            return True
        if self._wake and said.split()[0] == self._wake:
            return True  # "Voxa ..." while dictating is a command, never text
        return any(phrase.startswith(said) or said.startswith(phrase) for phrase in CONTROL_PHRASES)

    def partial(self, text: str) -> str:
        """A pass over the utterance so far. Types the newly agreed words; returns them."""
        words = text.split()
        with self._lock:
            agreed = 0
            for old, new in zip(self._previous, words, strict=False):
                if _norm(old) != _norm(new):
                    break
                agreed += 1
            self._previous = words
            if agreed == 0 or self._could_be_control(words[:agreed]):
                return ""
            target = format_dictation(" ".join(words[:agreed]))
            if not target.startswith(self.typed):
                return ""  # a settled word changed its form: the final pass fixes it
            added = target[len(self.typed):]
            if added:
                self._type(added)
                self.typed = target
            return added

    def final(self, text: str) -> str:
        """The utterance ended with ``text``: make the screen say exactly that, once."""
        target = format_dictation(text)
        with self._lock:
            keep = _common_prefix_len(self.typed, target)
            if len(self.typed) > keep:
                self._erase(len(self.typed) - keep)
            if target[keep:]:
                self._type(target[keep:])
            self.typed = ""
            self._previous = []
        return target

    def discard(self) -> int:
        """The utterance was a command ("stop dictating"): take back what it typed."""
        with self._lock:
            count = len(self.typed)
            if count:
                self._erase(count)
            self.typed = ""
            self._previous = []
        return count


class LiveDictationSession:
    """One dictation run: LiveDictation on a single keystroke worker, so typing from the
    partial passes and the final pass never interleaves, and the window thread never waits."""

    def __init__(
        self,
        type_text: Callable[[str], None],
        erase: Callable[[int], None],
        wake_word: str = "",
        on_error: Callable[[Exception], None] = lambda exc: None,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.live = LiveDictation(type_text, erase, wake_word)
        self._on_error = on_error
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-dictation")
        self._closed = False

    def _submit(self, method: Callable[..., object], *args: object) -> None:
        if self._closed:
            return

        def run() -> None:
            try:
                method(*args)
            except Exception as exc:  # noqa: BLE001 - another program's window; report, never crash
                self._on_error(exc)

        self._worker.submit(run)

    def partial(self, text: str) -> None:
        self._submit(self.live.partial, text)

    def final(self, text: str) -> None:
        self._submit(self.live.final, text)

    def discard(self) -> None:
        self._submit(self.live.discard)

    def close(self) -> None:
        """No new work; what is queued (the last sentence's correction) still runs."""
        self._closed = True
        self._worker.shutdown(wait=False)
