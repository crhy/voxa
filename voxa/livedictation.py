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

#: Long additions are typed in chunks of this many characters (issue #174): every chunk
#: that lands advances ``typed``, so a timeout can never cost more than the chunk in
#: flight and the next pass never re-types what is already on screen.
_TYPE_CHUNK = 64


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
        self._reset()

    def _reset(self) -> None:
        # The streaming cursor skips an unknown chunk to avoid duplicating it.
        # Only successful writes and reported counts contribute to the erase
        # budget. Later writes cannot prove that a previous chunk landed.
        self.typed = ""
        self._previous: list[str] = []
        self._confirmed = 0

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
                self._type_added(added, target)
            return added

    def _type_added(self, added: str, target: str) -> None:
        """Type ``added`` in chunks, advancing ``typed`` as each chunk lands.

        Issue #174: one long ``xdotool type`` run could time out after typing
        part of its text, leaving ``typed`` stale so the next pass re-typed
        what was already on screen. Chunks bound the loss, and the deadline in
        :func:`voxa.agent.tools.typing.type_text` scales with the text so slow
        runs are not cut off mid-word. A failure with a count advances both
        the cursor and the erase budget by that count. Otherwise only the
        cursor advances. An unmeasured fragment may need manual cleanup.
        """
        pos = len(self.typed)
        for start in range(0, len(added), _TYPE_CHUNK):
            chunk = added[start:start + _TYPE_CHUNK]
            try:
                self._type(chunk)
            except Exception as exc:
                landed = getattr(exc, "landed", None)
                if isinstance(landed, int):
                    landed = max(0, min(landed, len(chunk)))
                    self._confirmed += landed
                    self.typed = target[:pos + landed]
                else:
                    self.typed = target[:pos + len(chunk)]
                raise
            pos += len(chunk)
            self.typed = target[:pos]
            self._confirmed += len(chunk)

    def final(self, text: str) -> str:
        """Correct the utterance without erasing any unverified characters."""
        target = format_dictation(text)
        with self._lock:
            try:
                # With a gap, the cursor no longer describes the screen. Rebuild
                # only as far back as the minimum number of inserted characters.
                keep = _common_prefix_len(self.typed, target) if self._confirmed == len(self.typed) else 0
                if self._confirmed > keep:
                    self._erase(self._confirmed - keep)
                if target[keep:]:
                    self._type(target[keep:])
            finally:
                self._reset()
        return target

    def discard(self) -> int:
        """Take back only the proven keystrokes of a spoken command."""
        with self._lock:
            count = self._confirmed
            try:
                if count:
                    self._erase(count)
            finally:
                self._reset()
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

    def final(self, text: str, on_success: Callable[[], None] | None = None) -> None:
        """Correct the live sentence; ``on_success`` runs only once that correction landed."""
        if on_success is None:
            self._submit(self.live.final, text)
            return

        def run() -> None:
            self.live.final(text)  # a failure here propagates: on_success never runs
            on_success()

        self._submit(run)

    def edit(self, action: Callable[[], None]) -> None:
        """Run a non-typing dictation edit (an undo's backspace) on the same worker,
        so it never interleaves with the partial passes and the final correction."""
        self._submit(action)

    def discard(self) -> None:
        self._submit(self.live.discard)

    def close(self) -> None:
        """No new work; what is queued (the last sentence's correction) still runs."""
        self._closed = True
        self._worker.shutdown(wait=False)
