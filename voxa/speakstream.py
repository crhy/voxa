"""Speak while the model is still writing.

Voxa used to wait for the whole answer before saying a word. :class:`SentenceFeeder` receives the reply as it
streams in and hands back complete sentences as soon as they exist, so the first sentence can be spoken while
the rest is still being written. Pure Python: the window owns the queue and the speech engine.
"""

from __future__ import annotations

import re
import unicodedata

# A sentence ends at . ! ? (optionally followed by a closing quote or bracket) and then whitespace.
# "…" and "..." are pauses, not sentence ends, so they are handled separately (never a break).
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
# CJK sentences end at 。！？｡ with no following space.
_CJK_SENTENCE_END = re.compile(r"[。！？｡]+[\"'”’)\]]*")
# Models that write their working first: their stream must not be read aloud until the answer is known.
_THINKING_MODEL = re.compile(r"qwen3|qwq|deepseek-r1|\br1\b|think|reason|gpt-oss|magistral", re.IGNORECASE)

# A "." is NOT a sentence end when it belongs to an abbreviation or title, a single-letter initial
# ("J. R. R. Tolkien", "U.S. Army"), "e.g."/"i.e.", a list marker ("1. Install it."), or a time
# ("3:30 p.m."). The cases below mirror scorbo2/TalkWithMe's splitter (MIT); one test per case.
_ABBREVIATIONS = frozenset(
    """dr mr mrs ms mz prof st sr jr capt maj gen col sgt lt cm col approx vs etc ie eg et al
    inc ltd co corp no fig rev ref sen rep gov rep supt det sgt maj a.m p.m am pm mt st""".split()
)
# An optional run of closing punctuation/quotes that can follow a sentence end.
_TRAILING_CLOSERS = "\"'”’)\\]}"
# vx10: a chunk that says nothing but a citation, punctuation or an emoji is dropped, never spoken.
_SOURCE_TAG = re.compile(r"\(\s*[\w./-]*\.\w{1,6}\s*:\s*\d+(?:[-,]\s*\d+)*\s*\)")

FIRST_CHUNK_MIN_CHARS = 20   # do not start on a two-word fragment such as "Sure."
LATER_CHUNK_MIN_CHARS = 60   # later chunks are a sentence or two, so playback is not chopped up
CJK_CHUNK_MIN_CHARS = 20     # CJK sentences are dense: 20 characters is already a full sentence
FIRST_CLAUSE_MIN_PENDING = 45  # only hunt for a clause break once this much text has arrived
FIRST_CLAUSE_MIN_PIECE = 25    # the early piece must still be long enough to be worth speaking
CJK_CLAUSE_MIN_CHARS = 12      # space-less CJK may start at 、or ，after this many characters

_SPACED_CLAUSE_BREAKS = (", ", "; ", ": ", " — ")
_CJK_CLAUSE_BREAKS = ("、", "，")


def _last_clause_cut(pending: str, breaks: tuple[str, ...], min_piece: int) -> int:
    """Latest position after which the text can be cut at a clause break, or 0.

    The cut sits after the break's punctuation (before any trailing space), so pieces
    joined back with a space (or nothing, for CJK) rebuild the text exactly.
    """
    cut = 0
    for br in breaks:
        start = 0
        while True:
            index = pending.find(br, start)
            if index < 0:
                break
            candidate = index + len(br.rstrip())
            if candidate >= min_piece and candidate > cut:
                cut = candidate
            start = index + 1
    return cut


# vx19: the first spoken piece of a reply is its FIRST CLAUSE - cut at the first
# comma/conjunction whose clause is a speakable 3..8 words, so Maggie starts talking
# the moment the reply has a beginning instead of waiting for a whole sentence.
_FIRST_CLAUSE_MIN_WORDS = 3
_FIRST_CLAUSE_MAX_WORDS = 8
_CLAUSE_CONJUNCTIONS = ("and", "but", "so", "because", "when", "while", "or", "then")


def _first_clause_cut(pending: str) -> int:
    """Cut position after the first comma/conjunction whose clause is 3..8 words; 0 for none."""
    candidates: list[int] = []
    for punctuation in (",", ";"):
        start = 0
        while True:
            index = pending.find(punctuation, start)
            if index < 0:
                break
            start = index + 1
            if index + 1 < len(pending) and pending[index - 1].isdigit() and pending[index + 1].isdigit():
                continue  # a thousands comma ("1,000 items") is not a clause break
            candidates.append(index + 1)
    start = 0
    while True:
        index = pending.find(": ", start)
        if index < 0:
            break
        start = index + 1
        candidates.append(index + 1)  # "Note: here it is" - the colon ends the clause
    for match in re.finditer(r"\b(" + "|".join(_CLAUSE_CONJUNCTIONS) + r")\b", pending, re.IGNORECASE):
        candidates.append(match.start())
    for position in sorted(candidates):
        words = pending[:position].split()
        if len(words) < _FIRST_CLAUSE_MIN_WORDS:
            continue
        # the FIRST break whose clause is speakable decides; one that swallows a whole
        # paragraph (9+ words) waits for the sentence instead of butchering it.
        return position if len(words) <= _FIRST_CLAUSE_MAX_WORDS else 0
    return 0


def _is_real_period_end(pending: str, run_start: int) -> bool:
    """True when a lone '.' at ``run_start`` really ends a sentence (not an abbreviation etc.)."""
    prev = pending[run_start - 1] if run_start else ""
    nxt = pending[run_start + 1] if run_start + 1 < len(pending) else ""
    if prev == "." or nxt == ".":  # part of an ellipsis or a dotted acronym continuation
        return False
    if prev.isdigit() and nxt.isdigit():  # a decimal or version, e.g. 3.5, 11.26.4
        return False
    # A single letter before the dot, standing alone or continuing an acronym: J. R. R., U.S.
    letter = re.search(r"([A-Za-z])$", pending[:run_start])
    if letter:
        before = run_start - 1
        if before <= 0 or pending[before - 1].isspace() or pending[before - 1] == ".":
            return False
    # A whole abbreviation/title word: Dr., Mr., Mrs., etc., e.g., a.m., p.m.
    head = re.findall(r"[A-Za-z]+", pending[max(0, run_start - 12):run_start])
    if head:
        last = head[-1].lower()
        two = "".join(h.lower() for h in head[-2:])
        if last in _ABBREVIATIONS or two in _ABBREVIATIONS:
            return False
    # A numbered-list marker at the start of a line ("1. Install it."), never a sentence end.
    marker = re.search(r"(\d+)$", pending[:run_start])
    if marker:
        start = marker.start()
        if start == 0 or pending[start - 1].isspace() or pending[start - 1] in "([{":
            return False
    return True


def _iter_sentence_ends(pending: str):
    """Yield the index just after every genuine sentence end in ``pending``."""
    index, n = 0, len(pending)
    while index < n:
        if pending[index] in ".!?":
            run_start = index
            while index < n and pending[index] in ".!?":
                index += 1
            run_end = index
            while index < n and pending[index] in _TRAILING_CLOSERS:
                index += 1
            if index < n and not pending[index].isspace():
                continue  # the run is mid-word (a decimal, a URL, a domain): not a sentence end
            has_mark = any(c in "!?" for c in pending[run_start:run_end])
            if has_mark or (run_end - run_start == 1 and _is_real_period_end(pending, run_start)):
                yield index
        elif pending[index] == "…":
            index += 1  # an ellipsis is a pause, never a sentence end
        else:
            index += 1


def _piece_speakable(piece: str) -> bool:
    """False when a piece has no letters/digits once a source tag is removed (emoji are symbols)."""
    return any(unicodedata.category(c) in ("Ll", "Lu", "Lt", "Lo", "Nd") for c in _SOURCE_TAG.sub("", piece))


def is_thinking_model(name: str) -> bool:
    return bool(_THINKING_MODEL.search(name or ""))


def looks_like_reasoning(text: str) -> bool:
    """True when the stream so far contains a scratchpad marker."""
    return "<think" in text or "</think>" in text


class SentenceFeeder:
    """Accumulates streamed text and releases it in speakable pieces."""

    def __init__(self) -> None:
        self._text = ""
        self._taken = 0
        self.released_any = False

    @property
    def spoken_chars(self) -> int:
        return self._taken

    def feed(self, chunk: str) -> list[str]:
        """Add streamed text; return the complete sentences that are now ready (possibly none)."""
        self._text += chunk
        return self._release(final=False)

    def finish(self, full_text: str | None = None) -> list[str]:
        """The answer is complete: return everything not yet released.

        ``full_text`` replaces the accumulated text when given (the cleaned final answer). If what was already
        released is not a prefix of it, only the part after the released length is returned.
        """
        if full_text is not None:
            self._text = full_text
            self._taken = min(self._taken, len(self._text))
        return self._release(final=True)

    def _release(self, final: bool) -> list[str]:
        pending = self._text[self._taken:]
        if final:
            cut = len(pending)
        else:
            cut = 0
            minimum = LATER_CHUNK_MIN_CHARS if self.released_any else FIRST_CHUNK_MIN_CHARS
            for end in _iter_sentence_ends(pending):
                if end >= minimum:
                    cut = max(cut, end)
            for match in _CJK_SENTENCE_END.finditer(pending):
                cminimum = CJK_CHUNK_MIN_CHARS if self.released_any else 0
                if match.end() >= cminimum:
                    cut = max(cut, match.end())
            if not self.released_any and cut == 0:  # nothing long enough ended yet (a short "¡Claro!" does not count)
                # vx19 (rhY: her answer must be audible the moment it exists): the FIRST
                # piece is the first clause - cut at the first comma/conjunction whose
                # clause is a speakable 3..8 words, without waiting for more text.
                cut = _first_clause_cut(pending)
                if cut == 0 and len(pending) >= FIRST_CLAUSE_MIN_PENDING:
                    cut = _last_clause_cut(pending, _SPACED_CLAUSE_BREAKS + _CJK_CLAUSE_BREAKS, FIRST_CLAUSE_MIN_PIECE)
                if cut == 0 and " " not in pending and len(pending) >= CJK_CLAUSE_MIN_CHARS:
                    cut = _last_clause_cut(pending, _CJK_CLAUSE_BREAKS, CJK_CLAUSE_MIN_CHARS)
        if cut <= 0:
            return []
        piece = pending[:cut].strip()
        self._taken += cut
        if not piece:
            return []
        if not _piece_speakable(piece):
            # A chunk with only punctuation, a source tag or an emoji has nothing to say: consume
            # it so it is not repeated, but never hand it to the voice.
            return []
        self.released_any = True
        return [piece]
