"""Decide whether a loud sound in the microphone is the user interrupting.

Pure and model-free: word overlap for the own-voice check, and a gate that
works from sound levels alone before any transcription exists.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

OWN_VOICE_OVERLAP = 0.6
BASELINE_ALPHA = 0.05
SETTLED_SAMPLES = 20
WINDOW = 8
# Energy cross-check (task v17): while she speaks, a barge-in must also tower this much over the
# echo her own playback produces at the mic; the echo gain is the median of this many mic/ref ticks.
ECHO_FLOOR_RATIO = 2.0
ECHO_LEARN = 40


def _words(text: str) -> list[str]:
    return [word for word in re.findall(r"[^\W\d_]+", text.lower()) if len(word) >= 2]


def overlap(heard: str, speaking: str) -> float:
    """Fraction of the words in `heard` (lower-cased, punctuation stripped,
    words of 2+ letters) that also occur in `speaking`; 0.0 when `heard` has
    no such words."""
    heard_words = _words(heard)
    if not heard_words:
        return 0.0
    speaking_words = set(_words(speaking))
    hits = sum(1 for word in heard_words if word in speaking_words)
    return hits / len(heard_words)


STOP_WORDS = frozenset({"stop", "wait", "voxa", "cancel", "pause", "quiet", "enough", "no", "hey", "silence", "shush"})


def _letters(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def sounds_like(heard: str, spoken: str) -> float:
    """How closely `heard` matches some stretch of `spoken`, letter by letter (0..1).

    Whisper often mishears Voxa's own voice into different WORDS that keep most of the LETTERS
    ("BLC doesn't seem to be open" came back as "Bmc, done, themes"), so words alone cannot tell
    her voice from a person's.
    """
    h, s = _letters(heard), _letters(spoken)
    if not h or not s:
        return 0.0
    if len(s) <= len(h):
        return SequenceMatcher(None, h, s).ratio()
    best = 0.0
    step = max(1, len(h) // 4)
    for width in (len(h), int(len(h) * 1.3) + 1):
        for start in range(0, max(1, len(s) - width + 1), step):
            best = max(best, SequenceMatcher(None, h, s[start:start + width]).ratio())
    return best


OWN_VOICE_SOUND = 0.5
# Words other than interrupt words that are mostly hers mark an echo; with fewer than four of them
# the letters must match closely too.
ECHO_REST_OVERLAP = 0.75
ECHO_REST_SOUND = 0.75

# Misrecognition tolerance (traced 30 November: "I am Voxa" -> "I am blocked out", "The Holocaust
# killed about 6 million Jews" -> "The whole talk feels about thickness"). After folding letters to
# sound-alikes the echo keeps this much of the string; a word that matches one of her words
# perfectly (user: "open firefox" over "Opening the browser") marks the person, not the echo.
MISHEARD_SOUND = 0.5
PERFECT_WORD = 0.8
SYLLABLE_TOLERANCE = 0.45

_PHONETIC = (("ph", "f"), ("tch", "j"), ("ch", "j"), ("sh", "s"), ("th", "0"), ("wh", "h"),
             ("ck", "k"), ("kk", "k"), ("qu", "k"), ("x", "ks"), ("z", "s"), ("j", "g"),
             ("v", "f"), ("c", "k"), ("q", "k"), ("au", "o"))
FUNCTION_WORDS = frozenset(
    "the in a an of and to at it on with was for that this he she you is am are about his her its our"
    " out up down as by from have has had not no yes what how when where who why all any some more"
    " than one two".split())


def _fold_word(word: str) -> str:
    """One word as a sound-alike skeleton: Whisper's confusions land on the same letters."""
    w = word
    for a, b in _PHONETIC:
        w = w.replace(a, b)
    w = re.sub(r"(.)\1+", r"\1", w)
    w = re.sub(r"l(?=k)", "", w)  # talk -> tok, calm -> cam
    if len(w) > 2 and w.endswith("ed"):
        w = w[:-2] + "t"
    elif w.endswith("d") and not w.endswith("sd"):
        w = w[:-1] + "t"
    if len(w) > 1 and w.endswith("e"):
        w = w[:-1]
    return w


def _folded(text: str) -> str:
    return "".join(_fold_word(word) for word in re.findall(r"[a-z]+", text.casefold()))


def _best_window(heard: str, spoken: str) -> float:
    """Similarity of `heard` to its closest stretch inside `spoken`."""
    if not heard or not spoken:
        return 0.0
    if len(spoken) <= len(heard):
        return SequenceMatcher(None, heard, spoken).ratio()
    best = 0.0
    step = max(1, len(heard) // 4)
    for width in (len(heard), int(len(heard) * 1.3) + 1):
        for start in range(0, max(1, len(spoken) - width + 1), step):
            best = max(best, SequenceMatcher(None, heard, spoken[start:start + width]).ratio())
    return best


def folded_sounds_like(heard: str, spoken: str) -> float:
    """`sounds_like` after folding both sides to letter skeletons (vowels kept)."""
    return _best_window(_folded(heard), _folded(spoken))


def _syllables(word: str) -> int:
    w = _fold_word(word)
    count = 0
    vowel_run = False
    for ch in w:
        if ch in "aeiou":
            if not vowel_run:
                count += 1
            vowel_run = True
        else:
            vowel_run = False
    return max(1, count)


def _syllable_count(text: str) -> int:
    return sum(_syllables(word) for word in re.findall(r"[a-z]+", text.casefold()))


def _perfect_word(heard_word: str, spoken_words: list[str]) -> bool:
    if heard_word in FUNCTION_WORDS or len(heard_word) < 3:
        return False
    for word in spoken_words:
        if word in FUNCTION_WORDS or abs(len(word) - len(heard_word)) > 3:
            continue
        if heard_word == word or folded_sounds_like(heard_word, word) >= PERFECT_WORD:
            return True
    return False


def misheard_echo(heard: str, speaking_around: str) -> bool:
    """True when `heard` is plausibly her own reply misheard by Whisper (issue task v17).

    Three traces on 30 November: her words came back through the mic and Whisper wrote different
    WORDS for them ("whole talk" for Holocaust, "blocked out" for Voxa). Such an echo keeps the
    folded letters and the syllable timing of what she is saying around that moment; a person's
    interruption brings words she never said, one of them matching perfectly only by accident.
    """
    spoken_words = re.findall(r"[a-z]+", speaking_around.casefold())
    heard_syllables, spoken_syllables = _syllable_count(heard), _syllable_count(speaking_around)
    if abs(heard_syllables - spoken_syllables) > max(2, SYLLABLE_TOLERANCE * spoken_syllables):
        return False
    if folded_sounds_like(heard, speaking_around) < MISHEARD_SOUND:
        return False
    return not any(_perfect_word(word, spoken_words) for word in re.findall(r"[a-z]+", heard.casefold()))


def is_own_voice(heard: str, speaking_now: str, recently_spoken: str = "", raw: str = "") -> bool:
    """True when what was heard is (a mishearing of) what Voxa is saying, or too little to be a person.

    `heard` is the transcript after her own words were stripped; `raw` is the transcript before that.
    """
    spoken_text = f"{speaking_now} {recently_spoken}"
    words = _words(heard)
    spoken = set(_words(spoken_text))
    stop = [w for w in words if w in STOP_WORDS and w not in spoken and not any(s.startswith(w) for s in spoken)]
    rest = [w for w in words if w not in STOP_WORDS]
    if len(rest) >= 2 and overlap(" ".join(rest), spoken_text) >= ECHO_REST_OVERLAP and (
        len(rest) >= 4 or sounds_like(" ".join(rest), spoken_text) >= ECHO_REST_SOUND
    ):
        # Her own sentence with one interrupt word in it: "3. Do not steal" misheard as "3. Do not
        # stop", or the transcription prompt adding "Voxa." to her words ("Voxa. Commands or cheat.
        # Voxa. Do not bear false witness."). Both made her interrupt herself (traced 14 October).
        # A person's interruption is the stop word alone or with words of their own.
        return True
    if stop and (len(words) <= 3 or sounds_like(raw or heard, spoken_text) < OWN_VOICE_SOUND):
        # The words people actually interrupt with count — unless she is saying them herself
        # ("Stopping dictation"), or they sit inside a long mishearing of her own sentence.
        return False
    if len(words) < 3:
        # One or two stray words are usually her own voice misheard ("a celibate"), not a person.
        return True
    if sounds_like(raw or heard, spoken_text) >= OWN_VOICE_SOUND:
        return True
    if misheard_echo(raw or heard, spoken_text):
        # Her own sentence came back misheard: different words, same sounds and same timing.
        return True
    return overlap(heard, spoken_text) >= OWN_VOICE_OVERLAP


class BargeInGate:
    """Opens once `needed` of the last `WINDOW` calls tower over the level heard
    while Voxa speaks; a quieter frame only lowers the count, it does not reset.

    When `ref_level` (the RMS of the echo reference, the computer's own playback) is given, a
    second floor applies: the microphone must also tower over what HER OWN PLAYBACK produces
    there (learned echo gain x loudest recent reference peak). The three false interrupts on
    30 November opened at ~3x the moving baseline because her syllable peaks are 3x her own
    average; the reference is what separates "her voice got loud" from "someone else speaks".
    """

    def __init__(self, ratio: float = 2.0, min_level: float = 0.02, needed: int = 4,
                 echo_ratio: float = ECHO_FLOOR_RATIO):
        self._ratio = ratio
        self._min_level = min_level
        self._needed = needed
        self._echo_ratio = echo_ratio
        self._count = 0
        self._recent: list[bool] = []
        self._baseline = 0.0
        self._samples = 0
        self._ref_recent: list[float] = []
        self._echo_ratios: list[float] = []

    def update(self, mic_level: float, baseline: float, ref_level: float | None = None) -> bool:
        if ref_level is not None:
            self._ref_recent.append(ref_level)
            del self._ref_recent[:-WINDOW]
            if ref_level >= self._min_level and mic_level >= self._min_level:
                self._echo_ratios.append(mic_level / ref_level)
                del self._echo_ratios[:-ECHO_LEARN]
        # Speech dips between syllables, so "six loud ticks in a row" almost never happened for a
        # short "Voxa, stop" (traced: 374 ticks at full level, gate never opened). Count the loud
        # ticks among the last WINDOW instead.
        self._recent.append(mic_level > self._floor(baseline))
        del self._recent[:-WINDOW]
        self._count = sum(self._recent)
        # Never open before the baseline has heard enough of her own voice to be trusted:
        # at session start the baseline is 0.0, so any loud sound would open the gate.
        return self.settled and self._count >= self._needed

    def _floor(self, baseline: float) -> float:
        floor = max(self._min_level, self._ratio * baseline)
        echo = self.predicted_echo
        if echo > 0.0:
            floor = max(floor, self._echo_ratio * echo)
        return floor

    def note_speaking_level(self, mic_level: float) -> None:
        self._baseline += BASELINE_ALPHA * (mic_level - self._baseline)
        self._samples += 1

    @property
    def settled(self) -> bool:
        """True once the baseline has heard enough of her own voice to be trusted."""
        return self._samples >= SETTLED_SAMPLES

    @property
    def baseline(self) -> float:
        return self._baseline

    @property
    def echo_gain(self) -> float:
        """Learned echo path gain: how much of the playback reference reaches the microphone.

        The median of recent mic/reference ratios while she speaks; user speech drives single
        ratios up but never the median of a whole reply.
        """
        if len(self._echo_ratios) < ECHO_LEARN // 2:
            return 0.0
        ordered = sorted(self._echo_ratios)
        return ordered[len(ordered) // 2]

    @property
    def predicted_echo(self) -> float:
        """What her own playback produces at the microphone right now (loudest recent peak)."""
        if not self._ref_recent:
            return 0.0
        return self.echo_gain * max(self._ref_recent)

    def reset(self) -> None:
        self._count = 0
        self._recent = []
