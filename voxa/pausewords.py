"""Voice phrases that pause or resume the assistant (pure Python, no GTK)."""

from __future__ import annotations

import re

# The misspellings the app's wake-word matcher already accepts for "voxa".
_WAKE_ALIASES = ("voxa", "vox a", "vaxa", "voxo", "boxa")

_PAUSE_PHRASES = frozenset(
    {
        "pause listening",
        "stop listening",
        "take a break",
        "go to sleep",
        "voxa pause",
        "pause voxa",
    }
)

# task vfix1c case C: "Voxa, pause" mis-heard at the START of an utterance. The wake
# soundalike and the pause word are matched exactly; only a short shape of at most two
# connectors between them counts, so an ordinary sentence that merely rhymes stays out
# (the rhyme exclusion in voxa/conversation.py is untouched).
_PAUSE_MISHEARD_WAKE = frozenset({"box", "fox", "vox", "voks"})
_PAUSE_MISHEARD_PAUSE = frozenset({"pause", "paws", "pours", "paused", "pass"})
_PAUSE_MISHEARD_CONNECTOR = frozenset({"of", "a"})


def _normalize(text: str) -> str:
    """Lower-case, drop punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.casefold())).strip()


def is_pause_mishearing(text: str) -> bool:
    """True when "Voxa, pause" was mis-heard as a short box/fox/vox/voks + pause phrase.

    "Box of paws.", "box paws", "Fox pours", "Voks paused", "vox pass" and "Box of a
    pause" all mean "Voxa, pause". Anything longer, or an ordinary sentence that only
    rhymes, is not.
    """
    words = _normalize(text).split()
    if len(words) < 2 or len(words) > 4:
        return False
    if words[0] not in _PAUSE_MISHEARD_WAKE:
        return False
    if words[-1] not in _PAUSE_MISHEARD_PAUSE:
        return False
    return all(word in _PAUSE_MISHEARD_CONNECTOR for word in words[1:-1])


def _wake_aliases(wake_word: str) -> tuple[str, ...]:
    """The wake word plus the misspellings the app accepts, longest first."""
    wake = _normalize(wake_word)
    aliases = [wake] if wake else []
    if wake == "voxa":
        aliases += [alias for alias in _WAKE_ALIASES if alias != "voxa"]
    return tuple(sorted(dict.fromkeys(aliases), key=len, reverse=True))


def wake_aliases(wake_word: str) -> tuple[str, ...]:
    """The wake word plus the misspellings the app accepts, longest first (public for callers
    that need the same spellings: voxa/pausepolicy.py checks the wake word's punctuation)."""
    return _wake_aliases(wake_word)


def is_pause_request(text: str, media_playing: bool) -> bool:
    """True when the sentence asks the assistant to pause its listening.

    A bare "pause" always pauses Voxa herself, whether or not something is playing; media is paused only
    when it is named ("pause the music"). ``media_playing`` is kept for callers and no longer changes the
    answer. An optional leading wake word is allowed.
    """
    phrase = _normalize(text)
    if is_pause_mishearing(text):
        return True  # "Box of paws." is "Voxa, pause" mis-heard (task vfix1c case C)
    if phrase in _PAUSE_PHRASES:
        return True
    if phrase == "pause":
        return True  # "pause" on its own always means Voxa; the music is paused with "pause the music"
    for alias in _wake_aliases("voxa"):
        if phrase.startswith(alias + " "):
            rest = phrase[len(alias) + 1 :]
            if rest in _PAUSE_PHRASES:
                return True
            return rest == "pause"
    return False


def resume_request(text: str, wake_word: str) -> tuple[bool, str]:
    """(True, rest) when the sentence begins with the wake word.

    ``rest`` is whatever follows the wake word ("" when it was said alone).
    The misspellings the app already accepts for "voxa" are allowed too.
    """
    phrase = _normalize(text)
    for alias in _wake_aliases(wake_word):
        if phrase == alias:
            return (True, "")
        if phrase.startswith(alias + " "):
            return (True, phrase[len(alias) + 1 :])
    return (False, phrase)
