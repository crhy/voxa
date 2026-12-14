from __future__ import annotations

import configparser
import re
from difflib import SequenceMatcher

_DROP = {"spaced", "theme", "the", "desktop"}
# Number words Whisper writes for digits ("three eleven" for 3.11), plus "win".
_MAP = {
    "win": "windows",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}

# split glued words: a space between a letter and a digit (either order), and
# before "aero" when it is not at the start of a word.
_LETTER_DIGIT = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_BEFORE_AERO = re.compile(r"(?<=.)(?=aero)")
# Any other punctuation is a word boundary: "3-11" is heard as "3 eleven".
_NOT_WORD = re.compile(r"[^a-z0-9]+")


def theme_words(name: str) -> list[str]:
    lowered = _NOT_WORD.sub(" ", name.lower())
    words: list[str] = []
    for raw in lowered.split():
        for piece in _BEFORE_AERO.sub(" ", _LETTER_DIGIT.sub(" ", raw)).split():
            if piece in _DROP:
                continue
            words.append(_MAP.get(piece, piece))
    return words


def _compact(text: str) -> str:
    """Letters and digits only, without the filler words "the" and "theme": "Hyper Spaced"
    and "HyprSpaced" become "hyperspaced" / "hyprspaced"; "the Spaced theme" becomes "spaced"."""
    words = [w for w in _NOT_WORD.sub(" ", text.lower()).split() if w not in ("the", "theme", "desktop")]
    return "".join(words)


def _compact_match(spoken: str, themes: list[dict]) -> dict | None:
    """Whole-name match that keeps the word "spaced" (theme_words drops it as filler, which
    left the theme named just "Spaced" unmatchable) and ignores spaces ("hyper spaced")."""
    said = _compact(spoken)
    if not said:
        return None
    for theme in themes:
        names = {_compact(theme["name"]), _compact(theme.get("id", "").replace("-", " "))}
        if said in names:
            return theme
    return None


def _compact_close(spoken: str, themes: list[dict]) -> dict | None:
    """Last resort, after word matching: a close spelling of the whole name with the spaces
    and "spaced" kept ("hyper spaced" for HyprSpaced)."""
    said = _compact(spoken)
    if not said:
        return None
    best, best_score = None, 0.0
    for theme in themes:
        for name in (_compact(theme["name"]), _compact(theme.get("id", "").replace("-", " "))):
            score = SequenceMatcher(None, said, name).ratio()
            if score > best_score:
                best, best_score = theme, score
    return best if best_score >= 0.85 else None


def find_theme(spoken: str, themes: list[dict]) -> dict | None:
    whole = _compact_match(spoken, themes)
    if whole is not None:
        return whole
    spoken_words = theme_words(spoken)
    if not spoken_words:
        return _compact_close(spoken, themes)
    best: dict | None = None
    best_extra = 0
    for theme in themes:
        name_words = theme_words(theme["name"])
        missing = False
        for word in spoken_words:
            if word not in name_words:
                missing = True
                break
        if missing:
            continue
        extra = len(name_words) - len(set(spoken_words) & set(name_words))
        if best is None or extra < best_extra:
            best = theme
            best_extra = extra
    if best is not None:
        return best
    # Close spellings of the whole name ("hyperland" for Hyprland): the words come
    # from the runtime catalog, never a hard-coded list, so a mishearing of any
    # theme is matched the same way. Only when no theme's words are all present.
    spoken_text = " ".join(spoken_words)
    best = None
    best_score = 0.0
    for theme in themes:
        name_text = " ".join(theme_words(theme["name"]))
        score = SequenceMatcher(None, spoken_text, name_text).ratio()
        if score > best_score:
            best = theme
            best_score = score
    if best_score >= 0.8:
        return best
    return _compact_close(spoken, themes)


def metatheme_keys(index_theme_text: str) -> dict[str, str]:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(index_theme_text)
    section = "X-GNOME-Metatheme"
    if not parser.has_section(section):
        return {}
    wanted = ("GtkTheme", "MetacityTheme", "IconTheme", "CursorTheme")
    return {key: parser.get(section, key) for key in wanted if parser.has_option(section, key)}
