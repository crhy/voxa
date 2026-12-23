"""Spoken lengths of time: "45 minutes", "forty five minutes", "half an hour", "an hour and a half"."""

from __future__ import annotations

import re

_SMALL = {
    word: value
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen".split(),
        start=1,
    )
}
_TENS = {word: value for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_UNITS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}

_ONES = "|".join(sorted(list(_SMALL)[:9], key=len, reverse=True))
_WORD = rf"(?:(?:{'|'.join(_TENS)})(?:[\s-]+(?:{_ONES}))?|{'|'.join(sorted(_SMALL, key=len, reverse=True))})"
_COUNT = rf"(?:\d+(?:\.\d+)?|{_WORD}|half\s+an?|an?)"
_UNIT = r"(?:second|sec|minute|min|hour|day)s?"
_PART = rf"{_COUNT}(?:\s+and\s+a\s+half)?[\s-]*{_UNIT}(?:\s+and\s+a\s+(?:half|quarter)(?!\s+{_UNIT}))?"

#: A whole spoken duration, for use inside other patterns.
DURATION = rf"(?:(?:a\s+)?quarter\s+of\s+an\s+hour|\b{_PART}(?:\s*(?:,\s*and|,|and)?\s*{_PART})*)\b"

_WHOLE = re.compile(DURATION, re.IGNORECASE)
_PARTS = re.compile(
    rf"(?P<count>{_COUNT})(?P<half>\s+and\s+a\s+half)?[\s-]*(?P<unit>second|sec|minute|min|hour|day)s?"
    rf"(?:\s+and\s+a\s+(?P<tail>half|quarter)(?!\s+{_UNIT}))?",
    re.IGNORECASE,
)


def _count(text: str) -> float:
    words = text.lower().replace("-", " ").split()
    if words[0] == "half":
        return 0.5
    if words[0] in ("a", "an"):
        return 1
    if words[0][0].isdigit():
        return float(words[0])
    return sum(_TENS.get(word, 0) * 10 + _SMALL.get(word, 0) for word in words)


def seconds(text: str) -> int | None:
    """The length in seconds, or None unless the whole text is one.

    The whole text has to fit: "forty five minutes" read by its last words alone was a
    five-minute timer.
    """
    text = re.sub(r"\s+(?:please|from now)$", "", text.strip().strip(".!?,;"), flags=re.IGNORECASE)
    if not _WHOLE.fullmatch(text):
        return None
    if "quarter of" in " ".join(text.lower().split()):
        return 900
    total = 0.0
    for match in _PARTS.finditer(text):
        count = _count(match["count"]) + (0.5 if match["half"] else 0)
        if match["tail"]:
            count += 0.5 if match["tail"].lower() == "half" else 0.25
        unit = match["unit"].lower()
        total += count * _UNITS[{"sec": "second", "min": "minute"}.get(unit, unit)]
    return round(total) or None


def spoken(length: float) -> str:
    """How long that is, for the voice: "4 minutes 30 seconds", "1 hour 5 minutes"."""
    left = max(1, round(length))
    parts = []
    for unit, size in reversed(_UNITS.items()):
        count, left = divmod(left, size)
        if count:
            parts.append(f"{count} {unit}{'' if count == 1 else 's'}")
    return " ".join(parts[:2])
