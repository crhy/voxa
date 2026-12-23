"""What people say to timers: which tool a sentence means, and which timer it is about. Pure Python."""

from __future__ import annotations

import re

from voxa.agent.durations import DURATION

ALL = "all"

_D = rf"(?P<dur>{DURATION})"
_NAME = r"(?P<name>[\w'][\w' -]*?)"
_THE = r"(?:the|my|that|this)"
# Focus sessions have their own commands, and "all" is not a name.
_NOT_A_NAME = re.compile(r"\b(?:focus|pomodoro|and|or|reminders?|timers?|me|now)\b", re.IGNORECASE)


def _p(text: str) -> re.Pattern[str]:
    return re.compile(text, re.IGNORECASE)


_START = r"(?:(?:set|start|make|create|add|give\s+me)\s+(?:me\s+)?)?(?:(?:an?|another|the|my)\s+)?"
_SET = (
    _p(rf"{_START}{_D}\s+timer(?:\s+(?:called|named|for)\s+(?:the\s+|my\s+)?{_NAME})?"),
    _p(rf"{_START}{_D}\s+{_NAME}\s+timer"),
    _p(rf"{_START}timer\s+(?:for\s+|of\s+)?{_D}(?:\s+(?:called|named|for)\s+(?:the\s+|my\s+)?{_NAME})?"),
    _p(rf"{_START}timer\s+(?:called|named|for)\s+(?:the\s+|my\s+)?{_NAME}\s+(?:for|of|to)\s+{_D}"),
    _p(rf"{_START}{_NAME}\s+timer\s+(?:for|of|to)\s+{_D}"),
)
_STOP = r"(?:cancel|stop|delete|remove|clear|end|kill|turn\s+off)"
_CANCEL_ALL = _p(rf"{_STOP}\s+(?:(?:all|every|both|{_THE})\s+)*(?:timers|every\s+timer|all\s+timer)(?:\s+now)?")
_CANCEL = (
    _p(rf"{_STOP}\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer(?:\s+now)?"),
    _p(rf"{_STOP}\s+(?:{_THE}\s+)?timer\s+(?:called|named|for)\s+(?:the\s+|my\s+)?{_NAME}"),
)
_CANCEL_REMINDER = (
    _p(rf"{_STOP}\s+(?:{_THE}\s+)?reminder\s+(?:to|about|for|that\s+says)\s+{_NAME}"),
    _p(rf"{_STOP}\s+{_THE}\s+reminder"),
)
_LEFT = (
    _p(
        r"how\s+(?:long|much(?:\s+(?:time|longer))?)(?:'s|\s+is|\s+do\s+i\s+have)?\s*(?:left|remaining|to\s+go)?"
        rf"\s+(?:on|for|in)\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer"
    ),
    _p(rf"(?:what's|what\s+is|how\s+much\s+is)\s+left\s+(?:on|of)\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer"),
    _p(rf"check\s+(?:on\s+)?(?:{_THE}\s+)?(?:{_NAME}\s+)?timer"),
    _p(rf"when\s+(?:does|will|is)\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer\s+(?:go\s+off|end|finish|ring|done|due)"),
)
_ADD = (
    _p(rf"(?:add|put)\s+(?:another\s+)?{_D}(?:\s+more)?\s+(?:to|on)\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer"),
    _p(rf"give\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer\s+(?:another\s+|an\s+extra\s+)?{_D}(?:\s+(?:more|longer|extra))?"),
    _p(rf"give\s+(?:the\s+|my\s+){_NAME}\s+another\s+{_D}"),
    _p(rf"extend\s+(?:{_THE}\s+)?(?:{_NAME}\s+)?timer\s+(?:by|for)\s+(?:another\s+)?{_D}"),
)
_SNOOZE = (
    _p(rf"snooze(?:\s+(?:it|that|this|(?:the\s+|that\s+)(?:timer|reminder|alarm)))?(?:\s+for)?(?:\s+{_D})?"),
    _p(rf"(?:remind|tell)\s+me\s+again\s+in\s+{_D}"),
)


def _first(patterns: tuple[re.Pattern[str], ...], text: str) -> dict[str, str] | None:
    for pattern in patterns:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        found = {key: value.strip() for key, value in match.groupdict().items() if value}
        if "name" in found and _NOT_A_NAME.search(found["name"]):
            continue
        return found
    return None


def parse(text: str) -> tuple[str, dict[str, str]] | None:
    """(tool, arguments) for a sentence about a timer, or None when it is not one."""
    text = " ".join(text.split()).strip(".!?,; ")
    text = re.sub(r"\s+please$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(more|extra)\s+(?=(?:second|minute|hour)s?$)", "", text, flags=re.IGNORECASE)
    if _CANCEL_ALL.fullmatch(text):
        return "cancel_timer", {"name": ALL}
    for tool, patterns in (
        ("timer_add", _ADD),
        ("set_timer", _SET),
        ("cancel_timer", _CANCEL),
        ("cancel_reminder", _CANCEL_REMINDER),
        ("timer_left", _LEFT),
        ("snooze", _SNOOZE),
    ):
        found = _first(patterns, text)
        if found is not None:
            return tool, {
                key: found[group] for key, group in (("duration", "dur"), ("name", "name")) if group in found
            }
    return None
