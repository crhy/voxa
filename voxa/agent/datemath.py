"""Calendar arithmetic answered exactly, without the AI model (task vfix9).

"how many days are in the leap year 2024" used to reach the web search, whose
snippet never said 366 (rc9 live run, 20:17:48). These questions have one exact
answer, so they are computed here and routed as a tool.
"""

from __future__ import annotations

import re

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_NAMES = {number: name.capitalize() for name, number in _MONTHS.items()}
_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

_YEAR_DAYS = re.compile(
    r"how many days(?: are| is| does| are there)?(?: there)?(?: in |are )?"
    r"(?:the |a |this |that |last |next )?(?:leap )?year (\d{4})"
    r"|how many days(?: are| is| are there)?(?: in )?(\d{4})",
    re.IGNORECASE,
)
_A_YEAR = re.compile(
    r"how many days(?: are| is)?(?: in )?(?:a |the )?year",
    re.IGNORECASE,
)
_IS_LEAP = re.compile(
    r"(?:is|was|will) (\d{4}) (?:a|the) leap year",
    re.IGNORECASE,
)
_MONTH_DAYS = re.compile(
    r"how many days(?: are| is| does| are there)?(?: the month of | in the month of | in )? ?"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?: of)?(?: (\d{4}))?",
    re.IGNORECASE,
)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_year(year: int) -> int:
    return 366 if is_leap(year) else 365


def days_in_month(month: int, year: int | None = None) -> int:
    if month == 2 and year is not None and is_leap(year):
        return 29
    return _DAYS_IN_MONTH[month - 1]


def answer(text: str) -> str | None:
    """The exact spoken answer for a days-in-year, leap-year or days-in-month question.

    None when the text is not one of those questions, so the caller can route
    anything else as before.
    """
    s = text.strip()
    if not s:
        return None
    match = _YEAR_DAYS.search(s)
    if match:
        year = int(match.group(1) or match.group(2))
        return f"{year} has {days_in_year(year)} days."
    if _A_YEAR.search(s):
        return "A year has 365 days, or 366 in a leap year."
    match = _IS_LEAP.search(s)
    if match:
        year = int(match.group(1))
        return f"{year} is a leap year." if is_leap(year) else f"{year} is not a leap year."
    match = _MONTH_DAYS.search(s)
    if match:
        month = _MONTHS[match.group(1).casefold()]
        name = _MONTH_NAMES[month]
        year = int(match.group(2)) if match.group(2) else None
        if year is None:
            if month == 2:
                return "February has 28 days, or 29 in a leap year."
            return f"{name} has {days_in_month(month)} days."
        return f"{name} {year} has {days_in_month(month, year)} days."
    return None