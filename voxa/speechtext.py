"""A speech text normaliser: what every Voxa voice is handed to READ (vx19).

Kokoro reads text literally: "World War II" came out as "World War Roman two",
and "rhymusic.com" spelled itself out. The reply shown on screen is never
touched; only the text at the speech boundary is rewritten here, so every voice
- the local Maggie, Edge TTS, Google, eSpeak NG - hears the same speakable
words. Pure Python and table-driven; ``speech._speakable_text`` applies
:func:`normalize_for_speech` to every voice.

Nothing here guesses at a word: bare "I", "CV" and "MIX" stay themselves, and a
Roman numeral only becomes a word where the CONTEXT asks for one (after "World
War", "Part", "Chapter", a proper name, ...).
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- number words

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

# Ordinal readings (monarchs and popes): "Henry VIII" -> "Henry the Eighth".
_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
    8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
    14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
    60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth", 100: "hundredth",
}


def cardinal(n: int) -> str:
    """42 -> "forty-two"; 1984 -> "one thousand nine hundred eighty-four"."""
    if n < 0:
        return cardinal(-n) + " minus"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rest = divmod(n, 10)
        return _TENS[tens] + ("-" + _ONES[rest] if rest else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + (" " + cardinal(rest) if rest else "")
    thousands, rest = divmod(n, 1000)
    return cardinal(thousands) + " thousand" + (" " + cardinal(rest) if rest else "")


def ordinal_word(n: int) -> str:
    """8 -> "eighth", 21 -> "twenty-first"; beyond the table: the cardinal with a spoken -th."""
    if n in _ORDINALS:
        return _ORDINALS[n]
    base = cardinal(n)
    for ending, spoken in (("y", "ieth"), ("one", "first"), ("two", "second"), ("three", "third"),
                           ("five", "fifth"), ("eight", "eighth"), ("nine", "ninth"),
                           ("twelve", "twelfth")):
        if base.endswith(ending):
            return base[: -len(ending)] + spoken
    return base + "th"


def number_words(digits: str) -> str:
    """A digit string as spoken words: "42" -> "forty-two", "3.5" -> "three point five"."""
    if "." in digits:
        whole, _, frac = digits.partition(".")
        return cardinal(int(whole)) + " point " + " ".join(cardinal(int(d)) for d in frac)
    return cardinal(int(digits))


# ---------------------------------------------------------------- Roman numerals

_ROMAN_VALUES = (("M", 1000), ("CM", 900), ("D", 500), ("CD", 400), ("C", 100), ("XC", 90),
                 ("L", 50), ("XL", 40), ("X", 10), ("IX", 9), ("V", 5), ("IV", 4), ("I", 1))


def roman_to_int(roman: str) -> int | None:
    """Parse a well-formed Roman numeral (I..MMMCMXCIX); None when the letters lie."""
    total, index = 0, 0
    while index < len(roman):
        for symbol, value in _ROMAN_VALUES:
            if roman.startswith(symbol, index):
                total += value
                index += len(symbol)
                break
        else:
            return None
    return total if total and _int_to_roman(total) == roman else None


def _int_to_roman(n: int) -> str:
    if not 0 < n < 4000:
        return ""
    out: list[str] = []
    for symbol, value in _ROMAN_VALUES:
        while n >= value:
            out.append(symbol)
            n -= value
    return "".join(out)


# A Roman numeral only reads as a number after words that want one: "World War II",
# "Part III", "Chapter IV", "Super Bowl LIX", "Article I", "Phase II", "No. IV".
_ROMAN_KEYWORDS = (
    "world war", "war", "part", "chapter", "section", "article", "verse", "passage", "act",
    "scene", "book", "episode", "season", "stage", "phase", "level", "tier", "gate", "round",
    "series", "volume", "canto", "stanza", "clause", "paragraph", "tutorial", "lesson",
    "module", "unit", "annex", "appendix", "prelude", "no", "nos", "fig", "figs",
    "dynasty", "corolla", "sub", "the", "super bowl", "bowl", "super",
)
_KEYWORD_ROMAN = re.compile(
    r"(?i)\b(" + "|".join(re.escape(k) for k in _ROMAN_KEYWORDS) + r")\s+([IVXLCDM]{1,15})\b")

# A proper name before a Roman numeral: "Henry VIII", "Elizabeth II", "Pope John Paul II".
# The name may have up to two more capitalized words between it and the numeral.
_NAME_ROMAN = re.compile(r"\b([A-Z][a-z]{2,})((?:\s+[A-Z][a-z]+){0,2})\s+([IVXLCDM]{1,15})\b")

# Words that look like numerals but are their own words - never expanded.
_KEEP_WORDS = {"i", "cv", "mix", "id", "iv", "am", "pm", "os", "max", "min", "ui", "vi"}


def _expand_context_romans(text: str) -> str:
    def keyword_repl(match: re.Match[str]) -> str:
        keyword, roman = match.group(1), match.group(2)
        number = roman_to_int(roman)
        if number is None:
            return match.group(0)
        return f"{keyword} {cardinal(number)}"

    text = _KEYWORD_ROMAN.sub(keyword_repl, text)

    def name_repl(match: re.Match[str]) -> str:
        name, middle, roman = match.group(1), match.group(2), match.group(3)
        if name.lower() in _KEEP_WORDS or roman.lower() in _KEEP_WORDS:
            return match.group(0)
        number = roman_to_int(roman)
        if number is None:
            return match.group(0)
        return f"{name}{middle} the {ordinal_word(number)}"

    return _NAME_ROMAN.sub(name_repl, text)


# ---------------------------------------------------------------- years

# "in 1945", "during 2026", "around 1900", "since 1991", "of 1984", "to 2024", "the year 2026":
# a four-digit number becomes its spoken year only with a year-ish word in front of it.
_YEAR_AT = re.compile(
    r"(?i)\b(in|during|around|since|about|year|born|founded|visited|of|to)\s+(1[4-9]\d{2}|2[01]\d{2})\b")


def _year_words(year: int) -> str:
    if 1000 <= year < 2000 and year % 100 == 0:
        return _ONES[year // 100] + " hundred"
    if 2000 <= year <= 2099:
        tail = year - 2000
        if 0 < tail < 10:
            return "two thousand oh " + cardinal(tail)
        if tail:
            return "two thousand " + cardinal(tail)
        return "two thousand"
    if 1000 <= year < 2000:
        head, tail = divmod(year, 100)
        head_word = _ONES[head] if head < 20 else cardinal(head)
        if tail == 0:
            return head_word + " hundred"
        if tail < 10:
            return head_word + " oh " + cardinal(tail)
        return head_word + " " + cardinal(tail)
    return cardinal(year)


def _expand_years(text: str) -> str:
    return _YEAR_AT.sub(
        lambda m: m.group(0)[: m.start(2) - m.start(0)] + _year_words(int(m.group(2))), text)


# ---------------------------------------------------------------- ordinals, times, money, percent

_ORDINAL = re.compile(r"\b(\d{1,4})(st|nd|rd|th)\b", re.IGNORECASE)
# "3:30 pm", "9:00 a.m.", "6:45PM" - never a ratio ("1:2") or a timestamp ("12:34:56").
_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?((?:\s?)(?:a\.?m\.?|p\.?m\.?))?\b")
# "3 p.m.", "2:30pm", "at 9 am": an hour alone with a meridiem still reads as a time.
_MERIDIEM = re.compile(r"(?i)\b(\d{1,2})(?::([0-5]\d))?(\s?)([ap])\.?\s?m\.?(?![a-z])")
_MONEY = re.compile(r"(?<![\w.])([$€£¥])(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)(?![\w.])")
_PERCENT = re.compile(r"(?<![\w.])\b(\d+(?:\.\d+)?)\s?%")


def _expand_ordinals(text: str) -> str:
    return _ORDINAL.sub(lambda m: ordinal_word(int(m.group(1))), text)


def _expand_times(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        if match.group(0).count(":") > 1:
            return match.group(0)  # a timestamp reads itself: 12:34:56
        hour, minute, meridiem = int(match.group(1)), match.group(2), (match.group(3) or "").strip().lower()
        hour_word = cardinal(hour) if 0 < hour else "midnight"
        if hour == 12:
            hour_word = "twelve"
        if minute == "00":
            spoken = hour_word + " o'clock"
        elif minute.startswith("0"):
            spoken = hour_word + " oh " + cardinal(int(minute))
        else:
            spoken = hour_word + " " + cardinal(int(minute))
        if meridiem:
            spoken += " A M" if meridiem.startswith("a") else " P M"
        return spoken

    text = _TIME.sub(repl, text)

    def meridiem_repl(match: re.Match[str]) -> str:
        hour, minute, _, ampm = match.group(1), match.group(2), match.group(3), match.group(4).lower()
        if not 0 < int(hour) <= 12:
            return match.group(0)  # "13 pm" is not an hour: leave the digits alone
        if minute:
            spoken = _TIME.sub(repl, f"{hour}:{minute}")
        else:
            spoken = cardinal(int(hour)) + (" o'clock" if ampm else "")
        return spoken + (" A M" if ampm == "a" else " P M")

    return _MERIDIEM.sub(meridiem_repl, text)


_MONEY_UNITS = {"$": "dollar", "€": "euro", "£": "pound", "¥": "yen"}


def _expand_money(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        sign, raw = match.group(1), match.group(2).replace(",", "")
        unit = _MONEY_UNITS[sign]
        whole, _, cents = raw.partition(".")
        value = int(whole)
        plural = "" if value == 1 or unit == "yen" else "s"
        spoken = f"{cardinal(value)} {unit}{plural}"
        cents_value = int((cents + "00")[:2]) if cents else 0
        if cents_value and unit != "yen":
            spoken += " and " + cardinal(cents_value) + " cents"
        return spoken

    return _MONEY.sub(repl, text)


def _expand_percent(text: str) -> str:
    return _PERCENT.sub(lambda m: number_words(m.group(1)) + " percent", text)


# ---------------------------------------------------------------- units

# (pattern, suffix words); the number itself is spoken by ``number_words``.
_UNITS = [
    (r"(\d+(?:\.\d+)?)\s?km/h\b", "kilometers per hour"),
    (r"(\d+(?:\.\d+)?)\s?kph\b", "kilometers per hour"),
    (r"(\d+(?:\.\d+)?)\s?mph\b", "miles per hour"),
    (r"(\d+(?:\.\d+)?)\s?km\b", "kilometers"),
    (r"(\d+(?:\.\d+)?)\s?(?:miles?|mi)\b", "miles"),
    (r"(\d+(?:\.\d+)?)\s?(?:lbs?|pounds?)\b", "pounds"),
    (r"(\d+(?:\.\d+)?)\s?kg\b", "kilograms"),
    (r"(\d+(?:\.\d+)?)\s?cm\b", "centimeters"),
    (r"(\d+(?:\.\d+)?)\s?mm\b", "millimeters"),
    (r"(\d+(?:\.\d+)?)\s?GHz\b", "gigahertz"),
    (r"(\d+(?:\.\d+)?)\s?MHz\b", "megahertz"),
    (r"(\d+(?:\.\d+)?)\s?GB\b", "gigabytes"),
    (r"(\d+(?:\.\d+)?)\s?MB\b", "megabytes"),
    (r"(\d+(?:\.\d+)?)\s?KB\b", "kilobytes"),
    (r"(\d+(?:\.\d+)?)\s?fps\b", "frames per second"),
]


def _expand_units(text: str) -> str:
    for pattern, words in _UNITS:
        text = re.sub(pattern, lambda m, words=words: number_words(m.group(1)) + " " + words, text)
    return text


# ---------------------------------------------------------------- abbreviations

_ABBREVIATIONS = [
    (r"\bDr\.\s+(?=[A-Z])", "Doctor "),
    (r"\bDr\.(?!\s)", "Doctor"),
    (r"\bSr\.\s+(?=[A-Z])", "Senior "),
    (r"\bJr\.\b", "Junior"),
    (r"\bMr\.\s", "Mister "),
    (r"\bMrs\.\s", "Missus "),
    (r"\bMs\.\s", "Miss "),
    (r"\bProf\.\s", "Professor "),
    (r"\bvs\.?\b", "versus"),
    (r"\betc\.?\b", "et cetera"),
    (r"\be\.g\.?", "for example"),
    (r"\bi\.e\.?", "that is"),
    (r"\bInc\.?\b", "incorporated"),
    (r"\bLtd\.?\b", "limited"),
    (r"\bSt\.\s+(?=[A-Z][a-z])", "Saint "),
    (r"\bSt\.?(?=\s|$)", "Street"),
]


def _expand_abbreviations(text: str) -> str:
    for pattern, repl in _ABBREVIATIONS:
        text = re.sub(pattern, repl, text)
    return text


# ---------------------------------------------------------------- domains and version numbers

_TLDS = ("com|org|net|edu|gov|mil|io|dev|app|ai|co|ly|me|gg|sh|de|uk|jp|fr|cn|ru|us|ca|au|in|info|"
         "biz|xyz|cloud|one|site|tech|live|today|world|fm|to|tv|cc|at|ch|nl|se|no|fi|dk|pl|cz|it|es|"
         "br|mx|za|kr|tw|hk|sg|nz|ie|eu|com\\.cn|co\\.uk|co\\.jp|com\\.br|com\\.au|com\\.mx")
_DOMAIN = re.compile(
    r"(?<![\w.@/-])((?:www\.)?[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:" + _TLDS + r"))\b",
    re.IGNORECASE)


def _speak_domain(match: re.Match[str]) -> str:
    name = match.group(1)
    if name.lower().startswith("www."):
        name = name[4:]
    return name.replace("-", " dash ").replace(".", " dot ")


_VERSION = re.compile(r"(?i)\b(?:release|version)\s+v?(\d+(?:\.\d+)+)\b|\bv(\d+(?:\.\d+)+)\b")


def _expand_versions(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        number = match.group(1) or match.group(2)
        parts = number.split(".")
        spoken = "version " + cardinal(int(parts[0]))
        for part in parts[1:]:
            spoken += " point " + (cardinal(int(part)) if part.isascii() and part.isdigit() else part)
        return spoken

    return _VERSION.sub(repl, text)


# ---------------------------------------------------------------- public

def normalize_for_speech(text: str) -> str:
    """Rewrite a reply so every voice reads it the way a person would.

    Versions, domains, money, percent, times, units, ordinals, years, context
    Romans, abbreviations - in that order. The screen text is never touched:
    this runs only at the speech boundary (``speech._speakable_text``).
    """
    if not text:
        return text
    text = _expand_versions(text)
    text = _DOMAIN.sub(_speak_domain, text)
    text = _expand_money(text)
    text = _expand_percent(text)
    text = _expand_times(text)
    text = _expand_units(text)
    text = _expand_ordinals(text)
    text = _expand_years(text)
    text = _expand_context_romans(text)
    text = _expand_abbreviations(text)
    # The markup removal upstream leaves a double space where a mark sat, and the
    # cleanup tests pin it; only the normaliser's own words matter, so no global
    # space collapse here.
    return text
