"""Arithmetic and unit conversions answered exactly, without the AI model."""

from __future__ import annotations

import re

from voxa.agent import units

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "a": 1,
    "an": 1,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}

# "fifty", "twenty-five", "a hundred"; not the "one" in "the one percent" (parse_number gives the value)
NUMBER_WORDS = r"\b((?:a hundred|(?:%s)(?:[ -](?:%s))*))" % (("|".join(sorted((w for w in (*_ONES, *_TENS) if w not in {"a", "an"}), key=len, reverse=True)),) * 2)

_LEAD_INS = (
    "what does",
    "how much is",
    "what is",
    "what's",
    "what's",
    "calculate",
    "work out",
)
_TRAILINGS = ("equals", "equal", "make")

_OP_PHRASES: list[tuple[tuple[str, ...], str]] = [
    (("to", "the", "power", "of"), "^"),
    (("square", "root", "of"), "sqrt"),
    (("multiplied", "by"), "*"),
    (("divided", "by"), "/"),
    (("take", "away"), "-"),
    (("percent", "of"), "%of"),
    (("percent", "off"), "%off"),
    (("a", "quarter", "of"), "qtr"),
    (("a", "third", "of"), "third"),
    (("half", "of"), "half"),
    (("plus",), "+"),
    (("and",), "+"),
    (("minus",), "-"),
    (("times",), "*"),
    (("over",), "/"),
    (("squared",), "sqr"),
    (("cubed",), "cub"),
    (("double",), "dbl"),
    (("triple",), "tri"),
    (("+",), "+"),
    (("-",), "-"),
    (("*",), "*"),
    (("/",), "/"),
    (("^",), "^"),
]

_NUMBER_WORDS = frozenset(_ONES) | frozenset(_TENS) | frozenset(_SCALES) | {"point"}


def _words_to_value(tokens: list[str]) -> float | None:
    """Value of number words like "three hundred and five", or None."""
    if not tokens:
        return None
    if "point" in tokens:
        split = tokens.index("point")
        head = _words_value(tokens[:split]) if tokens[:split] else None
        tail = tokens[split + 1 :]
        if head is None or not tail or head != int(head) or abs(head) >= 1e15:
            return None
        digits = 0
        fraction = 0.0
        for tok in tail:
            if tok in _ONES and _ONES[tok] < 10:
                fraction = fraction * 10 + _ONES[tok]
                digits += 1
            elif re.fullmatch(r"[0-9]", tok):
                fraction = fraction * 10 + int(tok)
                digits += 1
            else:
                return None
        return head + fraction / 10**digits
    return _words_value(tokens)


def _words_value(tokens: list[str]) -> float | None:
    """Whole-number value of number words, or None when not all are number words."""
    if not tokens:
        return None
    total = 0
    current = 0
    seen_hundred = False
    for tok in tokens:
        if tok in _ONES:
            current += _ONES[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = max(current, 1) * 100
            seen_hundred = True
        elif tok in _SCALES:
            current = max(current, 1) * _SCALES[tok]
            total += current
            current = 0
            seen_hundred = False
        elif tok == "and":
            if not seen_hundred:
                return None
        else:
            return None
    return float(total + current)


def parse_number(text: str) -> float | None:
    """The number a phrase says ("532", "1,200", "minus 4", "twenty one"), or None."""
    s = text.strip().lower().replace(",", "")
    if not s:
        return None
    if s in ("a half", "half"):
        return 0.5
    if s in ("a quarter", "quarter"):
        return 0.25
    sign = 1.0
    if s.startswith("minus "):
        sign, s = -1.0, s[len("minus ") :]
    elif s.startswith("-"):
        sign, s = -1.0, s[1 :]
    if not s:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+", s):
        return sign * float(s)
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+", s.replace(" point ", ".")) and " point " not in s:
        return None
    if " point " in s:
        head, _, tail = s.partition(" point ")
        head_value = parse_number(head) if head else None
        if head_value is None or head_value != int(head_value):
            return None
        digits = 0
        fraction = 0.0
        for tok in tail.split():
            value = _ONES.get(tok)
            if value is None and re.fullmatch(r"[0-9]", tok):
                value = int(tok)
            if value is None or value >= 10:
                return None
            fraction = fraction * 10 + value
            digits += 1
        if digits == 0:
            return None
        return sign * (head_value + fraction / 10**digits)
    value = _words_value(s.split())
    return sign * value if value is not None else None


def _strip_lead_in(s: str) -> str:
    """Remove a spoken lead-in ("what is", "calculate") and trailing "equals"/"?"."""
    s = s.strip().lower()
    s = s.rstrip("?").strip()
    for lead in _LEAD_INS:
        if s == lead or s.startswith(lead + " "):
            s = s[len(lead) :].strip()
            break
    s = s.rstrip("?").strip()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:]  # "what is the square root of 81"
    for trail in _TRAILINGS:
        if s.endswith(" " + trail):
            s = s[: -len(trail)].strip()
            break
    return s.strip(".!?,;").strip()


_INSTR_WORDS = sorted(_NUMBER_WORDS - {"a", "an", "point"}, key=len, reverse=True)
_INSTR_W = r'(?:' + '|'.join(re.escape(w) for w in _INSTR_WORDS) + r')'
_INSTR_NUM = r'(?:\d+(?:\.\d+)?|' + _INSTR_W + r'(?:\s+' + _INSTR_W + r')*)'

_POLITE_LEAD_RE = re.compile(r'^(?:please[,!?]?\s+|can you\s+|could you\s+)')
_POLITE_TRAIL_RE = re.compile(r'[,!?]?\s*(?:please|for me)\s*\.?$')


def _rewrite_instructions(s: str) -> str:
    """Rewrite spoken instruction forms into operator form the tokeniser handles."""
    s = _POLITE_LEAD_RE.sub('', s)
    s = _POLITE_TRAIL_RE.sub('', s)
    s = s.strip().rstrip('.!?')
    # "divide A by B" -> "A divided by B"
    s = re.sub(rf'\bdivide\s+({_INSTR_NUM})\s+by\s+({_INSTR_NUM})\b', r'\1 divided by \2', s)
    # "multiply A by B" / "multiply A and B" -> "A times B"
    s = re.sub(rf'\bmultiply\s+({_INSTR_NUM})\s+(?:by|and)\s+({_INSTR_NUM})\b', r'\1 times \2', s)
    # "add A and B" / "add A to B" -> "A plus B"
    s = re.sub(rf'\badd\s+({_INSTR_NUM})\s+(?:and|to)\s+({_INSTR_NUM})\b', r'\1 plus \2', s)
    # "subtract A from B" -> "B minus A"
    s = re.sub(rf'\bsubtract\s+({_INSTR_NUM})\s+from\s+({_INSTR_NUM})\b', r'\2 minus \1', s)
    # "(the) sum of A and B" -> "A plus B"
    s = re.sub(rf'\b(?:the\s+)?sum\s+of\s+({_INSTR_NUM})\s+(?:and|,)\s+({_INSTR_NUM})\b', r'\1 plus \2', s)
    # "(the) product of A and B" -> "A times B"
    s = re.sub(rf'\b(?:the\s+)?product\s+of\s+({_INSTR_NUM})\s+(?:and|,)\s+({_INSTR_NUM})\b', r'\1 times \2', s)
    # "(the) difference between A and B" -> "A minus B"
    s = re.sub(rf'\b(?:the\s+)?difference\s+between\s+({_INSTR_NUM})\s+(?:and|,)\s+({_INSTR_NUM})\b', r'\1 minus \2', s)
    return s


def _tokenise(s: str) -> list[tuple[str, float | None]] | None:
    """Tokens (kind, value) with kind "num"/"op"; None when a word is not a number or operator."""
    words = re.findall(r"[a-z0-9.,%]+|[+\-*/^]", s)
    if "".join(words) != s.replace(" ", ""):
        return None
    tokens: list[tuple[str, float | None]] = []
    i = 0
    while i < len(words):
        matched = False
        for phrase, op in _OP_PHRASES:
            if tuple(words[i : i + len(phrase)]) == phrase:
                tokens.append((op, None))
                i += len(phrase)
                matched = True
                break
        if matched:
            continue
        run = [words[i]]
        j = i + 1
        while j < len(words):
            tok = words[j]
            if (
                tok in _NUMBER_WORDS
                or re.fullmatch(r"[0-9][0-9.]*", tok)
                or (
                    tok == "and" and "hundred" in run and j + 1 < len(words)
                    and (words[j + 1] in _NUMBER_WORDS or re.fullmatch(r"[0-9][0-9.]*", words[j + 1]))
                )
            ):
                run.append(tok)
                j += 1
            else:
                break
        value = parse_number(" ".join(run))
        if value is None:
            return None
        tokens.append(("num", value))
        i = j
    return tokens


class _Parse:
    def __init__(self, tokens: list[tuple[str, float | None]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        if self.pos >= len(self.tokens):
            return None
        kind, _ = self.tokens[self.pos]
        return kind if kind != "num" else "num"

    def value(self) -> float:
        value = self.tokens[self.pos][1]
        self.pos += 1
        return float(value or 0.0)

    def expr(self) -> float:
        total = self.term()
        while self.peek() in ("+", "-"):
            op = self.tokens[self.pos][0]
            self.pos += 1
            other = self.term()
            total = total + other if op == "+" else total - other
        return total

    def term(self) -> float:
        total = self.power()
        while self.peek() in ("*", "/", "%of", "%off"):
            op = self.tokens[self.pos][0]
            self.pos += 1
            other = self.power()
            if op == "*":
                total *= other
            elif op == "/":
                if other == 0:
                    raise ZeroDivisionError
                total /= other
            elif op == "%of":
                total = total * other / 100.0
            else:
                total = other - other * total / 100.0
        return total

    def power(self) -> float:
        base = self.unary()
        while self.peek() in ("sqr", "cub"):
            op = self.tokens[self.pos][0]
            self.pos += 1
            base = base**2 if op == "sqr" else base**3
        if self.peek() == "^":
            self.pos += 1
            base = base**self.power()
        return base

    def unary(self) -> float:
        kind = self.peek()
        if kind == "-":
            self.pos += 1
            return -self.unary()
        if kind == "sqrt":
            self.pos += 1
            value = self.unary()
            if value < 0:
                raise ValueError
            return value**0.5
        if kind == "half":
            self.pos += 1
            return self.unary() / 2.0
        if kind == "qtr":
            self.pos += 1
            return self.unary() / 4.0
        if kind == "third":
            self.pos += 1
            return self.unary() / 3.0
        if kind == "dbl":
            self.pos += 1
            return self.unary() * 2.0
        if kind == "tri":
            self.pos += 1
            return self.unary() * 3.0
        if kind == "num":
            return self.value()
        raise ValueError


def _written_times(text: str) -> str:
    """Whisper writes a spoken "seven times eight" as "7x8": read the x between numbers as times."""
    text = re.sub(r"(?<=\d)\s*%", " percent", text)
    return re.sub(r"(?<=\d)\s*[x\u00d7]\s*(?=\d)", " times ", text)


def evaluate(text: str) -> float | None:
    """The value of a spoken sum, or None when the text is not purely arithmetic."""
    text = _written_times(text)
    s = _strip_lead_in(text)
    s = _rewrite_instructions(s)
    if not s:
        return None
    tokens = _tokenise(s)
    if tokens is None:
        return None
    if not any(kind == "num" for kind, _ in tokens):
        return None
    ops = {"+", "-", "*", "/", "^", "%of", "%off", "sqr", "cub", "sqrt", "half", "qtr", "third", "dbl", "tri"}
    if not any(kind in ops for kind, _ in tokens):
        return None
    try:
        parser = _Parse(tokens)
        value = parser.expr()
        if parser.pos != len(tokens):
            return None
        if not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
            return None
        return float(value)
    except (ZeroDivisionError, ValueError, IndexError, RecursionError):
        return None


_AMOUNT_WORD = "(?:" + "|".join(sorted((*_ONES, *_TENS, *_SCALES, "and", "point", "half", "quarter", "third", "quarters", "of"), key=len, reverse=True)) + ")"
_AMOUNT = rf"(?:(?:(?:minus|negative) |-)?\d[\d,]*(?:\.\d+)?(?:(?: and)? \d/\d| and (?:a |one )?(?:half|quarter))?|\d/\d|(?:(?:minus|negative) )?{_AMOUNT_WORD}(?:[ -]{_AMOUNT_WORD})*)"
_OF = r"(?: of (?P<of>\w+))?"
# Every unit in the sentence is written as # first (units.marked), so that these patterns stay small.
_QUANTITY = rf"(?P<v>{_AMOUNT}) ?#(?: and (?:a |one )?(?P<more>half|quarter))?(?:,?(?: and)? (?P<v2>{_AMOUNT}) ?#)?"
_FRACTIONS = {"half": 0.5, "quarter": 0.25, "third": 1 / 3, "quarters": 0.25}
# "How many cups are in a liter", "how many miles is 10 kilometers", "how many days does a year have"
_HOW_MANY = (
    rf"how (?:many|much) #{_OF} (?:(?:are|is)(?: there)? |do you get |does it take to |do i need to |would )?"
    rf"(?:(?:(?:in|to|per|from|make|makes|make up|fill|equals?|equal to|fit in|fit into|go into|be|does|do|is|are) )?(?:(?:each|every) )?{_QUANTITY}"
    rf"|(?P<each>(?:(?:in|to|make|makes|make up|fill|fit in|fit into|go into|does) (?:the|each|every)|per) #))"
    rf"(?: of (?P<of2>\w+))?(?: have| has| make| equal| last)?"
)
# "What is 5 miles in kilometers", "convert 5 miles to kilometers", "how hot is 30 degrees Celsius in Fahrenheit"
_IN_UNITS = (
    rf"(?:(?:what is|what's|what are|what would|how (?:much|many|hot|cold|warm|far|long|tall|high|deep|heavy|fast|big|large) (?:is|are)|convert|change|turn|calculate|tell me|translate) )?"
    rf"{_QUANTITY}{_OF} (?:be )?(?:converted )?(?:in|to|into|as|(?:is|are|equals?|makes?) how many) #"
)
# An ounce of water has a volume, an ounce of flour does not say how many cups it fills.
_LIQUIDS = frozenset({"water", "milk", "juice", "coffee", "tea", "beer", "wine", "oil", "cream", "liquid", "soup", "broth"})


def _amount(text: str) -> float | None:
    """The number in "5", "fifty", "half a", "one and a half", "2 1/2", "three quarters of a"."""
    s = re.sub(r"(?:(?<=half)|(?<=quarter)|(?<=third)|(?<=quarters))(?: of)?(?: an?)?$", "", text.strip().replace("negative ", "minus "))
    slash = re.fullmatch(r"(?:(\d+)(?: and)? )?(\d)/([1-9])", s)
    if slash:
        return float(slash[1] or 0) + int(slash[2]) / int(slash[3])
    part = re.fullmatch(r"(?:(?P<whole>.+?) and )?(?:(?P<count>a|one|two|three) )?(?P<part>half|quarter|third|quarters)", s)
    if part:
        whole = parse_number(part["whole"]) if part["whole"] else 0.0
        return None if whole is None else whole + _ONES[part["count"] or "a"] * _FRACTIONS[part["part"]]
    return parse_number(s if s.startswith("-") else s.replace("-", " "))


def _conversion(text: str) -> tuple[str, float, units.Unit] | None:
    """("5 miles", 8.05, kilometers) for a question about units, or None."""
    s = _POLITE_TRAIL_RE.sub("", _POLITE_LEAD_RE.sub("", " ".join(text.lower().replace("\u2019", "'").replace("\u00b0", " ").split()).strip(" .!?,"))).strip(" .!?,")
    s = re.sub(r"(\d) ?(?:'|foot|feet) ?(\d{1,2})(?:\"|''|(?= (?:in|to|into) \w))", r"\1 feet \2 inches", s)  # "5'11\"", "5 foot 11 in centimeters"
    s, names = units.marked(s)
    if len(names) < 2:
        return None
    asked = re.fullmatch(_HOW_MANY, s)  # compiled at the first question about units, not when Voxa starts
    found = asked or re.fullmatch(_IN_UNITS, s)
    if not found:
        return None
    wanted, amount_units = (names[0], names[1:]) if asked else (names[-1], names[:-1])
    liquid = {word for name, word in found.groupdict().items() if name in {"of", "of2"} and word} <= _LIQUIDS
    amounts = list(zip(["a"] if asked and asked["each"] else [found["v"], found["v2"]], amount_units, strict=False))
    said, total = [], 0.0
    for words, unit in amounts:
        value, pair = _amount(words), units.same_kind(unit, wanted, liquid)
        if value is None or pair is None:
            return None
        if found["more"] and not said:
            value += _FRACTIONS[found["more"]]
        src, wanted = pair
        total += units.change(value, src, wanted)
        said.append(_quantity(value, src, alone=len(amounts) == 1))
    return " ".join(said), total, wanted


def _quantity(value: float, unit: units.Unit, alone: bool = True) -> str:
    """"5 miles", "a mile", "half an hour"."""
    article = "an" if unit.one[0] in "aeio" or unit.one == "hour" else "a"
    if alone and unit.kind != "temp" and value in {1, 0.5}:
        return f"{'half ' if value == 0.5 else ''}{article} {unit.one}"
    return f"{'minus ' if value < 0 else ''}{spoken_number(abs(value))} {unit.one if value == 1 else unit.many}"


def convert(text: str) -> tuple[float, str] | None:
    """(value, spoken target unit) for a spoken conversion, or None."""
    found = _conversion(text)
    return (found[1], found[2].many) if found else None


def _spoken_conversion(said: str, value: float, unit: units.Unit) -> str:
    """"5 miles is 8.05 kilometers.": with the question in it, so that a number she heard wrong is noticed."""
    if unit.one == "foot" and said.endswith(" centimeters") and 3.5 <= value < 8:  # how tall somebody is
        inches = round(value * 12)
        result = f"{inches // 12} feet" + (f" {_quantity(inches % 12, units.WORDS['inch'], alone=False)}" if inches % 12 else "")
    else:
        digits = 0 if abs(value) >= 1000 else 1 if abs(value) >= 100 or unit.kind == "temp" else 2
        rounded = round(value, digits) if abs(value) >= 0.01 else value
        result = _quantity(rounded, unit, alone=False)
    return f"{said[0].upper()}{said[1:]} is {result}."


def spoken_number(value: float) -> str:
    """A number as it should be spoken: "1,321", "2.5", "1.23e+16"."""
    if value != value or value in (float("inf"), float("-inf")):
        return str(value)
    if abs(value) >= 1e15 or (0 < abs(value) < 0.01):
        return f"{value:.3g}"
    if value == int(value):
        return f"{int(value):,d}"
    return f"{round(value, 2):.2f}".rstrip("0").rstrip(".")


def answer(text: str) -> str | None:
    """A one-line spoken answer to a sum or conversion, or None when neither applies."""
    converted = _conversion(text)
    if converted is not None:
        return _spoken_conversion(*converted)
    text = _written_times(text)
    value = evaluate(text)
    if value is None:
        return None
    s = _strip_lead_in(text)
    return f"{s} is {spoken_number(value)}."