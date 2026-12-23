"""Units of measure: what a word stands for and how to turn one unit into another (#249)."""

from __future__ import annotations

import re
from functools import cache
from typing import NamedTuple


class Unit(NamedTuple):
    kind: str
    one: str  # "foot"
    many: str  # "feet"
    size: float  # in the first unit of its kind; temperatures are worked out in change()


# kind: singular, plural, size, other words for it. American kitchen measures, as before.
_TABLE = {
    "length": (
        ("meter", "meters", 1, "m"), ("kilometer", "kilometers", 1000, "km kms k's"), ("centimeter", "centimeters", 0.01, "cm cms"), ("millimeter", "millimeters", 0.001, "mm"),
        ("mile", "miles", 1609.344, "mi"), ("yard", "yards", 0.9144, "yd yds"), ("foot", "feet", 0.3048, "ft"), ("inch", "inches", 0.0254, "in"), ("nautical mile", "nautical miles", 1852, ""),
    ),
    "mass": (
        ("gram", "grams", 1, "g gr"), ("kilogram", "kilograms", 1000, "kg kgs kilo kilos"), ("milligram", "milligrams", 0.001, "mg"), ("pound", "pounds", 453.59237, "lb lbs"),
        ("ounce", "ounces", 28.349523125, "oz"), ("stone", "stone", 6350.29318, "stones"), ("ton", "tons", 907184.74, ""), ("metric ton", "metric tons", 1e6, "tonne tonnes"),
    ),
    "volume": (
        ("liter", "liters", 1, "l"), ("milliliter", "milliliters", 0.001, "ml"), ("gallon", "gallons", 3.785411784, "gal"), ("quart", "quarts", 0.946352946, "qt"), ("pint", "pints", 0.473176473, "pt"),
        ("cup", "cups", 0.2365882365, ""), ("fluid ounce", "fluid ounces", 0.0295735295625, ""), ("tablespoon", "tablespoons", 0.01478676478125, "tbsp"), ("teaspoon", "teaspoons", 0.00492892159375, "tsp"),
    ),
    "time": (
        ("second", "seconds", 1, "sec secs"), ("minute", "minutes", 60, "min mins"), ("hour", "hours", 3600, "hr hrs"), ("day", "days", 86400, ""), ("week", "weeks", 604800, ""),
        ("month", "months", 2628000, ""), ("year", "years", 31536000, ""), ("decade", "decades", 315360000, ""), ("century", "centuries", 3153600000, ""),
    ),
    "speed": (
        ("kilometer per hour", "kilometers per hour", 1, "kph km/h kmh"), ("mile per hour", "miles per hour", 1.609344, "mph"), ("meter per second", "meters per second", 3.6, "m/s"), ("knot", "knots", 1.852, ""),
    ),
    "area": (
        ("square meter", "square meters", 1, ""), ("square kilometer", "square kilometers", 1e6, ""), ("square mile", "square miles", 2589988.110336, ""), ("square foot", "square feet", 0.09290304, ""),
        ("square yard", "square yards", 0.83612736, ""), ("square inch", "square inches", 0.00064516, ""), ("acre", "acres", 4046.8564224, ""), ("hectare", "hectares", 10000, ""),
    ),
    "data": (
        ("byte", "bytes", 1, ""), ("bit", "bits", 0.125, ""), ("kilobyte", "kilobytes", 1e3, "kb"), ("megabyte", "megabytes", 1e6, "mb"), ("gigabyte", "gigabytes", 1e9, "gb"), ("terabyte", "terabytes", 1e12, "tb"),
    ),
    "temp": (
        ("degree Celsius", "degrees Celsius", 1, "celsius c centigrade|degrees centigrade|degrees c"), ("degree Fahrenheit", "degrees Fahrenheit", 1, "fahrenheit f|degrees f"),
    ),
}


def _words() -> dict[str, Unit]:
    found: dict[str, Unit] = {}
    for kind, rows in _TABLE.items():
        for one, many, size, others in rows:
            unit = Unit(kind, one, many, size)
            names = [one, many, *(word for part in others.split("|") for word in ([part] if " " in part and part.startswith("degrees") else part.split()))]
            names += [name.replace(" per ", f" {article} ") for name in names if " per " in name for article in ("an", "a")]
            names += [re.sub(r"(met|lit)er", r"\1re", name) for name in names if re.search(r"(?:met|lit)er", name)]  # British
            found.update({name.casefold(): unit for name in names})
    found["degrees"] = found["degree"] = Unit("temp", "degree", "degrees", 1)  # "20 degrees in Fahrenheit"
    return found


WORDS = _words()
_FLUID_OUNCE = WORDS["fluid ounce"]


@cache
def _pattern() -> re.Pattern[str]:
    """Any unit. "In" is an inch only where it cannot be the word: "10 in to cm"."""
    words = "|".join(re.escape(word) for word in sorted(WORDS, key=len, reverse=True) if word != "in")
    return re.compile(rf"(?<![a-z'])(?:{words})(?![a-z'])|(?<=\d )in(?= (?:in|to|into|as) |$)|(?<=\d)in(?![a-z'])")


def marked(sentence: str) -> tuple[str, list[Unit]]:
    """The sentence with # for every unit, and the units: "5 # in #", [mile, kilometer]."""
    names: list[Unit] = []

    def mark(found: re.Match[str]) -> str:
        names.append(WORDS[found[0]])
        return "#"

    return _pattern().sub(mark, sentence.replace("#", " ")), names


def same_kind(src: Unit, dst: Unit, liquid: bool = True) -> tuple[Unit, Unit] | None:
    """The two units if one can be turned into the other. Next to a cup or a liter an ounce of a liquid is a fluid ounce."""
    src, dst = (_FLUID_OUNCE if liquid and unit.one == "ounce" and other.kind == "volume" else unit for unit, other in ((src, dst), (dst, src)))
    if src.kind != dst.kind or dst.one == "degree":
        return None
    if src.one == "degree":
        src = WORDS["celsius" if dst is WORDS["fahrenheit"] else "fahrenheit"]
    return src, dst


def change(value: float, src: Unit, dst: Unit) -> float:
    if src is dst:
        return value
    if src.kind == "temp":
        return value * 1.8 + 32 if src is WORDS["celsius"] else (value - 32) / 1.8
    return value * src.size / dst.size
