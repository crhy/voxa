"""vx19: every voice READS its text. ``normalize_for_speech`` runs at the speech boundary
(``speech._speakable_text``) for Maggie, Edge TTS, Google and eSpeak NG alike - the
screen never sees it. Kokoro reads literally ("World War Roman two"), so the numbers,
times, units, Romans, years, domains and abbreviations are rewritten to spoken words
HERE, table by table, never guessing at a bare word.

The table below is the regression: every row is what a person would hear.
"""

from __future__ import annotations

import pytest

from voxa.speakstream import _first_clause_cut
from voxa.speechtext import normalize_for_speech

# (said by the model before vx19 -> what it must say after)
TABLE = [
    # Romans only where the context asks for one
    ("World War II", "World War two"),
    ("Super Bowl LIX", "Super Bowl fifty-nine"),
    ("Chapter IV", "Chapter four"),
    ("Season V", "Season five"),
    ("the book II", "the book two"),
    ("Pope John Paul II", "Pope John Paul the second"),
    ("Henry VIII visited the site in 1945.",
     "Henry the eighth visited the site in nineteen forty-five."),
    ("Part X", "Part ten"),
    ("No. 42", "No. 42"),  # a number stays a number
    ("keep IV as letters", "keep IV as letters"),  # bare letters stay themselves
    ("Henry the Eighth", "Henry the Eighth"),  # already words
    # ordinals and monarchs
    ("3rd place", "third place"),
    ("21st birthday", "twenty-first birthday"),
    ("the 100th king", "the hundredth king"),
    # times
    ("at 3:30 pm we left", "at three thirty P M we left"),
    ("meeting at 9 a.m. sharp", "meeting at nine o'clock A M sharp"),
    ("6:45PM", "six forty-five P M"),
    ("3 p.m.", "three o'clock P M"),
    ("2:30pm", "two thirty P M"),
    ("12:34:56 stays", "12:34:56 stays"),  # a timestamp reads itself
    ("13 pm stays", "13 pm stays"),  # not an hour: leave the digits alone
    # units
    ("over 50 km away", "over fifty kilometers away"),
    ("~50 km away", "~fifty kilometers away"),
    ("12 miles", "twelve miles"),
    ("4 lbs", "four pounds"),
    ("3.5 kg", "three point five kilograms"),
    ("10 cm", "ten centimeters"),
    ("2 mm", "two millimeters"),
    ("60 mph", "sixty miles per hour"),
    ("100 km/h", "one hundred kilometers per hour"),
    ("5 kph", "five kilometers per hour"),
    ("3.7 GHz", "three point seven gigahertz"),
    ("2 GB RAM", "two gigabytes RAM"),
    ("30 fps", "thirty frames per second"),
    # money and percent
    ("$1,234.56", "one thousand two hundred thirty-four dollars and fifty-six cents"),
    ("$1.05", "one dollar and five cents"),
    ("50% faster", "fifty percent faster"),
    ("2.5% of cases", "two point five percent of cases"),
    # years
    ("in 2026 we ship", "in two thousand twenty-six we ship"),
    ("around 1900", "around nineteen hundred"),
    ("born 1999", "born nineteen ninety-nine"),
    ("2005", "2005"),  # a bare number is not forced into a year
    # domains and versions
    ("visit rhymusic.com today", "visit rhymusic dot com today"),
    ("see www.example.co.uk for details", "see example dot co dot uk for details"),
    ("release v2.1.3 shipped", "version two point one point three shipped"),
    ("v10 is out", "v10 is out"),  # one dot-free number is not a version
    # abbreviations
    ("Dr. No, Mr. Smith, vs. and etc.", "Doctor No, Mister Smith, versus. and et cetera."),
    ("e.g. this, i.e. that", "for example this, that is that"),
    ("St. Louis", "Saint Louis"),
    ("221B Baker St.", "221B Baker Street"),
    # words that are their own: never expanded
    ("mix the cv and the i", "mix the cv and the i"),
]


@pytest.mark.parametrize(("written", "spoken"), TABLE,
                         ids=[written.replace(" ", "_")[:40] for written, _ in TABLE])
def test_the_normaliser_table(written: str, spoken: str) -> None:
    assert normalize_for_speech(written) == spoken


def test_the_normaliser_touches_nothing_it_should_not() -> None:
    assert normalize_for_speech("") == ""
    assert normalize_for_speech("plain words stay plain") == "plain words stay plain"
    # markup removal upstream pins its double spaces; the normaliser must not collapse them
    assert normalize_for_speech("a  b") == "a  b"


# ---------------------------------------------------------------- first clause (vx19 streaming)


FIRST_CLAUSE = [
    # (pending text, how much of it is spoken FIRST; "" and 0 mean "wait for the sentence")
    # vs1 (#147/#148): the first clause is the first comma/semicolon/colon after at least four
    # words, or ten words when no such punctuation exists yet. A number's comma ("1,000") has no
    # space after it, so it is never a breath.
    ("The report is ready, and it is waiting for you", "The report is ready,"),
    ("1,000 items are ready, and they wait", "1,000 items are ready,"),  # 4,096-style commas stay
    ("When the file arrives, she reads it", "When the file arrives,"),
    ("I'm not sure about that, but I can look it up", "I'm not sure about that,"),
    ("Here is the short answer: it depends on", "Here is the short answer:"),
    # no breath here: no clause punctuation, and under ten words (#147)
    ("It takes around ten or twelve minutes to boil", ""),
    ("I like bread and butter with a little honey", ""),
    ("The museum opens at nine and closes at five", ""),
    ("The best time is when the soil is warm", ""),
    # a list comma is a clause now: four words in, she breathes instead of waiting (#147)
    ("You will need flour, sugar, butter and eggs", "You will need flour,"),
    ("Sitting here now, she waits patiently", ""),  # three words: not a clause yet
    ("The answer is 4,096 bytes, and it fits", "The answer is 4,096 bytes,"),
    # too few words: not a clause yet
    ("Good morning, and welcome to Voxa today", ""),
    ("Note: here it is", ""),
    ("alpha and beta gamma here", ""),
    ("alpha beta and gamma here", ""),
    # nine words in, the comma is a clause: she speaks it instead of waiting for the sentence
    ("the quick brown fox jumped over the lazy dogs, and it ran", "the quick brown fox jumped over the lazy dogs,"),
]


@pytest.mark.parametrize(("pending", "first"), FIRST_CLAUSE,
                         ids=[pending.replace(" ", "_")[:40] for pending, _ in FIRST_CLAUSE])
def test_the_first_clause_is_cut_where_it_should(pending: str, first: str) -> None:
    cut = _first_clause_cut(pending)
    assert pending[:cut] == first
