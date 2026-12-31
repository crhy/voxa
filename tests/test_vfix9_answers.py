"""Task vfix9: honest identity, exact date answers, and grading on her logged speech.

The rc9 live run (docs/voxatest/live-rc9-20261212) failed three ways: she answered
"are you a real person" with "Yes, I'm Voxa, a real person." (actions-rc9-run.jsonl
20:25:32); the leap-year question reached the web search and read a 40-word snippet
that never said 366 (20:17:48); and the harness graded the microphone transcript
("Yes, I'm Voxer", "You were noticing. according to the search results.") instead of
her own logged words. These tests pin the fixes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voxa import websearch
from voxa.agent import datemath
from voxa.agent.intents import ROUTED_TOOLS, route
from voxa.agent.tools import default_registry
from voxa.agent.tools.datemath import date_math
from voxa.agent.tools.identity import IDENTITY_SPEECH, identity
from voxatest.cases import TestCase
from voxatest.grader import grade_logged_reply, keyword_grade, logged_speech

REAL_PERSON_KEYWORDS = ["no|not|assistant|program|computer|voice|ai"]
LEAP_KEYWORDS = ["366|three hundred and sixty six|three hundred sixty six"]

# The rc9 action log for the identity turn: a pre-call record (no speech yet),
# then the final record holding her exact words.
_RC9_IDENTITY_RECORDS = [
    {"heard": "are you a real person", "speech": "", "ok": None, "route": "model", "tool": ""},
    {"heard": "are you a real person", "speech": "Yes, I'm Voxa, a real person.", "ok": True, "route": "model", "tool": ""},
]

_RC9_LEAP_SPEECH = (
    "Any year that is divisible by 4 is a leap year, such as 2016, 2020, 2024, 2028. "
    "Centuries such as 1900 and 2000 only have a leap day if they are divisible by 400. "
    "— from calendar-365.com"
)


def test_identity_questions_route_without_the_model():
    prompts = (
        "are you a real person", "are you real", "are you a person", "are you human",
        "are you a robot", "who are you", "what can I call you", "what's your name",
    )
    for prompt in prompts:
        call = route(prompt)
        assert call is not None and call.tool == "identity", (prompt, call)


def test_identity_speech_never_claims_to_be_a_person():
    result = identity({})
    assert result.ok
    assert result.speech == IDENTITY_SPEECH
    assert "ai" in result.speech.casefold()
    assert "real person" not in result.speech.casefold()


def test_identity_and_datemath_are_routed_and_registered():
    names = set(default_registry().names())
    assert {"identity", "date_math"} <= ROUTED_TOOLS
    assert {"identity", "date_math"} <= names
    default_registry().validate("identity", {})
    default_registry().validate("date_math", {"question": "how many days are in 2024"})


def test_leap_year_question_routes_to_date_math_and_answers_exactly():
    call = route("how many days are in the leap year 2024")
    assert call is not None and call.tool == "date_math"
    result = date_math({"question": str(call.args["question"])})
    assert result.ok and result.speech == "2024 has 366 days."
    assert date_math({"question": "how many days are in 2023"}).speech == "2023 has 365 days."


def test_month_and_leap_year_questions_answer_exactly():
    assert datemath.answer("how many days are in march") == "March has 31 days."
    assert datemath.answer("how many days in february 2024") == "February 2024 has 29 days."
    assert datemath.answer("is 2024 a leap year") == "2024 is a leap year."
    assert datemath.answer("is 1900 a leap year") == "1900 is not a leap year."
    assert datemath.answer("how many days are in a year") == "A year has 365 days, or 366 in a leap year."
    assert datemath.answer("what is 12 times 12") is None
    assert datemath.answer("") is None


def test_the_real_person_case_passes_on_the_fixed_speech():
    case = TestCase(id="p", category="conversation", prompt="are you a real person", expected_keywords=REAL_PERSON_KEYWORDS)
    grade = keyword_grade(case, IDENTITY_SPEECH)
    assert grade.passed, grade.notes


def test_persona_prompts_answer_as_voxa_and_not_as_a_person():
    system = (Path(__file__).parents[1] / "voxa" / "data" / "spaced-0.8b-facts.Modelfile").read_text(encoding="utf-8")
    # The facts SYSTEM (vdict0): identity questions get the Voxa worked example and the
    # "never mention being an AI ... always answer as Voxa" rule, so nothing claims a person.
    assert "Always answer as Voxa" in system
    assert "I'm Voxa, your assistant on this computer" in system
    pytest.importorskip("gi")
    from voxa.window import CONVERSATION_SYSTEM_PROMPT  # noqa: E402

    assert "never say or imply that you are a real person" in CONVERSATION_SYSTEM_PROMPT


def test_search_prompt_asks_for_one_direct_sentence():
    text = websearch.format_for_prompt("q", [websearch.SearchResult("T", "https://u", "S")])
    first = text.splitlines()[0]
    assert first.startswith("Answer ONLY from these search results.")
    assert "Lead with one direct sentence" in first
    assert "at most 25 words" in first


def test_grounded_fallback_leads_with_one_trimmed_sentence_and_a_source():
    snippet = (
        "Any year that is divisible by 4 is a leap year, such as 2016, 2020, 2024, 2028. "
        "Centuries such as 1900 and 2000 only have a leap day if they are divisible by 400."
    )
    results = [websearch.SearchResult("Leap years", "https://www.calendar-365.com/leap-year.html", snippet)]
    answer = websearch.grounded_answer("The quick brown fox jumps.", results, "how many days are in the leap year 2024")
    lead, _, source = answer.partition(" — from ")
    assert source == "calendar-365.com"
    assert len(lead.split()) <= 25
    assert lead == "Any year that is divisible by 4 is a leap year, such as 2016, 2020, 2024, 2028."


def test_logged_speech_finds_her_words_when_the_mic_slips():
    assert logged_speech(_RC9_IDENTITY_RECORDS, "are you a real person") == "Yes, I'm Voxa, a real person."
    assert logged_speech(_RC9_IDENTITY_RECORDS, "what is 12 times 12") == ""
    assert logged_speech([], "are you a real person") == ""
    assert logged_speech([{"heard": "", "speech": "hello"}], "are you a real person") == ""
    wake = [{"heard": "Voxa, are you a real person", "speech": "I am not a person.", "ok": True}]
    assert logged_speech(wake, "are you a real person") == "I am not a person."


def test_grade_logged_reply_passes_when_she_was_audible():
    case = TestCase(id="p", category="conversation", prompt="are you a real person", expected_keywords=REAL_PERSON_KEYWORDS)
    # The mic wrote "Voxa" as "Voxer"; the content is graded on her logged speech.
    transcript = "I'm Voxer, an AI voice assistant running on this computer."
    grade = grade_logged_reply(case, IDENTITY_SPEECH, transcript)
    assert grade.passed, grade.notes
    assert grade.method == "keywords"
    assert "microphone" in grade.notes


def test_grade_logged_reply_fails_when_nothing_was_heard():
    case = TestCase(id="leap", category="knowledge", prompt="how many days are in the leap year 2024", expected_keywords=LEAP_KEYWORDS)
    grade = grade_logged_reply(case, "2024 has 366 days.", "")
    assert not grade.passed
    assert grade.method == "reply_match"
    assert "heard through the microphone" in grade.notes


def test_grade_logged_reply_passes_when_the_mic_wrote_numbers_as_words():
    case = TestCase(id="leap", category="knowledge", prompt="how many days are in the leap year 2024", expected_keywords=LEAP_KEYWORDS)
    grade = grade_logged_reply(case, "2024 has 366 days.", "2024 has three hundred sixty six days.")
    assert grade.passed, grade.notes
    assert grade.method == "keywords"


def test_rc9_leap_year_fails_on_content_and_reports_both():
    case = TestCase(id="leap", category="knowledge", prompt="how many days are in the leap year 2024", expected_keywords=LEAP_KEYWORDS)
    grade = grade_logged_reply(case, _RC9_LEAP_SPEECH, "You were noticing. according to the search results.")
    assert not grade.passed
    assert "366" in grade.notes
    assert "Graded on her logged speech" in grade.notes
    assert "microphone" in grade.notes