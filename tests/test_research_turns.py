"""Research turns and spoken brain overrides (crhy/voxa#116 §2 and §5).

rhY 2026-12-31: research must reach controversial sources and real differing
opinions, specifically including conspiracy theories, and the user's own words
decide which brain answers. Nothing here touches the network: ``gather`` runs
with injected jobs.
"""

from __future__ import annotations

import threading
import time

import pytest

from voxa import websearch
from voxa.agent import research
from voxa.agent.brains import choose_brain, spoken_override

# ---- spoken overrides ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "ask the big brain why the sky is blue",
        "use your big brain on this: what time zone is Perth in",
        "think hard about whether I should switch to Linux",
        "go deep on how vaccines are tested",
        "take your time, what is the capital of Australia",
    ],
)
def test_asking_for_the_big_brain_forces_it(text: str) -> None:
    assert spoken_override(text) == "big"
    assert choose_brain(text, tool_hit=False, last_brain=None) == "big"


@pytest.mark.parametrize(
    "text",
    [
        "quick answer: explain quantum entanglement in detail",
        "short answer, should I buy a house or keep renting",
        "tldr how do vaccines work",
        "in one word, compare tea and coffee",
    ],
)
def test_asking_for_a_quick_answer_keeps_it_small(text: str) -> None:
    assert spoken_override(text) == "small"
    assert choose_brain(text, tool_hit=False, last_brain=None) == "small"


def test_no_override_leaves_the_rules_alone() -> None:
    assert spoken_override("what time is it") is None
    assert choose_brain("what time is it", tool_hit=False, last_brain=None) == "small"


def test_a_tool_hit_still_wins_over_an_override() -> None:
    assert choose_brain("ask the big brain to open firefox", tool_hit=True, last_brain=None) == "small"


# ---- which turns are research --------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "research seed oils including the conspiracy theories",
        "what is the truth about the moon landing",
        "both sides of the fluoride debate",
        "what are the conspiracy theories about the Kennedy assassination",
        "is it true that cholesterol causes heart disease",
        "what do critics say about the official story of building 7",
        "arguments for and against nuclear power",
        "is there suppressed research on ivermectin",
    ],
)
def test_research_turns_are_recognised(text: str) -> None:
    assert research.is_research(text)


@pytest.mark.parametrize("text", ["what time is it", "open firefox", "how far is the moon", "tell me a joke"])
def test_ordinary_turns_are_not_research(text: str) -> None:
    assert not research.is_research(text)


@pytest.mark.parametrize(
    ("text", "topic"),
    [
        ("research seed oils including the conspiracy theories", "seed oils"),
        ("both sides of the fluoride debate", "fluoride"),
        ("what are the conspiracy theories about the moon landing", "the moon landing"),
        ("voxa, ask the big brain about the controversy around ivermectin", "ivermectin"),
    ],
)
def test_the_topic_drops_the_research_wording(text: str, topic: str) -> None:
    assert research.topic_of(text) == topic


def test_every_angle_is_searched_including_dissent_and_conspiracy() -> None:
    labels = [label for label, _ in research.angles("fluoride")]
    for wanted in (
        "as asked",
        "the case against",
        "critics",
        "skeptics",
        "the debate",
        "conspiracy theories",
        "alleged cover-ups",
    ):
        assert wanted in labels
    queries = dict(research.angles("fluoride"))
    assert "conspiracy" in queries["conspiracy theories"]
    assert "cover up" in queries["alleged cover-ups"]


# ---- what the big brain is told ------------------------------------------------------------------


def test_the_instruction_asks_for_every_view_judged_by_evidence() -> None:
    text = research.RESEARCH_INSTRUCTION.lower()
    for phrase in (
        "strongest form",
        "conspiracy theories",
        "never leave them out",
        "politically incorrect",
        "never treat the official or mainstream position as true just because it is official",
        "by its evidence alone",
        "every side equally",
        "which source said what",
    ):
        assert phrase in text, phrase


def test_the_context_labels_every_finding_with_its_site_and_angle() -> None:
    findings = [
        research.Finding(
            "conspiracy theories",
            "marginalia",
            "Fluoride and the pineal gland",
            "https://example.org/a",
            "Claims that...",
        ),
        research.Finding("as asked", "engines", "Community water fluoridation", "https://www.cdc.gov/x", "Fluoride..."),
    ]
    text = research.format_context("fluoride", findings)
    assert text.startswith(research.RESEARCH_INSTRUCTION)
    assert "1. [conspiracy theories] example.org - Fluoride and the pineal gland" in text
    assert "2. [as asked] cdc.gov - Community water fluoridation" in text


# ---- picking a varied set ------------------------------------------------------------------------


def _f(angle: str, url: str) -> research.Finding:
    return research.Finding(angle, "test", url, url, "")


def test_no_site_fills_the_page() -> None:
    many = [_f("as asked", f"https://bigpaper.com/{n}") for n in range(8)]
    picked = research.pick(many)
    assert len(picked) == research.PER_SITE


def test_dissenting_angles_are_not_crowded_out() -> None:
    mainstream = [_f("as asked", f"https://site{n}.com/a") for n in range(12)]
    dissent = [_f("conspiracy theories", "https://fringe.net/x"), _f("the case against", "https://critic.org/y")]
    picked = research.pick(mainstream + dissent, limit=6)
    angles = {item.angle for item in picked}
    assert {"conspiracy theories", "the case against"} <= angles


def test_duplicate_urls_count_once() -> None:
    picked = research.pick(
        [_f("as asked", "https://a.com/x"), _f("critics", "https://a.com/x/"), _f("critics", "https://a.com/x#top")]
    )
    assert len(picked) == 1


# ---- gathering -----------------------------------------------------------------------------------


def _hit(url: str) -> list[websearch.SearchResult]:
    return [websearch.SearchResult("t", url, "s")]


def test_gather_keeps_what_arrived_and_drops_dead_sources() -> None:
    def boom(_t: float) -> list[websearch.SearchResult]:
        raise OSError("blocked")

    jobs = [
        ("as asked", "engines", lambda _t: _hit("https://one.com/a")),
        ("conspiracy theories", "marginalia", lambda _t: _hit("https://two.org/b")),
        ("forum", "voat.xyz", boom),
    ]
    found = research.gather("x", seconds=2.0, jobs=jobs)
    assert {item.url for item in found} == {"https://one.com/a", "https://two.org/b"}


def test_gather_never_waits_past_its_deadline() -> None:
    release = threading.Event()

    def slow(_t: float) -> list[websearch.SearchResult]:
        release.wait(5)
        return _hit("https://late.com/x")

    jobs = [("as asked", "engines", lambda _t: _hit("https://fast.com/a")), ("discussion", "hacker news", slow)]
    started = time.monotonic()
    found = research.gather("x", seconds=0.6, jobs=jobs)
    release.set()
    assert time.monotonic() - started < 1.5
    assert [item.url for item in found] == ["https://fast.com/a"]


def test_rate_limited_sources_take_their_searches_one_at_a_time() -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def engine(_t: float) -> list[websearch.SearchResult]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return []

    jobs = [(f"a{n}", "engines", engine) for n in range(4)]
    research.gather("x", seconds=2.0, jobs=jobs)
    assert peak == 1


def test_voat_is_the_forum_and_reddit_is_not_used() -> None:
    sources = {source for _a, source, _f in research._default_jobs("x", time.monotonic() + 1)}
    assert "voat.xyz" in sources
    assert "reddit" not in sources
    assert {"engines", "marginalia", "hacker news"} <= sources


# ---- STORM-style perspectives --------------------------------------------------------------------


def test_the_perspectives_prompt_asks_for_dissenting_and_conspiracy_camps() -> None:
    prompt = research.perspectives_prompt("fluoride")
    assert "fluoride" in prompt and "conspiracy" in prompt and "dissenting" in prompt


def test_perspectives_are_cleaned_and_capped() -> None:
    text = "1. Public health agencies\n- Dental researchers\n* Anti-fluoride activists\n2) Toxicologists\nNaturopaths\nThis line is far too long to be the name of a camp at all really"
    assert research.parse_perspectives(text) == [
        "Public health agencies",
        "Dental researchers",
        "Anti-fluoride activists",
        "Toxicologists",
    ]


def test_each_camp_becomes_its_own_search() -> None:
    jobs = research._default_jobs("fluoride", time.monotonic() + 1, ["Anti-fluoride activists"])
    labels = {(angle, source) for angle, source, _f in jobs}
    assert ("view: Anti-fluoride activists", "marginalia") in labels
    assert ("view: Anti-fluoride activists", "engines") in labels
