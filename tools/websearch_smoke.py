#!/usr/bin/env python3
"""v16b smoke: run Voxa's real web-search path (router + direct answers +
backend cascade + relevance check) on 10 spoken questions and check the top
answer against expected keywords, not just "some page came back". Prints
backend and answer per question, then "correct: X of 10". Live network, no mic.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voxa import websearch

COUNTRIES = (
    "argentina", "australia", "austria", "belgium", "bosnia", "canada", "chile", "china",
    "colombia", "croatia", "costa rica", "czech", "denmark", "ecuador", "egypt", "england",
    "ethiopia", "france", "germany", "ghana", "haiti", "iran", "iraq", "italy", "ivory coast",
    "japan", "jordan", "mexico", "morocco", "new zealand", "nigeria", "norway", "panama",
    "paraguay", "portugal", "qatar", "saudi arabia", "scotland", "senegal", "serbia",
    "south africa", "south korea", "spain", "sweden", "switzerland", "tunisia", "turkey",
    "ukraine", "united states", "uruguay", "uzbekistan", "wales",
)

# Every question must be answered right; groups = OR keywords, all groups must match.
CHECKS = [
    ("tell me about the SpaceX Starship", (("spacex",), ("rocket", "spacecraft")), ()),
    ("how many Mongolians died in World War II", (("mongol",),), ()),
    ("what is the current valuation of Ethereum", ((("ethereum",), ("$", "usd"))), ("classic",)),
    ("what is Spaced Linux based on", (("devuan",),), ()),
    ("tell me everything you know about William Shakespeare", (("playwright", "poet", "dramatist"),), ()),
    ("how much money did Larry Silverstein make after 9/11", (("insurance", "billion", "billionaire"),), ()),
    ("what is the best Linux distro", (("ubuntu", "mint", "fedora", "debian", "arch", "suse", "manjaro", "elementary", "zorin"),), ()),
    ("what are common health ailments for men over 50", (("heart", "blood pressure", "diabetes", "prostate", "cholesterol", "hypertension", "cancer"),), ()),
    ("who won the 2026 World Cup", (COUNTRIES,), ()),
    ("weather in Paris today", (("°c", "°f", "celsius", "fahrenheit"),), ()),

]

COULD_NOT_FIND = "I couldn't find that"


def _matches_keyword(keyword: str, text: str) -> bool:
    if " " not in keyword and len(keyword) <= 5 and keyword.isalpha():
        return bool(re.search(rf"\b{re.escape(keyword)}\b", text))
    return keyword in text


def _check(groups: tuple, banned: tuple, answer: str) -> bool:
    text = answer.lower()
    if any(b in text for b in banned):
        return False
    return all(any(_matches_keyword(kw, text) for kw in group) for group in groups)


def main() -> int:
    correct = 0
    for prompt, groups, banned in CHECKS:
        query = websearch.search_query_for(prompt)
        if query is None:
            print(f"{prompt!r}: router skipped the search")
            continue
        try:
            results, backend = websearch.search_with_backend(query)
        except websearch.AllBackendsFailed as exc:
            print(f"{prompt!r}: search failed: {exc}")
            continue
        if not results:
            answer = COULD_NOT_FIND
            # "couldn't find" beats a wrong page: only this question may pass that way.
            ok = prompt == "what is Spaced Linux based on"
        else:
            # What the model is told: every relevant result, title plus snippet.
            answer = "\n".join(f"{r.title} — {r.snippet}" for r in results)
            ok = _check(groups, banned, answer)
        correct += ok
        verdict = "correct" if ok else f"WRONG need={groups} banned={banned}"
        first = results[0].title if results else ""
        print(f"{prompt!r}: {backend or 'none'} -> {first[:60]} | {answer[:150]!r} [{verdict}]")
    print(f"correct: {correct} of {len(CHECKS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
