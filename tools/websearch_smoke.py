#!/usr/bin/env python3
"""v16 smoke: run Voxa's real web-search path (router + backend cascade) on 10
spoken questions. Prints each question's backend and first title, then
"results: X of 10". Live network, no mic.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voxa import websearch

QUESTIONS = [
    "tell me about the SpaceX Starship",
    "how many Mongolians died in World War II",
    "what is the current valuation of Ethereum",
    "what is Spaced Linux based on",
    "tell me everything you know about William Shakespeare",
    "how much money did Larry Silverstein make after 9/11",
    "what is the best Linux distro",
    "what are common health ailments for men over 50",
    "who won the 2026 World Cup",
    "weather in Paris today",
]


def main() -> int:
    found = 0
    for prompt in QUESTIONS:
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
            print(f"{prompt!r}: no results")
            continue
        found += 1
        print(f"{prompt!r}: {backend} -> {results[0].title[:70]}")
    print(f"results: {found} of {len(QUESTIONS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
