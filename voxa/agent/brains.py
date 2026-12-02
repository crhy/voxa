"""Who answers this turn: the small brain or the big brain (crhy/voxa#116 §2).

``choose_brain`` is a pure rule function: no I/O, no model call, no settings
read. It decides in microseconds which of the two resident brains (issue #116:
spaced:0.8b for commands, quick lookups and dictation; an OpenAI-compatible
big brain for hard or detailed questions) should take the turn, so replies
stay instant (#69). It is a backstop to the little brain's own escalation call,
not a guardrail: it never refuses anything and asks nothing back (#116, core
tenet: Voxa has no guardrails).

The rules mirror §2's split:

* a router tool hit (``intents.route``) is a command: small;
* short factual or time-sensitive questions (time, weather, "who is",
  "how old", prices) are quick lookups: small;
* requests for depth ("explain", "why does", "compare", "pros and cons",
  "step by step", "in detail", "write me", "plan", "help me decide",
  "analyse", "think hard", summarizing a document), long turns (>= 25 words),
  turns with 2+ questions, and follow-ups on an earlier big-brain answer
  (``last_brain == "big"``): big;
* everything else keeps the fast path: small.
"""

from __future__ import annotations

import re
from typing import Literal

__all__ = ["BrainChoice", "MIN_LONG_WORDS", "choose_brain"]

BrainChoice = Literal["small", "big"]

# A turn this long reads as a real question or task, not a lookup.
MIN_LONG_WORDS = 25

# §2 rules backstop: phrasings that ask for depth, detail or multi-step work.
# "plan" is only depth as a verb or noun ("plan my week", "a plan for"); "what's
# the plan for today" stays a quick lookup.
_DEPTH = re.compile(
    r"(?:\b(?:explain|analyse|analyze|compare|comparison|review|research)\b"
    r"|\bwhy (?:does|do|did|would|should|can|could|will|is|are|was|am I)\b"
    r"|\b(?:pros and cons|step[s]? by step|in detail|in depth|think hard|think about)\b"
    r"|\bhelp (?:me|us) (?:decide|choose|weigh)\b"
    r"|\bwrite me\b"
    r"|\b(?:planning|plan (?:a|an|the|my|our|your|to|me|how|for))\b"
    r"|\ba plan (?:for|to|that|of)\b"
    r"|\b(?:summar(?:ize|ise|ising|ize|y|ies)|summary) (?:of|for|this|the|that|all)\b"
    r"|\b(?:document|report|article|paper)\b.*\b(?:summar|go over|tldr|tl;dr)\b)",
    re.IGNORECASE,
)

# Quick lookups the small brain (or a web lookup tool) answers in one line.
_QUICK = re.compile(
    r"(?:what(?:'s| is| is)?\s+(?:the\s+)?time|time is it|current time"
    r"|\bweather\b|\bforecast\b|temperature (?:outside|today|tomorrow)"
    r"|\bwho(?:'s| is)\s|how old\b|\bhow much (?:is|are|does|costs?)\b|\bprice\b"
    r"|\bcost of\b|\bwhat (?:day|year)\b|what(?:'s| is)? the date|\bdate is it"
    r"|\bcapital of\b|\bcurrency\b.*\b(?:is|are|convert)\b|\bexchange rate\b)",
    re.IGNORECASE,
)

# Short turns that keep a conversation going; big only when the previous answer
# already came from the big brain, so the follow-up lands on the same brain.
_FOLLOW_UP = re.compile(
    r"(?:\band what about\b|\bwhat about\b|^why\??$|\bgo on\b|\btell me more\b"
    r"|\bkeep (?:going|on)\b|\bcontinue\b|\banything else\b|\bsay more\b)",
    re.IGNORECASE,
)


def _question_count(text: str) -> int:
    return text.count("?")


def choose_brain(
    text: str,
    *,
    tool_hit: bool,
    last_brain: str | None,
) -> BrainChoice:
    """Pick "small" or "big" for one turn. Pure and cheap: one pass of regexes."""
    if tool_hit:
        return "small"
    if _DEPTH.search(text):
        return "big"
    if len(text.split()) >= MIN_LONG_WORDS:
        return "big"
    if _question_count(text) >= 2:
        return "big"
    if last_brain == "big" and _FOLLOW_UP.search(text):
        return "big"
    if _QUICK.search(text):
        return "small"
    return "small"
