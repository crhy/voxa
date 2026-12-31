"""How she talks: slower or faster (#245), and what "that" is when somebody says "write that down" (#247)."""

from __future__ import annotations

import re
from collections.abc import Callable

from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import memory_facts, notes, typing
from voxa.config import DEFAULT_TTS_RATE

# The longest a step may take (crhy/voxa#161): "that" is typed, remembered or written down,
# and remembering reads and writes the facts file.
USE_THAT_WORK_SECONDS = memory_facts.READ_WRITE_WORK_SECONDS

# Set by the window: the words per minute that the voice is asked for, 80 to 350.
get_rate: Callable[[], int] | None = None
set_rate: Callable[[int], None] | None = None
# What the user said before the sentence that is being answered now.
before = ""

_SLOWEST, _FASTEST, _STEP = 80, 350, 30
# "My car is on level three" can be written down; "How tall is Everest?" cannot, there her answer is meant.
_ASKS = re.compile(
    r"(?:what|who|whom|whose|where|when|why|which|how|is|are|was|were|am|do|does|did|can|could|will|would|should|shall|may|has|have|had)\b"
    r"|(?:please |just )?(?:tell|show|give|explain|describe|read|write|make|find|look|search|play|open|say|remind|set|add|translate)\b"
    r"|i (?:wonder|want to know|would like to know|need to know)\b|i'd like to know\b|i'm (?:asking|curious|wondering)\b", re.IGNORECASE)
_TELLS = re.compile(
    r"(?:i|i'm|i've|i'll|i'd|we|we're|we've|we'll|he|she|it|they|he's|she's|it's|they're|there|there's|my|our|his|her|their|the|this|that)\b"
    r"|[\w' ]{2,40}? (?:is|are|was|were|has|have|needs?|wants?|likes?|lives?|works?|costs?|starts?|closes?|opens?|will)\b", re.IGNORECASE)


def speaking_speed(args: dict[str, str]) -> ToolResult:
    """The next sentence, this answer, already has the new speed."""
    if get_rate is None or set_rate is None:
        return ToolResult.failure("I can't change my voice right now.")
    change, now = args["change"].strip().casefold(), get_rate()
    if change == "normal":
        set_rate(DEFAULT_TTS_RATE)
        return ToolResult.success("Okay, back to my normal speed.")
    if change not in {"slower", "faster"}:
        return ToolResult.failure("Should I speak slower or faster?")
    much = (args.get("how_much") or "").casefold()
    step = _STEP if not much else _STEP // 2 if re.search(r"\b(?:bit|little|tad)\b", much) else 2 * _STEP
    new = max(_SLOWEST, now - step) if change == "slower" else min(_FASTEST, now + step)
    if new == now:
        return ToolResult.success(f"I can't speak any {change} than this.")
    set_rate(new)
    return ToolResult.success(f"Okay, I'll speak {change}.")


def say_again(args: dict[str, str]) -> ToolResult:
    """Her last answer once more, slower from now on if it was too fast."""
    if typing.LAST_REPLY:
        speaking_speed({"change": args["change"]})
    return typing._repeat_last_handler({})


def meant_by_that(whose: str = "") -> str:
    """The sentence that "that" stands for: what the user just told her, otherwise what she just answered."""
    told = before.strip()
    if whose == "mine":
        return told
    if whose != "hers" and told and not told.endswith("?") and not _ASKS.match(told) and _TELLS.match(told):
        return told
    return " ".join(typing.LAST_REPLY.split())


def use_that(args: dict[str, str]) -> ToolResult:
    text = meant_by_that(args.get("whose") or "")
    if not text:
        return ToolResult.failure("What should I write down?")
    how = args["how"].strip().casefold()
    if how == "type":
        return typing._type_text_handler({"text": text})
    if how == "remember":
        done, said = memory_facts._remember_fact_handler({"fact": text.rstrip(".! ")}), "Okay, I'll remember that."
    else:
        done, said = notes._take_note_handler({"text": text.rstrip(".! ")}), "Okay, I wrote that down."
    return ToolResult.success(said, detail=text) if done.ok else done


def talking_tools() -> list[Tool]:
    return [
        work_tool(
            name="speaking_speed", description="Speak slower or faster from now on, or at the normal speed again.",
            parameters={"change": "slower, faster or normal", "how_much": "empty, a little or a lot"},
            risk=RiskLevel.REVERSIBLE, handler=speaking_speed, required=("change",),
            work_seconds=0,
        ),
        work_tool(
            name="say_again", description="Repeat the last answer, slower or faster.", parameters={"change": "slower or faster"},
            risk=RiskLevel.REVERSIBLE, handler=say_again, required=("change",),
            work_seconds=0,
        ),
        work_tool(
            name="use_that", description="Write down, type or remember what was just said, when the user only calls it \"that\".",
            parameters={"how": "note, type or remember", "whose": "hers for her own answer, mine for what the user said, otherwise empty"},
            risk=RiskLevel.REVERSIBLE, handler=use_that, required=("how",),
            work_seconds=USE_THAT_WORK_SECONDS,
        ),
    ]
