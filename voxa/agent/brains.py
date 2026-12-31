"""Who answers this turn: the small brain or the big brain (crhy/voxa#116 §2).

``choose_brain`` is a pure rule function: no I/O, no model call, no settings
read. It decides in microseconds which of the two resident brains (issue #116:
spaced:0.8b for commands, quick lookups and dictation; an OpenAI-compatible
big brain for hard or detailed questions) should take the turn, so replies
stay instant (#69). It is a backstop to the little brain's own escalation call,
not a guardrail: it never refuses anything and asks nothing back (#116, core
tenet: Voxa has no guardrails).

vx11 (#116, task vx11): the default for free text is the SMALL brain. Most
users have no big brain resident at all - the big brain is a cloud Claude or
ChatGPT they opted into - and the little brain answers chit-chat, commands,
short closed lookups and, once the web lookup landed, open "tell me about X"
turns well enough and a whole order of magnitude sooner. Only genuinely
multi-step or hard phrasings - creation, planning, advice and decisions,
research and analysis, "step by step" or "in detail", jokes, two questions at
once, long turns and follow-ups on an earlier big-brain answer - ask for the
big brain. An open informational clause ("why does the sky look blue", "tell
me about X", "history of X", "how do I ...") stays with the big brain only
while the turn has no search results to answer from; with them the small
brain answers from what was found (#116 §3, and the small brain is always
asked first, so the wait is never longer than the lookup).
"""

from __future__ import annotations

import re
from typing import Literal

__all__ = ["BrainChoice", "MIN_LONG_WORDS", "choose_brain", "needs_lookup", "spoken_override"]

BrainChoice = Literal["small", "big"]

# A turn this long reads as a real question or task, not a lookup.
MIN_LONG_WORDS = 25

# Phrasings that are open-ended: how-to, advice/decisions, causes/mechanisms,
# history/overviews and creation. These strong open signals are checked before
# the closed lookups (only the definition/spelling check comes first), so a
# full clause that also contains a lookup word ("how much does X cost", "why
# is the price going up", "how many should I") still escalates to the big brain.
_OPEN = re.compile(
    r"(?:"
    r"\bhow (?:do|does|can|should|shall|would|could|to)\b"
    r"|\bhow \w+ (?:does|do|can|will|would|should|are you|is it)\b"
    r"|\bwhy (?:is|are|does|do|did|was|were|would|should|can|could|will|need)\b"
    r"|\bwhat (?:should|would|could|will)\b"
    r"|\bwhat (?:causes?|makes?|happened|happens)\b"
    r"|\bwhat (?:is|are)\b.{0,40}\b(?:difference|cause|problem|reason)\b"
    r"|\bwhat(?:'s| is) the (?:best|worst|right|smartest) (?:way|time|time to|approach)\b"
    r"|\bshould (?:i|we|you|they|he|she|one)\b"
    r"|\b(?:do|does|would)\b.{0,20}\bI\b.{0,20}\b(?:should|need to|want to|better)\b"
    r"|\bwhich (?:is|one|of|should|would|do)\b"
    r"|\bis it (?:better|safer|faster|worth|smart|okay|right)\b"
    r"|\bworth (?:it|that|the|buying|getting|doing|using|switching)\b"
    r"|compare\b|comparison\b|pros and cons|trade-?offs?\b"
    r"|\b(?:help me|help us) (?:decide|choose|pick|weigh|figure|work out|think)\b"
    r"|\bthink (?:hard|about|deeply|through)\b|\bstep[s]? by step\b|\bin (?:detail|depth)\b"
    r"|\b(?:explain|analyse|analyze|analysis|evaluate|assess|breakdown)\b"
    r"|\bsummar(?:ize|ise|y)\b"
    r"|\b(?:research|investigate)\b"
    r"|\bplann?ing\b|\bplan (?:a|an|the|my|our|your|his|her|to|me|how|for|somet)\b"
    r"|\ba plan (?:for|to|that|of)\b|\broad ?map\b"
    r"|\b(?:write|draft|compose|pen|jot)\b"
    r"|\bcome up with\b|\bbrain ??storm\b|\bidea[s]?\b|\bsuggest\b"
    r"|\bteach\b|\blearn\b|\btutorial\b|\bguide me\b|\bhow to do\b"
    r"|\bgive me (?:a|an|some|the|my|me)\b|\bmake me (?:a|an|some)\b"
    r"|\bcreate\b|\bbuild (?:a|an|me)\b|\broutine\b|\brecipe\b"
    # Telling a joke is creation the small brain cannot do (vb07, #116: it used
    # to stall on "tell me a joke" with "give me a moment to think").
    r"|\b(?:tell|say|crack|make|do)\b.{0,16}\bjokes?\b|\bjokes?\b"
    r"|\b(?:tell|show) me (?:about|how|what|why|more about|the|whether)\b"
    r"|\bwalk (?:me )?through\b|\bbreak ?down\b"
    r"|\b(?:history|background|context|overview|timeline)\b"
    r")",
    re.IGNORECASE,
)

# The depth words that make an open clause a task, not a lookup: "tell me
# about the wiring in detail" or "walk me through ..." is never answered from
# a page of search results. Checked before the softener below.
_DEPTH = re.compile(
    r"(?:\bstep[s]? by step\b|\bin (?:detail|depth)\b|\bwalk (?:me )?through\b"
    r"|\bbreak ?down\b|\b(?:line|month|week) by (?:line|month|week)\b)",
    re.IGNORECASE,
)

# The open clauses a web lookup grounds: an explanation of a fact, a how-to,
# an overview or a cause. With search results in hand the small brain answers
# these from what was found, in the time it takes to read one line (vx11).
_SOFT = re.compile(
    r"(?:"
    r"\b(?:tell|show) me (?:about|more about)\b|\btell me about\b|\bmore about\b"
    r"|\bwhat happened\b|\bhappened to\b"
    r"|\b(?:history|background|context|overview|timeline)\b"
    r"|\bhow (?:do|does|can|will|would)\b"
    r"|\bwhy (?:is|are|does|do|did|was|were|would|will|need)\b"
    r"|\bwhat (?:causes?|makes?)\b"
    r"|\bwhat (?:is|are)\b.{0,40}\bdifference\b"
    r")",
    re.IGNORECASE,
)

# Short closed lookups the small brain (or a web tool) answers in one line.
# Deliberately concrete ("how far is", "price of"): a keyword next to depth
# must not appear here, so an open question can never be pulled to small.
_CLOSED = re.compile(
    r"(?:"
    # time / date / calendar
    r"\bwhat(?:'s| is)?\s+the\s+time\b|\bwhat time\b|\btime is it\b|\bcurrent time\b"
    r"|\bthe (?:time|date)\b|\bday is it\b|\bdate is\b|\bwhat (?:day|date|year|month)\b"
    r"|\btime\b.{0,12}\bin\b"
    # weather
    r"|\b(?:weather|forecast|temperature)\b|\bhow (?:hot|cold|warm)\b"
    r"|\b(?:rain|raining|snow|snowy|sunny|sun|cloudy|windy|foggy|storm|thunder|drizzle|breeze)\b"
    r"|\bgoing to (?:rain|snow)\b|\bwill it (?:rain|snow)\b|\bdegrees?\b"
    # who / single entity
    r"|\bwho(?:'s| is| was| were| won| made| wrote| created| directed| produced| authored| founded| invented| played| recorded)?\b"
    r"|\bwhose\b"
    # how + closed adjective / quantity
    r"|\bhow (?:far|long|many|much|old|tall|big|large|deep|fast|wide|heavy|thick|high|low|often|frequent|costly|expensive)\b"
    # price / cost / currency / conversion
    r"|\b(?:price|cost|costs)\b|\bbuy\b.{0,12}\bprice\b|\bfor less\b"
    r"|\b(?:exchange rate|currency)\b|\bconvert\b|\btranslate\b"
    r"|\b(?:in|to)\s+(?:dollars?|euros?|pounds?|francs?|kroner|rubles?|yen|yuan)\b"
    r"|[$€£]\s?\d"
    # capital / population / geography / superlative fact
    r"|\bcapital\b|\bpopulation\b"
    r"|\b(?:tallest|biggest|largest|longest|fastest|richest|poorest|oldest|newest|smallest|deepest|highest|lowest|heaviest|strongest|oldest)\b"
    r"|\bwhat's the (?:capital|population)\b"
    # where / when / which closed fact
    r"|\bwhere (?:is|was|were|are|do|does|can|did)\b|\bwhen (?:is|was|were|did|does|will)\b"
    r"|\bwhich (?:city|country|state|continent|year)\b"
    # math / arithmetic / measurement / score
    r"|\b(?:percent|percentage|plus|minus|multiplied by|divided by|times|squared|cubed|calculate|arithmetic)\b"
    r"|\b(?:cents?|meters?|kilometers?|miles?|grams?|kilograms?|liters?|celsius|fahrenheit)\b"
    r"|\b(?:score|goal[s]?|points?)\b.{0,20}\b(?:game|match|win|winning|losing)\b"
    r")",
    re.IGNORECASE,
)

# Definition, spelling and pronunciation: a lookup even when it is phrased as
# a "how do I / what does" question. Checked before the open signals so that
# "how do I spell this" and "what does X mean" stay on the fast path.
_DEFN = re.compile(
    r"(?:"
    r"\bmeaning of\b|\b(?:define|definition|synonym|antonym)\b"
    r"|\b(?:noun|verb|adjective|adverb|pronoun|idiom|acronym)s?\b"
    r"|\bspell(?:s|ing|ed)?\b|\bmisspell\w*\b|\bmisspoken\b"
    r"\bpronoun\w*\b|\bpronunciation\b"
    r"|\brhymes? with\b|\bsounds like\b"
    r"|\bwhat (?:does|do|is)\b.{0,24}\b(?:mean|means|meaning)\b"
    r")",
    re.IGNORECASE,
)

# Chit-chat, acknowledgements and short conversational fragments that mean
# "nothing to research". Big only when the previous turn already used the big
# brain, which the follow-up rule below handles first.
_CHITCHAT = re.compile(
    r"(?:"
    r"^\s*(?:what|why|where|when|how|who)\??\s*$"
    r"|\bwhat about (?:that|this|it|these|those|anything|everything|nothing)\b"
    r"|\bgo on\b|\bkeep (?:going|on)\b|\bcontinue\b|\bcarry on\b|\bnever mind\b"
    r"|\bgood (?:morning|evening|night)\b|\bgood ?bye\b|\bsee (?:you|ya)\b"
    r"|\bthanks?\b|\bthank you\b|\bno thanks\b|\bno problem\b|\bcheers\b|\bciao\b"
    r"|\byou'?re welcome\b|\bhaha\b|\blol\b|\bk\b|\bokay\b|\bsure\b|\bgreat\b"
    r"|\bwell done\b|\bnot now\b|\bdon'?t bother\b|\bstop\b"
    r")",
    re.IGNORECASE,
)

# Phatic openings: greetings, thanks, goodbye, "how are you". Checked before
# the open signals so "Good morning! How are you today?" stays a small turn
# even though "how are" reads open (vx11); the full _CHITCHAT list below still
# keeps its place after the closed lookups.
_SMALLTALK = re.compile(
    r"(?:"
    r"\bgood (?:morning|afternoon|evening|night|day|bye)\b|\bhi\b|\bhello\b|\bhey\b"
    r"|\bhow are you\b|\bhow(?:'s| is) it going\b|\bhow are things\b|\bwhat'?s up\b"
    r"|\bha{1,2}\b|\bthanks?\b|\bthank you\b|\bno thanks\b|\bcheers\b|\bbye\b|\bsee (?:you|ya)\b"
    r")",
    re.IGNORECASE,
)

# Imperative desktop commands that never matched a router tool. Anchored to the
# first word, so an open question (which opens with a question word or an
# article) is never caught here.
_COMMAND = re.compile(
    r"^\s*(?:"
    r"open|close|exit|quit|minimi[zs]e|maximi[zs]e|toggle"
    r"|play|pause|stop|resume|skip|mute|unmute|replay|shuffle"
    r"|put on|turn on|turn off|turn up|turn down|volume|brightness|dim|brighten"
    r"|scroll|swipe|click|press|type|dictate|dictation|transcript"
    r"|save|print|copy|paste|cut|delete|remove|rename|mark|archive|flag"
    r"|record|snapshot|capture|screenshot|screen ?shot|lock|unlock|flip|advance"
    r"|connect|disconnect|pair|unpair|switch|resize"
    r"|launch|start|kill"
    r")\b",
    re.IGNORECASE,
)

# Short turns that keep a conversation going; big only when the previous answer
# already came from the big brain, so the follow-up lands on the same brain.
_FOLLOW_UP = re.compile(
    r"(?:\band what about\b|\bwhat about\b|^why\??$|\bgo on\b|\btell me more\b"
    r"|\bkeep (?:going|on)\b|\bcontinue\b|\banything else\b|\bsay more\b)",
    re.IGNORECASE,
)


# The user's own word on who answers (#116 §2): spoken overrides win over every
# rule below. "Ask the big brain", "think hard about it", "go deep" force the big
# brain; "quick answer", "just quickly", "short answer" keep a turn small even
# when its wording would have escalated.
_FORCE_BIG = re.compile(
    r"(?:\b(?:ask|use|get|let|have)\s+(?:the\s+|your\s+)?(?:big|deep|smart|strong|expert)\s+brain\b"
    r"|\bbig brain\b[^.?!]{0,12}\b(?:this|it|that|on|please)\b"
    r"|\bthink (?:hard|harder|really hard|carefully|it through)\b"
    r"|\bgo deep(?:er)?\b|\bdeep dive\b|\btake your time\b|\bfull answer\b|\bthe long answer\b)",
    re.IGNORECASE,
)
_FORCE_SMALL = re.compile(
    r"(?:\bquick answer\b|\bshort answer\b|\bjust quickly\b|\bquickly,? just\b"
    r"|\bin (?:one|a few) words?\b|\bone[- ]liner\b|\bkeep it short\b|\btl;?dr\b)",
    re.IGNORECASE,
)


def spoken_override(text: str) -> BrainChoice | None:
    """ "big" or "small" when the user said which brain should answer, else None."""
    if _FORCE_SMALL.search(text):
        return "small"
    if _FORCE_BIG.search(text):
        return "big"
    return None


# Questions whose answers go stale the moment the world changes (vb07, #116):
# a current office holder, a price, the weather. The reply path looks these
# up before answering instead of trusting either brain's memory.
_LOOKUP = re.compile(
    r"(?:"
    r"\b(?:weather|forecast)\b"
    r"|\b(?:rain|rains|raining|snow|snows|snowing)\b[^.?]{0,24}"
    r"\b(?:today|tonight|tomorrow|now|afternoon|morning|evening|later)\b"
    r"|\bwho(?:'s| is| was)?\b[^?.?]{0,30}"
    r"\b(?:prime minister|president|pm|mayor|governor|chancellor|minister|chair(?:man|woman)|ce ?o|coach"
    r"|king|queen|senator|managing director|chairperson)\b"
    r"|\bprice\b|\bprice of\b|\bcosts?\b[^.?!]{0,20}\b(?:of|for|is|is it|a)\b|\bhow much\b"
    r")",
    re.IGNORECASE,
)


def needs_lookup(text: str) -> bool:
    """True when the answer must be looked up, not remembered: office holders, prices, weather.

    Pure and cheap, like ``choose_brain``: one regex pass. The reply path forces a
    web search for these turns even when auto mode would not have searched.
    """
    return bool(_LOOKUP.search(text))


def _question_count(text: str) -> int:
    return text.count("?")


def choose_brain(
    text: str,
    *,
    tool_hit: bool,
    last_brain: str | None,
    search_results: bool = False,
) -> BrainChoice:
    """Pick "small" or "big" for one turn. Pure and cheap: one pass of regexes.

    vx11: the small brain answers by default; only genuinely multi-step or
    hard phrasings ask for the big brain, and an open informational clause
    softens to the small brain once the web lookup brought results to answer
    from (``search_results``).
    """
    if tool_hit:
        return "small"
    override = spoken_override(text)
    if override is not None:
        return override
    if last_brain == "big" and _FOLLOW_UP.search(text):
        return "big"
    if _DEFN.search(text):
        return "small"
    if _SMALLTALK.search(text) and len(text.split()) <= 6:
        return "small"
    if _DEPTH.search(text):
        # "line by line", "step by step", "in detail": a task, not a lookup.
        return "big"
    if _OPEN.search(text):
        if _DEPTH.search(text):
            return "big"
        if search_results and _SOFT.search(text):
            return "small"
        return "big"
    if _CLOSED.search(text):
        return "small"
    if _question_count(text) >= 2:
        return "big"
    if len(text.split()) >= MIN_LONG_WORDS:
        return "big"
    if _CHITCHAT.search(text):
        return "small"
    if _COMMAND.search(text):
        return "small"
    # The vx11 flip: free text that matches none of the hard signals above is
    # small's to answer; the big brain is for depth, not for "we did not
    # recognise the wording".
    return "small"
