from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from voxa.agent import calc, datemath, dates, interpreter, livetv, lookups, radio, reminders, timertalk, worldtime
from voxa.agent.calendar_local import parse_time, split_when, spoken_time
from voxa.agent.convert import target_extension
from voxa.agent.deals import parse_request
from voxa.agent.everyday import plain_request
from voxa.agent.expenses import parse_amount
from voxa.agent.filematch import folder_key
from voxa.agent.hearing import normalize
from voxa.agent.helptext import topic_for
from voxa.agent.homeassistant import colour_payload
from voxa.agent.localmusic import STREAMING_APPS
from voxa.agent.mailflow import spoken_address
from voxa.agent.meeting_notes import relative_span
from voxa.agent.reservations import missing_details, parse_reservation
from voxa.agent.rides import parse_ride_request
from voxa.agent.talk import is_talk
from voxa.agent.tools import translate
from voxa.agent.tools.browser import site_url
from voxa.apps import clean_spoken_app_name, plausible_app_name
from voxa.ui.avatars import find_character, is_default_voice_name

__all__ = [
    "ROUTED_TOOLS",
    "ToolCall",
    "dictation_target",
    "is_compound",
    "is_start_dictation",
    "route",
    "route_spoken",
]


@dataclass(frozen=True, slots=True)
class ToolCall:
    tool: str
    args: dict[str, str]


class _LazyPattern:
    # vx30 (crhy/voxa#75): this module compiles 377 patterns at import time, a real
    # share of Voxa's startup, and one command rarely touches more than a handful of
    # them. Deferring each compile to its first use (then caching it) keeps the names
    # and call sites identical to re.Pattern while moving the work off the launch path.
    __slots__ = ("_spec", "_flags", "_compiled")

    def __init__(self, pattern: str, flags: int = 0) -> None:
        self._spec = pattern
        self._flags = flags
        self._compiled = None

    def _get(self):
        compiled = self._compiled
        if compiled is None:
            compiled = self._compiled = re.compile(self._spec, self._flags)
        return compiled

    def __getattr__(self, name: str):
        return getattr(self._get(), name)


_LEADING = _LazyPattern(
    r"^(?:please|can you|could you|would you|hey|hi|ok|okay)\b\s*[,:]?\s*",
    re.IGNORECASE,
)
_TRAILING = _LazyPattern(r"\s+(?:please|for me|thanks|thank you)$", re.IGNORECASE)
# A greeting or wake word Whisper wrote glued onto the first word of the command
# ("Heymark buy stamps as done" for "mark buy stamps as done").
_GLUED_LEADING = _LazyPattern(
    r"^(?:hey|hi|hello|ok|okay|voxa|vox|voxer|boxa|boxer|vaxa|foxa)(?=[a-z])",
    re.IGNORECASE,
)
# A filler word Whisper kept in front of the command ("up, read my notes", "uh, what's
# the weather" from the rc7 live run, 2026-12-12). Tried only when the whole text matched
# nothing, like _GLUED_LEADING, so a command that already routed can never change meaning.
_JUNK_LEADING = _LazyPattern(
    r"^(?:up|down|uh|um|hmm|oh|ah|well|so|yeah)\b\s*[,:]?\s*",
    re.IGNORECASE,
)
_QUESTION = _LazyPattern(r"(?:how|what|why|when|where|who)\b", re.IGNORECASE)
# "Would you run faster if you were in Rust" is a question about the assistant, not a
# "run"/"open" command. _prepare strips the polite lead ("would you"), so this checks
# the raw utterance; "can you" stays a command ("can you open spotify").
_QUESTION_OPEN = _LazyPattern(
    r"(?:would|could|should|will|shall|might|may|do|does|did)\s+you\b", re.IGNORECASE
)

_OPEN_MAIL = _LazyPattern(
    r"(?:open|check|go to|show|look at)\s+(?:my\s+)?(?:gmail|google mail|e-?mail|mail|inbox)",
    re.IGNORECASE,
)
# "any important email?", "how many unread emails?", "what's in my inbox?": read the
# inbox hands-free instead of opening it in the browser (#56, part 1). "show my email"
# and "check my inbox" deliberately stay with the browser, so their verbs are not here.
_MAIL_SUMMARY = _LazyPattern(
    r"\b[^.?!]*\b(?:unread|important|latest|recent)\s+(?:e-?mails?|mail|messages?|inbox)s?\b[^.?!]*"
    r"|\b(?:any|how many|how much|number of|count|what(?:'s|s)?|read|tell me)\b[^.?!]*"
    r"\b(?:in|from|to|in my|my)\s+(?:e-?mail|mail|inbox|mailing)s?\b(?!\s+address)[^.?!]*",
    re.IGNORECASE,
)
# "summarise" (#56, f657): a scope word with a singular email means the AI summary
# of the newest message; every other shape - no scope, a plural noun, "inbox" - is
# the newest-N inbox scan. Checked before _MAIL_READ so the verb is never read.
_MAIL_SUMMARISE = _LazyPattern(
    r"summar(?:ise|ize)(?:\s+(?:me|my|the))?(?:\s+(?P<scope>latest|recent|newest))?"
    r"\s+(?P<noun>e-?mails?|mail|inbox|messages?)(?:\s+to me)?",
    re.IGNORECASE,
)
# The singular nouns a scope word picks out for the newest-message summary:
# "summarise my latest email" is one message, "summarise my recent emails" is the scan.
_MAIL_SUMMARISE_SINGULAR = frozenset({"email", "e-mail", "mail", "message"})
# "read me the email from Sam": the body is spoken. Without a person or subject
# named it falls back to the summary.
_MAIL_READ = _LazyPattern(
    r"(?:"
    r"read\s+(?:me\s+)?(?:(?:the|an|that|this|my|your)\s+)?(?:e-?mail|mail|message)s?\b"
    r"|(?:read|open)\s+(?:me\s+)?(?:the|an|that|this)\s+(?:e-?mail|mail|message)s?\b"
    r"|read\s+(?:it|them|these)\b"
    r")"
    r"(?:\s+(?:from|about|regarding|for)\s+(?P<who>.+))?",
    re.IGNORECASE,
)
_MAIL_FIND = _LazyPattern(
    r"find\s+(?:my|the)?\s*(?:"
    r"(?P<tracking>tracking\s+numbers?|parcels?|packages?|deliver(?:y|ies)|shipments?)"
    r"|(?P<ticket>flights?|hotels?|bookings?|reservations?|tickets?|confirmations?|events?)"
    r"(?:\s+(?:flights?|hotels?|bookings?|reservations?|tickets?|confirmations?|events?))*"
    r")"
    r"(?:\s+from\s+(?P<who>.+))?",
    re.IGNORECASE,
)
_COMPOSE = _LazyPattern(
    r"(?:write|compose|start|draft|new)\s+(?:a|an|the)?\s*(?:new\s+)?(?:e-?mail|message)"
    r"(?:\s+in\s+gmail)?",
    re.IGNORECASE,
)
_PLAY_YT_MUSIC = _LazyPattern(r"play\s+(.+?)\s+on\s+youtube\s+music", re.IGNORECASE)
_PLAY_LATEST = _LazyPattern(r"play\s+(?:the\s+)?latest\s+(?:video\s+)?from\s+(.+)", re.IGNORECASE)
_SET_CHANNEL = _LazyPattern(r"my (?:you ?tube )?channel(?: name)? is (?:called )?(.+)", re.IGNORECASE)
_HELP_ASK = _LazyPattern(
    r"(?:what can you do|what do you do|what are you able to do|what can i (?:say|ask)(?: you)?|help|help me"
    r"|what are your (?:abilities|skills|commands))",
    re.IGNORECASE,
)
_REPORT_ASK = _LazyPattern(
    r"(?:send|file|submit|open|start|make|write|create)?\s*(?:a|an|the)?\s*(?:problem|bug|issue)\s+report(?:\s+please)?",
    re.IGNORECASE,
)
_HELP_TOPIC = _LazyPattern(
    r"(?:what can you do|what can i (?:say|do)|help(?: me)?) (?:with|about|for) (.+)"
    r"|(.+) help",
    re.IGNORECASE,
)
_TELL_TIME = _LazyPattern(
    r"(?:what(?:'s| is) the time|what time is it(?: now| right now)?|do you (?:have|know) the time"
    r"|tell me the time|time please)",
    re.IGNORECASE,
)
_WORLD_TIME = _LazyPattern(
    r"(?:what(?:'s| is) the time|what time is it|what time is it right now|tell me the time|current time)"
    r" (?:in|at) (?:the )?(.+)",
    re.IGNORECASE,
)
_TIME_DIFF = _LazyPattern(
    r"(?:what(?:'s| is) the time difference (?:between here and|with|to|from here to) (?:the )?(.+)"
    r"|how many hours (?:ahead|behind) is (?:the )?(.+)"
    r"|how far ahead is (?:the )?(.+))",
    re.IGNORECASE,
)
_TELL_DATE = _LazyPattern(
    r"(?:what(?:'s| is) (?:the|today'?s) date(?: today)?|what day is it(?: today)?"
    r"|what(?:'s| is) today(?:'?s date)?|what day of the week is it)",
    re.IGNORECASE,
)
# vfix9: identity questions are answered without the model - she never claims to be a person.
_IDENTITY = _LazyPattern(
    r"(?:are|were) you (?:a |an )?(?:real person|real human|real|alive|human|person|robot|machine)"
    r"|who are you"
    r"|what(?:'s| is) your name"
    r"|what (?:can|should) i call you"
    # vfix10 (rc10): "who are you" heard as "for you". Matched with fullmatch, so it only
    # counts as the whole utterance after the wake word - "this is for you" stays unmatched.
    r"|for you",
    re.IGNORECASE,
)
_DISK_SPACE = _LazyPattern(
    r"how much (?:disk |drive |hard drive |storage )?space (?:do i have|is (?:left|free)|have i got)"
    r"(?: left| free)?(?: on (?:my|the|this) (?:computer|disk|drive))?",
    re.IGNORECASE,
)
_MEMORY_FREE = _LazyPattern(
    r"how much (?:memory|ram) (?:is (?:free|left|available)|do i have(?: free| left)?)",
    re.IGNORECASE,
)
_GPU_STATUS = _LazyPattern(
    r"how hot is (?:my|the) (?:gpu|graphics card|video card)"
    r"|what(?:'s| is) (?:my|the) (?:gpu|graphics card) (?:temperature|temp|usage|doing|status)"
    r"|how is (?:my|the) (?:gpu|graphics card)(?: doing)?"
    r"|gpu (?:temperature|status|usage)",
    re.IGNORECASE,
)
# Which card Voxa's own brain runs on, and asking for it to be moved (crhy/voxa#113).
# Kept apart from _GPU_STATUS, which is about the card's temperature and load.
_GPU_BRAIN_WHERE = _LazyPattern(
    r"(?:which|what|where) (?:gpu|graphics card|card) (?:is )?voxa(?:'s)?(?: (?:brain|ai|model))?(?: (?:using|used|on|running|sitting|going))?"
    r"|voxa(?:'s)? (?:brain|ai|model) (?:gpu|graphics card|card)"
    r"|voxa(?:'s)? (?:brain|ai|model) on (?:a |the |which |another |other )?(?:gpu|graphics card|card)"
    r"|(?:which|what) (?:gpu|graphics card|card) (?:does|is) voxa (?:use|using|run|running)",
    re.IGNORECASE,
)
_GPU_BRAIN_MOVE = _LazyPattern(
    r"(?:put|move|switch|change|set) voxa(?:'s)?(?: (?:brain|ai|model))?(?: (?:on|onto|to|in))?(?: (?:the |a |an |another |her |discrete ))?(?:other|second|different|free|spare|discrete|main)? ?(?:gpu|graphics card|card)"
    r"|(?:keep|put|move|switch|set|use) voxa(?:'s)?(?: (?:brain|ai|model))?(?: on)? (?:on |to |in )?(?:the |her )?cpu"
    r"|(?:is )?voxa(?:'s)? (?:brain|ai|model) on (?:the |a |another )?(?:other |different |free |spare )?(?:gpu|graphics card|cpu)",
    re.IGNORECASE,
)
_CPU_STATUS = _LazyPattern(
    r"how hot is (?:my|the) (?:cpu|processor|computer)"
    r"|what(?:'s| is) (?:my|the) (?:cpu|processor) (?:temperature|temp|usage|load)"
    r"|cpu (?:temperature|usage|load)"
    r"|how busy is (?:my|the) (?:cpu|processor|computer)",
    re.IGNORECASE,
)
_SYSTEM_HEALTH = _LazyPattern(
    r"how is (?:my|the|this) (?:computer|pc|system|machine)(?: (?:doing|running))?"
    r"|system (?:health|status)(?: (?:check|report))?"
    r"|is (?:my|the) (?:computer|pc) (?:ok|okay|healthy|overheating)"
    r"|(?:run )?(?:a )?health check",
    re.IGNORECASE,
)
_BATTERY_LEVEL = _LazyPattern(
    r"(?:how much battery (?:is left|do i have(?: left)?)|what(?:'s| is) (?:the|my) battery"
    r"(?: level| percentage)?|battery (?:level|status))",
    re.IGNORECASE,
)
_WHY_SLOW = _LazyPattern(
    r"why (?:is|are) (?:my |the |this )?(?:computer|pc|machine|system|it|everything|things|stuff|performance) (?:so |very |too |really |extremely )?(?:slow|laggy|sluggish|lagging|slowing(?: down)?)"
    r"|why (?:is|are)? ?(?:everything|things|it) (?:so )?slow"
    r"|why so slow"
    r"|what(?:'s| is) (?:slowing|lagging)(?: down)?(?: (?:my|the|this)? ?(?:computer|pc|machine|system|it|everything|things|stuff))?"
    r"|what(?:'s| is) (?:using|eating|hogging|consuming) (?:all |all of )?(?:the|my|this)? ?(?:cpu|processor)(?: (?:usage|power|time|load))?",
    re.IGNORECASE,
)
_WHY_MEMORY = _LazyPattern(
    r"what(?:'s| is) (?:using|eating|hogging|consuming|taking(?: up)?|using up) (?:all |all of )?(?:my|the) (?:memory|ram)",
    re.IGNORECASE,
)
_TROUBLE = _LazyPattern(
    r"(?:is |do you (?:see|notice|think) )?(?:anything|something) (?:wrong|unusual|odd|weird|amiss)(?: going on)?(?: with (?:my|the|this) (?:computer|pc|system|machine))?"
    r"|(?:is |do you (?:see|notice) )?there (?:anything|something) (?:wrong|unusual|odd|weird)(?: with (?:my|the|this) (?:computer|pc|system|machine))?(?: going on)?"
    r"|any (?:problems|issues|trouble|errors|warnings)(?: with (?:my|the|this) (?:computer|pc|system|machine))?"
    r"|(?:diagnose|troubleshoot|check for problems|check for issues)(?: with| on)? (?:the|my|this)? ?(?:pc|computer|system|machine|it)?",
    re.IGNORECASE,
)
_SET_GITHUB_OWNER = _LazyPattern(
    r"my (?:git ?hub|get hub) (?:user ?name|name|account|handle)(?: is)? (?:called )?(.+)",
    re.IGNORECASE,
)
_NOISE_ON = _LazyPattern(
    r"(?:(?:turn|switch|set)\s+(?:the\s+)?(?:adaptive\s+)?noise\s+cancellation\s+on"
    r"|(?:enable)\s+(?:the\s+)?(?:adaptive\s+)?noise\s+cancellation)",
    re.IGNORECASE,
)
_NOISE_OFF = _LazyPattern(
    r"(?:(?:turn|switch|set)\s+(?:the\s+)?(?:adaptive\s+)?noise\s+cancellation\s+off"
    r"|(?:disable)\s+(?:the\s+)?(?:adaptive\s+)?noise\s+cancellation)",
    re.IGNORECASE,
)
_NOISE_GET = _LazyPattern(
    r"is\s+(?:the\s+)?(?:adaptive\s+)?noise\s+cancellation\s+on",
    re.IGNORECASE,
)
_SET_EMAIL = _LazyPattern(r"(?:my )?(.+?)(?:'s|s')? e-?mail(?: address)? is (.+)", re.IGNORECASE)
_GET_EMAIL = _LazyPattern(r"what(?:'s| is) (?:my )?(.+?)(?:'s|s')? e-?mail(?: address)?", re.IGNORECASE)
_FORGET_EMAIL = _LazyPattern(r"forget (?:my )?(.+?)(?:'s|s')? e-?mail(?: address)?", re.IGNORECASE)
# The personal profile (#41): your name, your home address, your phone number. Plain
# facts, kept in the settings file, so they may be read back out loud; a secret goes
# to the keyring instead and is never said back.
# Up to three words, and none that only a longer sentence has ("My name is on the list", #235).
_SET_NAME = _LazyPattern(
    r"(?:please )?my name is (?!(?:not|on|in|at|the|an?|hard|easy|also|very|so|too|just|really|important|misspelled|wrong)\b)"
    r"((?:(?!(?:and|but|or|because|so|that|which|is|was|by)\b)[^\s,.;]+(?:\.(?=\s))?\s*){1,3})(?:,? by the way)?",
    re.IGNORECASE,
)
_GET_NAME = _LazyPattern(
    r"(?:please )?(?:what|which)(?:'s| is)? +(?:my |the )?name(?: do (?:you|i) have)?"
    r"|do you (?:know|remember) (?:my name|what my name is)",
    re.IGNORECASE,
)
_FORGET_NAME = _LazyPattern(r"(?:please )?forget (?:my |the )?name", re.IGNORECASE)
_SET_ADDRESS = _LazyPattern(
    r"(?:my )?(?:home )?address is (?!(?:(?:still |exactly )?the same|not|still|also|wrong|different|unchanged|private|secret|hard|easy|a|too|very"
    r"|on (?:the|my|your))\b)(.+)",
    re.IGNORECASE,
)
_GET_ADDRESS = _LazyPattern(
    r"(?:please )?(?:what|which)(?:'s| is)? +(?:my |the |your )?(?:home )?address"
    r"(?: do (?:you|i) have)?",
    re.IGNORECASE,
)
_FORGET_ADDRESS = _LazyPattern(r"(?:please )?forget (?:my |the |your )?(?:home )?address", re.IGNORECASE)
_SET_PHONE = _LazyPattern(
    r"(?:my )?(?:home |cell |mobile )?(?:phone|telephone|landline)(?: number)? is (.+)",
    re.IGNORECASE,
)
_GET_PHONE = _LazyPattern(
    r"(?:please )?(?:what|which)(?:'s| is)? +(?:my |the |your )?(?:home |cell |mobile )?"
    r"(?:phone|telephone|landline)(?: number)?(?: do (?:you|i) have)?",
    re.IGNORECASE,
)
_FORGET_PHONE = _LazyPattern(
    r"(?:please )?forget (?:my |the |your )?(?:home |cell |mobile )?(?:phone|telephone|landline)(?: number)?",
    re.IGNORECASE,
)
_PLAY_YT_ON = _LazyPattern(r"(?:play|watch|put on)\s+(.+?)\s+on\s+youtube", re.IGNORECASE)
# "play boz skaggs on my audacious", "play UFO in my Audacious player" -> the Music folder, in that app (#109).
_PLAY_ON_APP = _LazyPattern(
    r"(play|open|put on|listen to)\s+(.+?)\s+(?:on|in|with|using)\s+(?:my\s+|the\s+)?(.+?)"
    r"(?:\s+(?:music\s+)?(?:player|app|application))?",
    re.IGNORECASE,
)
_OPEN_MEDIA_APPS = frozenset({"audacious", "vlc", "vlc media player", "rhythmbox"})
_RESUME_APP = _LazyPattern(
    r"(?:play|resume|continue)\s+(?:the\s+)?(?:currently\s+loaded\s+|current\s+)?"
    r"(?:playlist|queue)\s+(?:on|in|with|using)\s+(?:my\s+|the\s+)?(.+?)"
    r"(?:\s+(?:music\s+)?(?:player|app|application))?",
    re.IGNORECASE,
)
_NOW_PLAYING = _LazyPattern(
    r"what(?:'s| is)\s+(?:the\s+)?(?:song|track|music|video)\s+(?:playing|on)(?:\s+now)?"
    r"|what\s+(?:song|track|music|video)\s+is\s+(?:playing|on)(?:\s+now)?"
    r"|what(?:'s| is)\s+playing(?:\s+now)?|what\s+am\s+i\s+listening\s+to",
    re.IGNORECASE,
)
_NOT_AN_APP = frozenset({"youtube", "you tube", "yt", "youtube music", "spotify", "radio", "tv", "television", "repeat", "loop",
                        "shuffle", "speaker", "speakers", "headphones", "full screen", "fullscreen", "background",
                        "volume", "low", "high"})
_BRIEFING = _LazyPattern(
    r"good\s+(?:morning|afternoon|evening)|brief\s+me|(?:give\s+me\s+)?(?:my\s+|the\s+)?(?:daily\s+|morning\s+)?briefing"
    r"|what\s+does\s+my\s+day\s+look\s+like|what(?:'s|\s+is)\s+on\s+(?:for\s+)?today",
    re.IGNORECASE,
)
_SAY_IN = _LazyPattern(
    r"(?:how\s+(?:do\s+(?:i|you)|would\s+(?:i|you))\s+say|say|translate|what(?:'s|\s+is))\s+(.+?)\s+(?:in|into|to)\s+([a-z]+)",
    re.IGNORECASE,
)
# Interpreter mode (#66): one session alternating two languages live. The pair may
# be named in the request ("interpreter mode english and spanish") or left out, in
# which case the tool asks for it.
_INTERPRETER_START = _LazyPattern(
    r"(?:(?:start|begin|resume|enter|use|try)\s+(?:live\s+)?|(?:live\s+)?)"
    r"(?:interpreter(?:\s+mode)?|interpreting|interpret)(?:\s+(.*))?",
    re.IGNORECASE,
)
# Words that carry no language, so "interpreter mode now" still asks for the pair.
_INTERPRETER_TAIL_FILLERS = frozenset({"mode", "live", "real", "time", "now", "please", "again", "session", "for", "me", "on"})
_INTERPRETER_STOP = _LazyPattern(
    r"(?:stop|end|leave|exit|quit|disable|(?:turn|switch)\s+off)\s*(?:(?:the|my|live)\s+)?"
    r"(?:interpreter\s+mode|interpreting|interpreter|interpretation)(?:\s+(?:now|mode))?",
    re.IGNORECASE,
)
# Only the plural object: "switch languages" flips the pair, while "switch to Spanish"
# stays a reply-language request.
_INTERPRETER_SWITCH = _LazyPattern(
    r"(?:switch|swap|change|flip|alternate)\s*(?:(?:the|my|our)\s+)?"
    r"(?:interpreter\s+|interpreting\s+)?(?:languages|sides)(?:\s+(?:now|back|again|in\s+interpreter\s+mode))?",
    re.IGNORECASE,
)
_INTERPRETER_STATUS = _LazyPattern(
    r"(?:what|which)\s+(?:the\s+|my\s+)?(?:languages?|sides?|language\s+pair)"
    r"(?:\s+(?:am\s+i|do\s+i|are\s+we)\s+(?:interpreting|interpreter(?:\s+mode)?|in\s+interpreter\s+mode)"
    r"|\s+(?:in|of|now|this|mode|pair)\b(?:\s+.*)?|\s+it\s+(?:interpreting|in\s+interpreter\s+mode))?"
    r"|(?:what|how)\s+(?:'s|is|are)\s+(?:the\s+|my\s+)?interpreter(?:\s+mode)?(?:\s+.*)?"
    r"|(?:is|am\s+i)\s+(?:the\s+|my\s+)?interpreter(?:\s+mode)?\s+(?:on|active|running|in\s+use)"
    r"|(?:interpreter(?:\s+mode)?)\s+(?:status|state)"
    r"|(?:which|what)\s+side\s+(?:speaks|is\s+it|goes|answers)\b(?:\s+.*)?",
    re.IGNORECASE,
)
_RADIO_PLAY = _LazyPattern(
    r"(?:play|put\s+on|turn\s+on|listen\s+to|tune\s+(?:in\s+)?to)\s+(?:the\s+|some\s+|me\s+some\s+)?"
    r"(?:(.+?)\s+)?(?:internet\s+)?radio(?:\s+station)?",
    re.IGNORECASE,
)
# A bare station request with no verb at all: "Business Lounge Radio" (#134). It is a noun
# phrase ending in radio, so words like "I heard it on the radio" stay in the chat.
_RADIO_BARE = _LazyPattern(r"([a-z][a-z0-9'-]*(?:\s+[a-z0-9'-]+){0,3})\s+(?:internet\s+)?radio(?:\s+station)?",
                         re.IGNORECASE)
_RADIO_BARE_STOP = frozenset(
    {"i", "you", "we", "they", "it", "this", "that", "on", "in", "at", "to", "of", "for", "from",
     "with", "about", "was", "is", "are", "be", "and", "or", "but", "the", "a", "an", "my",
     "your", "his", "her", "its", "our", "their", "me", "us", "him", "them", "internet", "fm",
     "what", "how", "why", "when", "where", "who",
     "list", "hear", "heard", "play", "put", "listen", "turn", "watch", "change", "stop",
     "pause", "resume", "switch", "start", "say", "find", "search", "volume", "louder", "quieter"}
)
# "change to Windows 7 dark theme", "switch the desktop theme to mac", "use the ubuntu theme" (#115)
_CHANGE_THEME = _LazyPattern(
    r"(?:change|switch|set)\s+(?:the\s+|my\s+)?(?:desktop\s+)?theme\s+to\s+(?:the\s+)?(.+?)(?:\s+theme)?"
    r"|(?:change|switch)\s+to\s+(?:the\s+)?(.+?)\s+theme|(?:use|apply)\s+(?:the\s+)?(.+?)\s+theme",
    re.IGNORECASE,
)
_PLAY_ANY = _LazyPattern(r"(?:play|put\s+on|listen\s+to)\s+(.+)", re.IGNORECASE)
_RADIO_LIST = _LazyPattern(
    r"(?:what|which)\s+(?:radio\s+)?stations\s+(?:do\s+you\s+have|are\s+there|can\s+you\s+play)"
    r"|list\s+(?:the\s+|your\s+)?(?:radio\s+)?stations",
    re.IGNORECASE,
)
_RADIO_WHAT = _LazyPattern(
    r"(?:what|which)\s+(?:radio\s+)?station\s+is\s+(?:this|playing|that)|what\s+genre\s+is\s+this(?:\s+station)?",
    re.IGNORECASE,
)
_PLAY_MUSIC_QUERY = _LazyPattern(r"play\s+music\s+(.+)", re.IGNORECASE)
_PLAY_SOME_MUSIC = _LazyPattern(r"play\s+(?:some\s+)?music", re.IGNORECASE)
_LISTEN_TO = _LazyPattern(r"listen\s+to\s+(.+)", re.IGNORECASE)
_PUT_ON_SOME = _LazyPattern(r"put\s+on\s+some\s+(.+)", re.IGNORECASE)
_PLAY_YT = _LazyPattern(r"(?:play|put on)\s+(.+?)(?:\s+on\s+youtube)?", re.IGNORECASE)
_WATCH_ANY = _LazyPattern(r"watch\s+(.+?)(?:\s+on\s+youtube)?", re.IGNORECASE)
_GENRE = r"(?:jazz|rock|classical|blues|lo-?fi|hip\s?hop|country|metal|ambient|reggae|soul|funk|pop|techno|house|folk|piano|guitar)"
_MOOD = r"(?:relaxing|upbeat|chill|calm)"
_PLAY_MUSIC_BY = _LazyPattern(r"play\s+music\s+by\s+(.+)", re.IGNORECASE)
_PLAY_GENRE_MUSIC = _LazyPattern(r"play\s+(?:(?:some|a little|a bit of)\s+)?(.+?)\s+music", re.IGNORECASE)
_PLAY_SOMETHING_MOOD = _LazyPattern(r"play\s+something\s+(" + _MOOD + r")", re.IGNORECASE)
_PLAY_SOME_GENRE = _LazyPattern(r"play\s+(?:some|a little|a bit of)\s+(" + _GENRE + r")", re.IGNORECASE)
_PLAY_THE_SONG = _LazyPattern(r"play\s+the\s+song\s+(.+)", re.IGNORECASE)
_PLAY_BY_ARTIST = _LazyPattern(r"play\s+(.+?)\s+by\s+(.+)", re.IGNORECASE)
_PLAY_THE_VIDEO = _LazyPattern(
    r"play\s+(?:me\s+)?(?:the|an?|some)\s+(?:youtube\s+)?(?:videos?|movie|trailer|episode)\s+(?:(?:about|of|with|for|on(?!\s+youtube\b))\s+)?(.+)", re.IGNORECASE
)
_PLAY_VIDEO_SUFFIX = _LazyPattern(r"play\s+(.+?)\s+video", re.IGNORECASE)
_SEARCH_YT = _LazyPattern(r"search\s+youtube\s+for\s+(.+)", re.IGNORECASE)
_FIND_YT = _LazyPattern(r"find\s+(.+?)\s+on\s+youtube", re.IGNORECASE)
_SEARCH_WEB = _LazyPattern(
    r"search\s+(?:the\s+)?(?:web|google|online|internet)\s+for\s+(.+)", re.IGNORECASE
)
_GOOGLE = _LazyPattern(r"google\s+(.+)", re.IGNORECASE)
_LOOK_UP = _LazyPattern(
    r"look\s*up\s+(?!the\s+company\b)(?!.*\bon\s+wikipedia$)(.+)",
    re.IGNORECASE,
)
_IMAGE_SEARCH_FOR = _LazyPattern(
    r"(?:image|picture|photo)\s+search\s+(?:for\s+)?(.+)", re.IGNORECASE
)
_IMAGE_SEARCH_DO = _LazyPattern(
    r"do\s+an?\s+(?:brave\s+)?image\s+search\s+(?:for|of)\s+(.+)", re.IGNORECASE
)
_IMAGE_LOOK_LIKE = _LazyPattern(r"what\s+does\s+(.+?)\s+look\s+like", re.IGNORECASE)
# "Give me directions to X", "how do I get to X", "navigate to X", "take me to X" -> Google Maps directions.
_DIRECTIONS = _LazyPattern(
    r"(?:(?:can you |could you |please )?(?:give me|get me|get|show me|show|find|i need|i want)\s+)?"
    r"(?:driving |walking |biking |cycling |transit |bus |the )?directions?\s+(?:to|for)\s+(.+)"
    r"|how do i get to\s+(?!(?:know|be|see|sleep|meet|talk|work with|like|love|feel|do|have|make|live|speak)\b)(?:the\s+)?(.+)"
    r"|navigate (?:me )?to\s+(.+)|take me to\s+(?!(?:the stars|church|heaven|your leader)$)(.+)",
    re.IGNORECASE,
)
# "Where is the nearest X", "find the closest X", "nearest X" and "X near me" -> Google Maps search.
# Channel names distinctive enough to play without the word "TV" ("watch Al Jazeera").
_TV_NAMES = frozenset(
    livetv.clean_request(name) for channel in livetv.CHANNELS for name in (channel.name, *channel.aliases)
) - {"news", "world news", "space", "dw", "d w"}
_DIRECTIONS_FROM = _LazyPattern(
    r"(?:(?:can you |could you |please )?(?:give me|get me|get|show me|show|find|i need|i want)\s+)?"
    r"(?:(?:driving |walking |biking |cycling |transit |bus |the )?(?:directions?|route|way)|navigate(?: me)?"
    r"|how (?:do|can|would) i get|how to get|take me|drive(?: me)?)"
    r"\s+from\s+(?:the\s+)?(.+?)\s+to\s+(?:the\s+)?(.+)",
    re.IGNORECASE,
)
_DIRECTIONS_LOOSE = _LazyPattern(
    r"(?:(?:can you |could you |please )?(?:give me|get me|show me|show|find|i need|i want)\s+)?"
    r"(?:(?:the\s+)?(?:route|way|best way|fastest way|quickest way)\s+to|how (?:can|would) i get to|how to get to"
    r"|drive (?:me )?to|guide me to|map (?:me )?(?:a route )?to)\s+(?:the\s+)?(.+)",
    re.IGNORECASE,
)
_TV_LIST = _LazyPattern(
    r"(?:what|which)\s+(?:live\s+)?(?:tv\s+|television\s+)?channels\s+(?:do\s+you\s+have|are\s+there|can\s+you\s+play)"
    r"|(?:list|show(?:\s+me)?)\s+(?:the\s+|your\s+)?(?:live\s+)?(?:tv|television)\s+(?:channels|stations)",
    re.IGNORECASE,
)
_TV_PLAY = _LazyPattern(
    r"(?:open|play|watch|put\s+on|turn\s+on|show(?:\s+me)?|start)\s+(?:the\s+|some\s+)?"
    r"(?:live\s+|internet\s+)*(?:tv|television)",
    re.IGNORECASE,
)
_TV_CHANNEL = _LazyPattern(r"(?:open|play|watch|put\s+on|turn\s+on|show(?:\s+me)?|start)\s+(?:the\s+)?(.+)", re.IGNORECASE)
_LOCAL_WEATHER = _LazyPattern(
    r"(?:(?:show|tell|give)(?:\s+me)?\s+|what(?:'s| is)\s+|how(?:'s| is)\s+|check\s+|open\s+)?(?:the\s+|my\s+)?"
    r"(?:local\s+)?(?:weather|forecast|weather\s+forecast)(?:\s+(?:like|report))?"
    r"(?:\s+(?:today|tonight|tomorrow|right\s+now|outside|here|near\s+me|in\s+my\s+area"
    r"|for\s+(?:today|tonight|tomorrow|this week|this weekend)))?",
    re.IGNORECASE,
)
_WEATHER_IN = _LazyPattern(
    r"(?:(?:show|tell|give)(?:\s+me)?\s+|what(?:'s| is)\s+|how(?:'s| is)\s+|check\s+)?(?:the\s+)?"
    r"(?:weather|forecast)(?:\s+like)?\s+(?:in|for|at)\s+(.+)",
    re.IGNORECASE,
)
# Trailing time words after a place ("the weather in Paris tomorrow"): the forecast
# already answers now, today and tomorrow, so the time is not part of the place and
# would break the geocode (Open-Meteo has no place called "Paris tomorrow").
_WEATHER_TIME_TAIL = _LazyPattern(
    r"(?:\s+(?:this\s+|tomorrow\s+|on\s+|this\s+coming\s+)?"
    r"(?:morning|noon|afternoon|evening|tonight|tonite|today|tomorrow|now|later|soon|right\s+now))+$",
    re.IGNORECASE,
)
# "is it going to rain this afternoon": the forecast answers that exactly, and the
# forecast beats a search engine for it.
_RAIN_ASK = _LazyPattern(
    r"(?:is|will|does|would) it (?:going to\s+|be\s+)?(?:rain|rains|raining|snow|snows|snowing"
    r"|storm\w*|hail\w*)"
    r"(?:\s+(?:this\s+|tomorrow\s+|on\s+|this\s+coming\s+)?"
    r"(?:morning|noon|afternoon|evening|tonight|tonite|today|tomorrow|now|later|soon|right\s+now))*",
    re.IGNORECASE,
)
_WHERE_AM_I = _LazyPattern(
    r"where\s+am\s+i(?:\s+(?:right\s+now|now))?|what(?:'s| is)\s+my\s+location|what\s+(?:city|town)\s+am\s+i\s+in"
    r"|where\s+do\s+you\s+think\s+i\s+am",
    re.IGNORECASE,
)
_LOCAL_NEWS = _LazyPattern(
    r"(?:play|show(?:\s+me)?|open|watch|put\s+on|what(?:'s| is))\s+(?:the\s+|my\s+|some\s+|a\s+)?local\s+news"
    r"(?:\s+(?:today|tonight|now|near\s+me|in\s+my\s+area))?",
    re.IGNORECASE,
)
_NEWS_PAGE = _LazyPattern(
    r"(?:open|show|go\s+to)(?:\s+to)?\s+the\s+news(?:\s+page)?|open\s+the\s+local\s+news\s+page",
    re.IGNORECASE,
)
_LOCAL_EVENTS = _LazyPattern(
    r"(?:(?:show(?:\s+me)?|find(?:\s+me)?|what(?:'s| is)|is\s+there(?:\s+any)?|any)\s+)?(?:the\s+|some\s+)?"
    r"(live\s+music|concerts?|events|shows|things\s+to\s+do|comedy(?:\s+shows?)?|farmers\s+markets?)"
    r"(?:\s+(?:on|happening|playing|going\s+on))?"
    r"(?:\s+(tonight|today|tomorrow|this\s+weekend|this\s+week))?"
    r"\s+(?:in\s+my\s+area|near\s+me|around\s+here|nearby|in\s+town|locally)"
    r"(?:\s+(tonight|today|tomorrow|this\s+weekend|this\s+week))?",
    re.IGNORECASE,
)
_NEAREST = _LazyPattern(
    r"(?:where(?:'s| is| are)\s+|find\s+(?:me\s+)?|show\s+(?:me\s+)?|what(?:'s| is)\s+)?"
    r"(?:the\s+|a\s+)?(?:nearest|closest)\s+(.+)",
    re.IGNORECASE,
)
_NEAR_ME = _LazyPattern(r"(?:find\s+(?:me\s+)?|show\s+(?:me\s+)?|where(?:'s| is| are)\s+)?(?:a\s+|an\s+|the\s+)?(.+?)\s+(?:near me|nearby|around here|close to me)", re.IGNORECASE)
# "book a table for four at Luigi's on Friday at seven": the restaurant's booking page, pre-filled.
# A booking with everything said opens the page; a partial one is said back and asked for.
_RESERVATION_PAGE = _LazyPattern(
    r"(?:(?:fill|pre[- ]?fill|open|show|load|go\s+to)\s+(?:the\s+|her\s+|a\s+|his\s+|their\s+)?)?"
    r"(?:restaurant\s+|online\s+|booking\s+|reservation\s+)*(?:booking|reservation)\s+page",
    re.IGNORECASE,
)
_IMAGE_OF = _LazyPattern(
    r"(?:show\s+me|find|look\s+for|search\s+for|get)\s+(?:\w+\s+)?"
    r"(?:images|pictures|photos|pics)\s+of\s+(.+)",
    re.IGNORECASE,
)
_IMAGE_BARE = _LazyPattern(
    r"(?:images|pictures|photos|pics)\s+of\s+(.+)", re.IGNORECASE
)
_IMAGE_KIND = _LazyPattern(
    r"(?:show\s+me|find(?:\s+me)?|look\s+for|search\s+for|get(?:\s+me)?|pull\s+up|bring\s+up)\s+"
    r"(?:some\s+|a\s+few\s+|more\s+)?(.+?)\s+(?:images|pictures|photos|pics|wallpapers)",
    re.IGNORECASE,
)
_IMAGE_OWN_WORDS = frozenset({"my", "the", "your", "our", "these", "those", "all my"})
_LOCATION_SET = _LazyPattern(
    r"(?:i[\u2019']?m\s+in|my\s+location\s+is)\s+(.+)", re.IGNORECASE
)
_LOCATION_USE = _LazyPattern(r"use\s+(.+?)\s+as\s+my\s+location", re.IGNORECASE)
_LOCATION_FORGET = _LazyPattern(r"forget\s+my\s+location", re.IGNORECASE)
_URL = _LazyPattern(r"(?:open|go to|visit|navigate to)\s+([^\s]+)", re.IGNORECASE)
_SITE_TLDS = "com|org|net|io|edu|gov|co|us|uk|ca|de|info|tv|app|dev|ai|me|xyz"
# "Open open air ships dot com", "go to spaced linux .org": a spoken web address, words run together.
_SPOKEN_URL = _LazyPattern(
    r"(?:open|go to|visit|navigate to|bring up|show me)\s+(?:the\s+website\s+)?(.+?)\s*(?:\s+dot\s+|\.)\s*"
    rf"({_SITE_TLDS})",
    re.IGNORECASE,
)
# Whisper glues "open" onto the address it heard ("Voxa openspacedlinux.com" ->
# "openspacedlinux.com", "Voxa opensupermox.me." -> "opensupermox.me"). The command is still
# open + that address; vx20 never lets a glued domain fall through to chat.
_OPEN_GLUED_URL = _LazyPattern(
    rf"open([a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*\.(?:{_SITE_TLDS}))\.?",
    re.IGNORECASE,
)
# An address whose words stand alone with no dot at all ("open spaced linux com",
# "open rhye music com"). Only ordinary words: "open the app and go to me tv" is not a site.
_OPEN_TLD_WORD = _LazyPattern(
    rf"(?:open|go to|visit|navigate to|bring up|show me)\s+((?:[a-z0-9-]{{1,24}}\s+){{1,3}})({_SITE_TLDS})\b",
    re.IGNORECASE,
)
_OPEN_TLD_STOP = frozenset(
    "the a an this that these those my your our me to in for and or go open app website site page home it some any new one another other".split()
)
# "Summarize this website", "tell me about rhymusic.com": read the page once and say what it says.
_SUMMARIZE_SITE = _LazyPattern(
    r"(?:summari[sz]e|sum up|explain|describe) (?:the|this|that|my|your)? ?(?:whole )?(?:web ?site|web ?page|website|site|page)(?: (?:about|of|for) (?P<site>\S.*))?"
    r"|tell me (?:something|anything|more) about (?:the|this|that|my|your)? ?(?:web ?site|web ?page|website|site|page)(?: (?P<site2>\S.*))?"
    r"|tell me about (?:the |this |that )?(?:web ?site|website|site|page) (?P<site3>\S.*)"
    r"|tell me about (?P<site4>[a-z0-9-]+(?:\.[a-z0-9-]+)+)"
    r"|tell me about (?P<site5>[a-z0-9-]+(?:\s+dot\s+[a-z0-9-]+)+)",
    re.IGNORECASE,
)
_SITE = _LazyPattern(r"(?:open|go to|visit)\s+(.+)", re.IGNORECASE)
_PLAY_PAUSE = _LazyPattern(
    r"(?:pause|resume)(?:\s+(?:the\s+)?(?:music|video|song|playback|radio|tv|television|vlc))?",
    re.IGNORECASE,
)
_NEXT = _LazyPattern(
    r"(?:next|skip)(?:\s+(?:the\s+)?(?:song|track|video))?", re.IGNORECASE
)
# Bulk mail clean-up (#56, f660): the spoken clean-up verbs for the mailbox route to
# the mail_clean tool (f636), which archives newsletters and reports the unsubscribe
# links. A bare "email" noun is deliberately not here: "clean up my email" is text
# clean-up and stays with cleanup_text below.
_MAIL_CLEAN = _LazyPattern(
    r"clean\s+(?:up|out)?\s*(?:my|the)?\s*(?:inbox|newsletters?|mail)"
    r"|unsubscribe\s+(?:from\s+)?(?:my|the)?\s*newsletters?"
    r"|archive\s+(?:my|the)?\s*(?:newsletters?|inbox|mail)",
    re.IGNORECASE,
)
_CLEANUP_TEXT = _LazyPattern(
    r"clean\s+up\s+(?:the|this|that|my|it)(?:\s+(?:text|writing|paragraph|sentence|selection|document|email))?",
    re.IGNORECASE,
)
_FIX_TEXT = _LazyPattern(
    r"fix\s+(?:the|this|that|my|it)(?:\s+(?:text|writing|grammar|spelling|paragraph|sentence|selection|document|email))?",
    re.IGNORECASE,
)
_PROOFREAD = _LazyPattern(
    r"proofread\s+(?:this|it|that|(?:the\s+)?(?:text|writing|paragraph|sentence|selection|document|email))",
    re.IGNORECASE,
)
_EDIT_CLARITY = _LazyPattern(r"edit\s+(?:this|it)\s+for\s+clarity", re.IGNORECASE)
_CLEANUP_SELECTION = _LazyPattern(
    r"clean\s+up\s+(?:this|the|my|that)\s+(?:selection|paragraph|sentence)", re.IGNORECASE
)
_FIX_SELECTION = _LazyPattern(
    r"fix\s+(?:this|the|my|that)\s+(?:selection|paragraph|sentence)", re.IGNORECASE
)
_CLEAN_IT_UP = _LazyPattern(r"clean\s+(?:this|it|that)\s+up", re.IGNORECASE)
_CLEANUP_DOCUMENT = _LazyPattern(
    r"(?:clean\s+up|fix|proofread)\s+(?:"
    r"(?:the|this|that|my)\s+document|(?:the\s+|this\s+|my\s+)?(?:whole|entire)\s+(?:document|text|thing|page|email)"
    r"|all\s+(?:of\s+)?(?:the|this|my)\s+text|everything\s+in\s+(?:the|this)\s+(?:window|document))",
    re.IGNORECASE,
)
_READ_SELECTION = _LazyPattern(
    r"read (?:that|this|it|the selection|the selected text|what i selected)(?: to me| out loud| aloud)?",
    re.IGNORECASE,
)
_READ_THIS_FILE = _LazyPattern(
    r"read (?:this|that|the selected|the) (?:text )?file(?: to me| out loud| aloud)?", re.IGNORECASE
)
_READ_FILE = _LazyPattern(
    r"read (?:me )?(?:the |my )?(?:text )?file (?:called |named )?(.+?)(?: to me| out loud| aloud)?",
    re.IGNORECASE,
)
_RECITE_BY = _LazyPattern(
    r"(?:recite|read|say)\s+(?:me\s+)?(?:a|an|some|one|another)\s+poem\s+(?:by|from)\s+(.+)", re.IGNORECASE
)
_RECITE_TITLE = _LazyPattern(r"recite\s+(?:me\s+)?(?!(?:a|an|some|one|another)\s+poem\b)(.+?)(?:\s+by\s+(.+))?", re.IGNORECASE)
_READ_CLIPBOARD = _LazyPattern(
    r"(?:what(?:'s| is) (?:on|in) (?:my |the )?clipboard|read (?:my |the )?clipboard(?: to me)?)",
    re.IGNORECASE,
)
_SUMMARIZE_SELECTION = _LazyPattern(
    r"(?:summari[sz]e|sum up) (?:that|this|it|the selection|the selected text)(?: for me)?"
    r"|give me (?:a|the) summary of (?:that|this|the selection)",
    re.IGNORECASE,
)
_COPY_FILE = _LazyPattern(r"copy (?:the )?(?:file )?(.+?) from (.+?) to (.+)", re.IGNORECASE)
_MOVE_FILE = _LazyPattern(r"move (?:the )?(?:file )?(.+?) from (.+?) to (.+)", re.IGNORECASE)
_TRASH_FILE = _LazyPattern(
    r"(?:delete|trash|remove) (?:the )?(?:file )?(.+?) (?:from|in) (.+)", re.IGNORECASE
)
# vrel6 (crhy/voxa#161): emptying the trash is permanent, so "yes, empty the
# trash" carries the confirm word through to the tool, like form_submit (#63).
_EMPTY_TRASH = _LazyPattern(
    r"(?:yes,?\s+)?empty (?:the |my )?(?:trash|rubbish|recycle bin)(?: can)?", re.IGNORECASE
)
_LARGE_FILES = _LazyPattern(
    r"(?:find|locate|show)(?: me)?(?: all)?(?: the)? files (?:bigger|larger) than (\d+) ?"
    r"(megabytes?|gigabytes?|mb|gb|megs?|gigs?)",
    re.IGNORECASE,
)
_FIND_FILE = _LazyPattern(
    r"(?:find|locate|where is|where's) (?:the |my |a )?file (?:called |named? )?(.+)", re.IGNORECASE
)
_FILE_CONTENTS = _LazyPattern(
    r"(?:search|look in|look through)(?: my | the | all )?(?:(?:all |any |every |the |my )*"
    r"(documents?|downloads?|files?|folders?|my computer|my machine))\s+for\s+(.+)"
    r"|(?:find|locate|show)(?: me)?(?: all)?(?: the)? files? "
    r"(?:(?:containing|mentioning)|(?:that|which) (?:contains?|mentions?|contain|mention)|with)"
    r"(?: the words?| the phrase| the text)?\s+(.+)"
    r"|which files? (?:that |the |any )?(?:contains?|mentions?|containing|mentioning)"
    r"(?: the words?| the phrase| the text)?\s+(.+)",
    re.IGNORECASE,
)
_OPEN_FOLDER = _LazyPattern(
    r"(?:open|show)(?: me)? (?:my |the )?(.+?) (?:folder|directory)", re.IGNORECASE
)
_LIST_FOLDER = _LazyPattern(
    r"(?:what(?:'s| is)|list(?: the files)?) in (?:my |the )?(.+?)(?: folder| directory)?",
    re.IGNORECASE,
)
_RENAME_FILE = _LazyPattern(
    r"rename (?:the )?(?:file )?(.+?) (?:in|from) (.+?) to (.+)", re.IGNORECASE
)
_MAKE_FOLDER = _LazyPattern(
    r"(?:create|make|add) (?:a )?(?:new )?(?:folder|directory) (?:called |named )?(.+?) in (.+)",
    re.IGNORECASE,
)
_HIDDEN_FILES = _LazyPattern(
    r"(show|check|turn on|hide|uncheck|turn off|toggle) hidden files",
    re.IGNORECASE,
)
_PREVIOUS = _LazyPattern(
    r"previous\s+(?:song|track|video)|go\s+back\s+a\s+song", re.IGNORECASE
)
_VOLUME_UP = _LazyPattern(
    r"volume\s+up|louder|turn\s+(?:it|the\s+volume)\s+up|turn\s+up\s+(?:the\s+)?volume",
    re.IGNORECASE,
)
_VOLUME_DOWN = _LazyPattern(
    r"volume\s+down|quieter|turn\s+(?:it|the\s+volume)\s+down|turn\s+down\s+(?:the\s+)?volume",
    re.IGNORECASE,
)
_STOP = _LazyPattern(r"stop\s+(?:the\s+)?(?:music|video|playback|radio)", re.IGNORECASE)
_SKIP_AHEAD = _LazyPattern(r"skip\s+ahead|forward\s+(?:30\s+)?seconds?", re.IGNORECASE)
_GO_BACK_30 = _LazyPattern(r"go\s+back\s+(?:30\s+)?seconds", re.IGNORECASE)
_MUTE = _LazyPattern(r"(?:un)?mute(?:\s+(?:the\s+)?(?:music|video|computer|sound|pc))?", re.IGNORECASE)
_PERCENT_WORDS = _LazyPattern(calc.NUMBER_WORDS + r" percent\b", re.IGNORECASE)
_SET_VOLUME = _LazyPattern(r"(?:set|turn|put|change|bring|raise|lower)\s+(?:(?:up|down)\s+)?(?:the\s+)?volume\s+(?:(?:up|down)\s+)?(?:to|of|at)\s+(\d{1,3})\s*(?:percent|%)?", re.IGNORECASE)
_VOLUME_NUM = _LazyPattern(r"volume\s+(\d{1,3})(?:\s*(?:percent|%))?", re.IGNORECASE)
_MAX_VOLUME = _LazyPattern(r"max(?:imum)?\s+volume", re.IGNORECASE)
_HALF_VOLUME = _LazyPattern(r"half\s+volume", re.IGNORECASE)
_GET_VOLUME = _LazyPattern(r"what(?:'s| is)?\s+the\s+volume|current\s+volume", re.IGNORECASE)
# crhy/voxa#192: "Set level for me" for the SELECTED microphone. The mic word is
# required, so "set the volume to 50" stays the speakers' tool; "input level" is
# accepted with or without the mic word. Questions ("what is my mic level") and
# statements ("my mic is broken") never match: only the imperative verbs above.
_MIC_LEVEL = _LazyPattern(
    r"(?:set|calibrate|adjust|fix|change|tune|measure|raise|lower|auto[- ]?set|auto[- ]?calibrate)"
    r"\s+(?:up\s+|down\s+)?(?:my|the|your)?\s*(?:microphone|mic|mike)(?:'s)?\s+"
    r"(?:level|volume|gain|input(?:\s+level)?)(?:\s+for\s+me)?",
    re.IGNORECASE,
)
_MIC_CALIBRATE = _LazyPattern(
    r"(?:calibrate|auto[- ]?calibrate)\s+(?:my|the|your)?\s*(?:microphone|mic|mike)(?:'s)?"
    r"(?:\s+level|\s+for\s+me)?",
    re.IGNORECASE,
)
_MIC_INPUT_LEVEL = _LazyPattern(
    r"(?:set|calibrate|adjust|fix|change|tune|measure)\s+(?:my|the)?\s*"
    r"(?:microphone\s+|mic\s+)?input\s+(?:level|gain)(?:\s+for\s+me)?",
    re.IGNORECASE,
)
_MIC_LEVEL_UNDO = _LazyPattern(
    r"(?:undo|revert|restore|put\s+back)\s+(?:my|the|your)?\s*(?:microphone|mic|mike)(?:'s)?\s+"
    r"(?:level|volume|gain)(?:\s+for\s+me)?",
    re.IGNORECASE,
)
_CUBE_RIGHT = _LazyPattern(r"(?:rotate|spin|turn)\s+(?:the\s+)?cube\s+(?:to\s+the\s+)?right", re.IGNORECASE)
_CUBE_LEFT = _LazyPattern(r"(?:rotate|spin|turn)\s+(?:the\s+)?cube\s+(?:to\s+the\s+)?left", re.IGNORECASE)
_CUBE_SPIN = _LazyPattern(r"(?:spin|start\s+spinning|keep\s+spinning)\s+(?:the\s+)?cube", re.IGNORECASE)
_CUBE_SPIN_STOP = _LazyPattern(r"stop\s+(?:spinning|the\s+cube|spinning\s+the\s+cube)", re.IGNORECASE)
_ZOOM_IN_MORE = _LazyPattern(r"zoom\s+in\s+more", re.IGNORECASE)
_ZOOM_IN = _LazyPattern(r"zoom\s+in", re.IGNORECASE)
_ZOOM_LEFT = _LazyPattern(r"zoom\s+left", re.IGNORECASE)
_ZOOM_RIGHT = _LazyPattern(r"zoom\s+right", re.IGNORECASE)
_HOME_TURN_ON = _LazyPattern(r"(?:turn|switch)\s+on\s+(?:the\s+)?(.+)", re.IGNORECASE)
_HOME_TURN_OFF = _LazyPattern(r"(?:turn|switch)\s+off\s+(?:the\s+)?(.+)", re.IGNORECASE)
_HOME_TURN_SUFFIX = _LazyPattern(r"turn\s+(?:the\s+)?(.+?)\s+(on|off)", re.IGNORECASE)
_HOME_DIM = _LazyPattern(r"dim\s+(.+?)\s+to\s+(\d+)\s*(?:percent|%)", re.IGNORECASE)
_HOME_THERMOSTAT = _LazyPattern(r"set\s+the\s+thermostat\s+to\s+(\d+)", re.IGNORECASE)
_HOME_SET = _LazyPattern(r"set\s+(.+?)\s+to\s+(\d+)\s*(?:percent|%|degrees?|\u00b0)?", re.IGNORECASE)
_HOME_SCENE = _LazyPattern(r"(?:run|start|activate)\s+(?:the\s+)?(.+?)\s+scene", re.IGNORECASE)
_HOME_STATUS = _LazyPattern(r"is\s+(?:the\s+)?(.+?)\s+(on|off|open|closed|locked)", re.IGNORECASE)
_HOME_APP_NOUNS = frozenset({"computer", "pc", "laptop", "it", "the computer", "my computer", "my pc", "my laptop"})
_HOME_COVER = _LazyPattern(r"(open|close)\s+(?:the\s+)?(.+)", re.IGNORECASE)
# "open the door" is a home command only when the words name something a cover
# moves, so "open the browser" and "close the text editor" still mean apps.
_HOME_COVER_NOUNS = frozenset(
    {
        "door", "doors", "gate", "gates", "garage", "garages", "cover", "covers",
        "blind", "blinds", "shutter", "shutters", "curtain", "curtains", "hatch",
        "hatches",
    }
)
# vrel6 (crhy/voxa#161): "yes, unlock the door" carries the confirm word to
# the tool, like form_submit (#63). Named groups keep the capture stable.
_HOME_LOCK = _LazyPattern(
    r"(?:yes,?\s+)?(?P<action>lock|unlock)\s+(?:the\s+)?(?P<name>.+)", re.IGNORECASE
)
_HOME_LOCK_NOUNS = frozenset(
    {"door", "doors", "lock", "locks", "gate", "gates", "garage", "deadbolt", "latch", "padlock"}
)
_HOME_TOGGLE = _LazyPattern(r"toggle\s+(?:the\s+)?(.+)", re.IGNORECASE)
# "list my home devices" is the way to ask what Voxa can see; a "what …" question
# is answered by the web rules before the home rules are tried.
_HOME_DEVICES = _LazyPattern(r"(?:list|show)\s+(?:my\s+|the\s+)?(?:home\s+)?devices?", re.IGNORECASE)
_HOME_COLOUR = _LazyPattern(r"(?:set|change|make)\s+(?:the\s+)?(.+?)\s+(?:to|in)\s+(.+)", re.IGNORECASE)
# A colour command needs a device to colour in: these names belong to other rules
# even when the word after "to" happens to be a colour.
_HOME_COLOUR_STOPS = frozenset(
    {
        "character", "characters", "theme", "volume", "level", "mode", "language",
        "temperature", "thermostat", "screen", "desktop", "it", "this", "that",
        "yourself", "myself", "name", "colour", "color",
    }
)
_PRESS_KEY = _LazyPattern(
    r"press\s+(enter|tab|escape|backspace|space|home|end|delete)", re.IGNORECASE
)
_BARE_KEYS = {
    "select all",
    "copy",
    "paste",
    "undo",
    "redo",
    "save",
    "new tab",
    "close tab",
}
_THAT = r"(?:that|this|it|what (?:you|i) (?:just )?said|your (?:last )?answer)"
_TYPE = _LazyPattern(r"(?:type|write|dictate|enter)\s+(.+)", re.IGNORECASE)
_SAY_TEXT = _LazyPattern(r"say\s+(.+)", re.IGNORECASE)
_REPEAT_AFTER_ME = _LazyPattern(r"repeat\s+after\s+me\s+(.+)", re.IGNORECASE)
# "Say that again slower" (#245). Without this it said the words "that again slower".
_REPEAT_SLOWER = _LazyPattern(
    r"(?:say|repeat) (?:that|it)(?: again| once more| one more time)?(?:,? but)?(?: a (?:bit|little)| more| much)? (?P<how>slower|slowly|faster|quicker)(?: this time)?"
    r"|(?P<how2>slower|slowly) (?:this time|once more|again)",
    re.IGNORECASE,
)
# "That" alone is what was just said, not the word "that" (#247).
_WRITE_THAT_DOWN = _LazyPattern(
    rf"(?:write|note|jot|take) (?:(?P<a>{_THAT}) down|down (?P<e>{_THAT}))|(?:make|take|write|add|leave) (?:me )?a note (?:of|about|with) (?P<b>{_THAT})|note (?P<c>{_THAT})"
    rf"|(?:add|save|put) (?P<d>{_THAT}) (?:to|in|into|as) (?:my notes|a note)",
    re.IGNORECASE,
)
_TYPE_THAT = _LazyPattern(rf"(?:type|write|enter|dictate) (?P<a>{_THAT})(?: (?:here|in here|out|for me|in this window))?", re.IGNORECASE)
_REMEMBER_THAT = _LazyPattern(r"(?:remember|don't forget|memorize) (?P<a>that|this|what (?:you|i) (?:just )?said)(?: for (?:me|later))?|keep (?P<b>that|this) in mind", re.IGNORECASE)
_REMEMBERS = _LazyPattern(r"\s*remember (?:that|this)\s*\?", re.IGNORECASE)  # a question about the past, not a wish
_REPEAT_LAST = _LazyPattern(
    r"(?:say|repeat)\s+(?:that|(?:that|it)\s+(?:again|one\s+more\s+time|once\s+more))|what\s+did\s+you\s+say",
    re.IGNORECASE,
)
# Task vdict10 (crhy/voxa#188): "read that back" has a deterministic answer - the last
# dictation - and must never reach the model. Deliberately narrow, and distinct from
# _READ_SELECTION ("read that": the screen selection aloud) and _REPEAT_LAST ("repeat
# that": Voxa's own last reply).
_READ_BACK = _LazyPattern(
    r"read\s+(?:that|it|this)\s+back(?:\s+to\s+me)?"
    r"|read\s+back\s+(?:what\s+i\s+(?:said|dictated|typed)|everything\s+i\s+(?:said|dictated|typed)|my\s+dictation)"
    r"|what\s+did\s+i\s+(?:just|now)\s+(?:dictate|say|type)",
    re.IGNORECASE,
)
# The local, opt-in turn log of crhy/voxa#116 §6: "show my turn log" speaks the
# summary and names the file, "clear my turn log" deletes it. Deliberately narrow,
# and matched before the generic delete/cancel rules further down.
_TURN_LOG_SHOW = _LazyPattern(
    r"(?:"
    r"(?:show|display|read|print|summarize|summarise|review)(?: me)?(?: my| the| voxa'?s| her)? turn logs?"
    r"|turn logs?(?: summary)?"
    r"|what (?:did )?(?:i|you) log (?:about )?turns?"
    r"|how many turns (?:are|were|have been) logged)",
    re.IGNORECASE,
)
_TURN_LOG_CLEAR = _LazyPattern(
    r"(?:clear|delete|erase|remove|wipe|forget)(?: my| the| voxa'?s| her)? turn logs?"
    r"|turn log (?:clear|delete|reset)",
    re.IGNORECASE,
)
_COPY_THAT = _LazyPattern(r"copy (?:that|this)", re.IGNORECASE)
_NEW_TAB = _LazyPattern(r"(?:open|add|create)\s+(?:a\s+)?new tab", re.IGNORECASE)
_SAVE_FILE = _LazyPattern(
    r"(?:save\s+(?:the\s+|this\s+)?(?:file|document)(?:\s+as\s+(\S+))?"
    r"|save\s+as\s+(\S+))",
    re.IGNORECASE,
)
_LOAD_FILE = _LazyPattern(r"(?:load|open)\s+(?:the\s+|a\s+|this\s+)?(?:file|document)", re.IGNORECASE)
_CLOSE_FILE = _LazyPattern(r"(?:close|quit|exit)\s+(?:the\s+|this\s+)?(?:file|document)", re.IGNORECASE)
_NEW_DOC = _LazyPattern(r"(?:create|start|make)?\s*(?:a\s+)?new\s+(?:document|file)", re.IGNORECASE)
_DOCUMENT = _LazyPattern(
    r"^(?:a|an|the)?\s*(?:new\s+)?(?:e-?mail|message|document|report|letter|essay|"
    r"note|notes|post|article|memo|draft|resume|summary)",
    re.IGNORECASE,
)
_SEND = _LazyPattern(r"send\s+(?:it|the\s+email|this\s+email|the\s+message)", re.IGNORECASE)
_OPEN_APP = _LazyPattern(
    r"(?:(?:i\s+need\s+to|try\s+to)\s+)?(?:open|launch|start|run)\s+(.+)", re.IGNORECASE
)
_OPEN_FILE_FOLDER = _LazyPattern(
    r"open (?:the |my )?(?:file|document) (?:called |named )?(.+?) (?:in|from|on) (.+)",
    re.IGNORECASE,
)
_OPEN_FILE = _LazyPattern(
    r"open (?:the |my )?(?:file|document) (?:called |named )?(.+)",
    re.IGNORECASE,
)
_INSTALL_APP = _LazyPattern(
    r"open spaced bazaar and install (.+)"
    r"|(?:please )?install (.+?)(?: (?:from|with|using|in|through) (?:spaced )?(?:bazaar|flathub|the app store|the store))?",
    re.IGNORECASE,
)
_UNINSTALL_APP = _LazyPattern(
    r"(?:uninstall|remove the (?:app|program)|delete the (?:app|program)) (.+)",
    re.IGNORECASE,
)
_INSTALL_SKIP = (
    "ollama",
    "updates",
    "the updates",
    "all updates",
    "the latest updates",
    "all the latest updates",
    "the high face",
    "the neural face",
    "it",
    "that",
    "this",
)
_CLOSE_WINDOW = _LazyPattern(
    r"close (?:this|it|that|the app|(?:this|the|that) window)", re.IGNORECASE
)
_CLOSE_APP = _LazyPattern(
    r"(?:close|quit|exit|kill|shut down)\s+(?:the\s+)?(\w+(?:\s+\w+){0,4})", re.IGNORECASE
)
_CLOSE_YOURSELF = _LazyPattern(
    r"(?:close|quit|exit)\s+(?:yourself|voxa)"
    r"|shut\s+yourself\s+down"
    r"|goodbye\s+voxa",
    re.IGNORECASE,
)
_LOCK_SCREEN = _LazyPattern(
    r"lock (?:the |my )?(?:screen|computer|pc|desktop)|lock it|lock up", re.IGNORECASE
)
_SWITCH_TO = _LazyPattern(
    r"(?:switch to|go to|focus|bring up)\s+(\w+(?:\s+\w+){0,4})"
    r"|show\s+me\s+(?!images\b|pictures\b|photos\b|pics\b|a\b|an\b|the\b|some\b|how\b|what\b)"
    r"(\w+(?:\s+\w+){0,2})",
    re.IGNORECASE,
)
_CHARACTER_CHANGE = _LazyPattern(
    r"(?:change\s+(?:the\s+)?characters?\s*(?:to\s+)?|be\s+)([a-z][\w'-]*)",
    re.IGNORECASE,
)
_LIST_CHARACTERS = _LazyPattern(
    r"(?:list|show)\s+(?:the\s+)?(?:available\s+)?characters?"
    r"|who can you be"
    r"|what characters (?:can|do) you (?:be|have)",
    re.IGNORECASE,
)

_MINIMIZE_ALL = _LazyPattern(
    r"(?:minimi[sz]e|hide)\s+(?:everything|all(?:\s+(?:of\s+)?(?:the|my))?(?:\s+open)?"
    r"\s+(?:windows|apps|applications|programs))"
    r"|show\s+(?:me\s+)?(?:the\s+|my\s+)?desktop",
    re.IGNORECASE,
)
_RESTORE_ALL = _LazyPattern(
    r"(?:restore|unminimi[sz]e)\s+(?:everything|all(?:\s+(?:of\s+)?(?:the|my))?(?:\s+open)?"
    r"\s+(?:windows|apps|applications|programs))"
    r"|bring\s+(?:everything|all)\s+back",
    re.IGNORECASE,
)
_MINIMIZE_APP = _LazyPattern(
    r"(?:minimi[sz]e|hide)\s+(\w+(?:\s+\w+){0,4})", re.IGNORECASE
)
_MAXIMIZE_APP = _LazyPattern(
    r"(?:maximi[sz]e)\s+(\w+(?:\s+\w+){0,4})|make\s+(\w+(?:\s+\w+){0,4})\s+(?:bigger|full size)",
    re.IGNORECASE,
)
_RESTORE_APP = _LazyPattern(
    r"(?:restore|bring back|unminimi[sz]e)\s+(\w+(?:\s+\w+){0,4})", re.IGNORECASE
)
_MINIMIZE_ACTIVE = _LazyPattern(
    r"(?:minimi[sz]e|hide)\s+(?:this|it|that|the window|the app|window|app)", re.IGNORECASE
)
_MINIMIZE_SELF = _LazyPattern(
    r"(?:minimi[sz]e|hide)\s+(?:yourself|your\s+window|voxa|the\s+voxa\s+window)", re.IGNORECASE
)
_MAXIMIZE_SELF = _LazyPattern(
    r"(?:maximi[sz]es?)\s+(?:yourself|your\s+window|voxa|the\s+voxa\s+window)"
    r"|make\s+(?:yourself|your\s+window)\s+(?:bigger|full\s+(?:size|screen))",
    re.IGNORECASE,
)
_WHATS_OPEN = _LazyPattern(
    r"(?:what(?:'s| is) open"
    r"|what(?: programs| apps| windows)? (?:do i have|are) open"
    r"|list (?:the |my )?(?:open )?windows"
    r"|which (?:programs|apps|windows) are (?:open|running))",
    re.IGNORECASE,
)
_WHICH_WINDOW = _LazyPattern(
    r"(?:what window (?:is|was) this"
    r"|which window (?:is|was) (?:this|in front|active)"
    r"|what(?:'s| is| was) (?:this|the active|the current) window"
    r"|what am i looking at)",
    re.IGNORECASE,
)
_MAXIMIZE_ACTIVE = _LazyPattern(
    r"(?:maximi[sz]e)\s+(?:this|it|that|the window|the app|window|app)"
    r"|make\s+(?:this|it|that|the window|the app|window|app)\s+(?:bigger|full\s+(?:size|screen))"
    r"|full\s*screen",
    re.IGNORECASE,
)
_RESTORE_ACTIVE = _LazyPattern(
    r"(?:restore|bring back|unminimi[sz]e)\s+(?:this|it|that|the window|the app|window|app)", re.IGNORECASE
)
_UNDO_FILE = _LazyPattern(
    r"undo that"
    r"|undo the (?:move|copy|rename|delete|last file action)"
    r"|put (?:it|that|the file) back"
    r"|move it back"
    r"|bring (?:it|that) back"
    r"|restore (?:it|that|the file)",
    re.IGNORECASE,
)

_TIMER_SET = _LazyPattern(
    r"(?:(?:set|start)\s+(?:a\s+|the\s+|an\s+)?)?"
    r"(?:(?P<dur>(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s+(?:minutes?|hours?|seconds?))\s+timer"
    r"|timer\s*(?:for\s+|of\s+)?(?P<dur2>.+))",
    re.IGNORECASE,
)
_REMIND_TO = _LazyPattern(r"remind\s+me\s+to\s+(.+?)\s+(?:in|at)\s+(.+)", re.IGNORECASE)
_REMIND_WHEN = _LazyPattern(r"remind\s+me\s+(in|at)\s+(.+?)\s+to\s+(.+)", re.IGNORECASE)
_LIST_REMINDERS = _LazyPattern(
    r"(?:what(?:\s+are)?|any|list|show(?:\s+me)?|read(?:\s+me)?)\s+(?:the\s+|my\s+)?(?:timers?\s*(?:and|or)\s*)?"
    r"(?:reminders?|timers?)\s*(?:do\s+i\s+have|are\s+(?:set|running))?",
    re.IGNORECASE,
)
_CANCEL_TIMERS_TOO = _LazyPattern(
    r"cancel\s+(?:(?:my|all|the)\s+)*(?:timers\s+and\s+(?:(?:my|all|the)\s+)*reminders"
    r"|reminders\s+and\s+(?:(?:my|all|the)\s+)*timers)(?:\s+now)?",
    re.IGNORECASE,
)
_CANCEL_REMINDERS = _LazyPattern(
    r"cancel\s+(?:(?:my|all|the)\s+)*reminders?(?:\s+now)?",
    re.IGNORECASE,
)
_TAKE_NOTE = _LazyPattern(
    r"(?:take|make|write|add|save) (?:a |this |down a )?note(?:,|:)?(?: that| saying| to| of)?(?:,|:)? (.+)",
    re.IGNORECASE,
)
_NOTE_SAYS = _LazyPattern(r"note (?:that |down )?(.+)", re.IGNORECASE)
_WRITE_DOWN = _LazyPattern(r"(?:write|jot) (?:this|that) down:? (.+)", re.IGNORECASE)
_READ_NOTES = _LazyPattern(
    r"(?:read|what are|show me|tell me) (?:me )?my notes|what(?:'s| is) in my notes|do i have any notes"
    # vfix10 (rc10): "hey, read my notes" heard as "So, three notes" - a mangled verb. A
    # quantity before "notes" is a list cue on its own; a bare "note" stays take_note.
    r"|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|hundred)\s+notes\b",
    re.IGNORECASE,
)
_DELETE_LAST_NOTE = _LazyPattern(r"(?:delete|remove|erase|scratch) (?:my |the )?last note", re.IGNORECASE)
_OPEN_NOTES = _LazyPattern(r"open (?:my )?notes", re.IGNORECASE)
# A list is named either by a word that can only mean one ("shopping", "to-do") or by any word followed
# by "list" ("packing list"). A bare unknown word is not a list: "what's on TV", "what's on my calendar".
_LIST_KNOWN = r"to[- ]?do|todo|task|tasks|shopping|grocery|groceries"
_LIST = rf"(?:my |the )?(?:(?:{_LIST_KNOWN})(?: list)?|(?!clipboard\b)[a-z]+ list)"
_LIST_NAMED = rf"(?:my |the )?(?:{_LIST_KNOWN}|(?!clipboard\b)[a-z]+(?: plan)?) list"
# Whisper often drops the last letter of "add" ("can you at finish the report to my to-do list").
_LIST_ADD = _LazyPattern(rf"(?:add|ad|at|put) (?P<item>.+?) (?:to|on) (?P<list>{_LIST})", re.IGNORECASE)
# "I've finished the report to my to-do list" (mangled "add finish the report to my to-do list"):
# the words name a list, so the item is being added, not marked done.
_LIST_ADDED = _LazyPattern(
    rf"(?:i(?:'?ve| have)? (?:just )?)finished (?P<item>.+?) (?:to|on|in) (?P<list>{_LIST})",
    re.IGNORECASE,
)
# "Order a taxi" was a grocery order, and "book me a cab" a table in a restaurant (#243).
# "Get me a ride home" (#254): "ride" is the generic vehicle, like "cab" and "taxi".
_A_RIDE = _LazyPattern(
    r"(?:(?:order|get|call|book|find|hail)|i (?:need|want)|i'd like) (?:me |us )?(?:a |an |the )?(?:taxi|cab|uber|lyft|ride)(?! (?:company|driver|number|app|support)\b)(?: .*)?",
    re.IGNORECASE,
)
# Ordering/delivering groceries is its own intent, not the shopping list: it must not
# steal "add X to my shopping list" (which stays on list_add) or any list phrase.
_GROCERY_ORDER = _LazyPattern(
    r"(?:"
    r"(?:order|deliver|delivery)\s+(?:(?:me|us)\s+)?(?:my\s+|the\s+|some\s+)?"
    r"(?P<items>.+?)"
    r"(?:\s+(?:from|at)\s+(?P<store>.+?))?"
    r"(?:\s+(?:for\s+(?:home\s+)?(?:grocery\s+)?delivery|to\s+be\s+delivered))?"
    r"|"
    r"(?:get|have)\s+(?:my\s+|the\s+|some\s+)?"
    r"(?P<gitems>groceries|grocery|food|produce)\s+delivered"
    r"(?:\s+(?:from|at)\s+(?P<gstore>.+))?"
    r")",
    re.IGNORECASE,
)
_PRESENTATION = _LazyPattern(
    r"(?:make|create|build|give|do)\s+(?:me\s+)?(?:a\s+)?"
    r"(?:(?P<count>\d+|one|two|three|four|five|six|seven|eight)\s+slides?"
    r"|presentation|slide\s+deck|deck|slides?)\s+"
    r"(?:about|on|regarding)\s+(?P<topic>.+)",
    re.IGNORECASE,
)
_FINANCE_SORT = _LazyPattern(
    r"(?:organise|organize|sort|file) (?:my |the )?(?:financial|finance) (?:documents?|docs?|papers?)",
    re.IGNORECASE,
)
_FINANCE_UNDO = _LazyPattern(r"undo (?:the |my )?(?:filing|sorting|sort)", re.IGNORECASE)
_FINANCE_KIND = r"(?:invoices?|receipts?|warrant(?:y|ies)|tax|(?:(?:bank )?statements?))"
_FINANCE_COUNT = _LazyPattern(
    rf"(?:"
    rf"how many (?P<kind1>{_FINANCE_KIND})(?: (?:do i have|are there))?"
    rf"|where (?:are|is) (?:my |the )?(?P<kind2>{_FINANCE_KIND})"
    rf")",
    re.IGNORECASE,
)
_FAMILY_ADD = _LazyPattern(
    r"(?:add|put) (?P<event>.+?) for (?P<person>[a-z]+) (?:on |for )?(?P<when>.+)",
    re.IGNORECASE,
)
_FAMILY_WEEK = _LazyPattern(r"what(?:'s| is) on for (?:the |our )?family(?: this week)?", re.IGNORECASE)
_FAMILY_REMOVE = _LazyPattern(r"(?:remove|delete) (?P<person>[a-z]+)'s (?P<event>.+)", re.IGNORECASE)
_TRAVEL_OPTIONS = _LazyPattern(
    r"(?:"
    r"(?:my |the )?(?P<what>flight|train|bus|connection) (?:to|for) (?P<place>.+?) "
    r"(?:was |got |is )?(?P<problem>cancelled|canceled|delayed)"
    r"|(?:i )?missed (?:my |the )?(?P<what2>flight|train|bus|connection) (?:to|for) (?P<place2>.+)"
    r")"
    r"(?:\s+(?:what are my options|what can i do|options|what now).*)?",
    re.IGNORECASE,
)
_HOTEL_OPTIONS = _LazyPattern(
    r"(?:"
    r"(?:find|book|get|grab|reserve|need|want|look for|search for)\s+"
    r"(?:(?:a|an|some|the)\s+)?"
    r"(?:hotel|motel)(?:\s+rooms?)?\b"
    r"|(?:a|the)\s+(?:hotel|motel)(?:\s+rooms?)?\b"
    r")"
    r"(?:\s+(?:in|near|around|at)\s+(?P<city>.+?))?"
    r"(?:\s+(?:from|on)\s+(?P<check_in>.+?)(?:\s+(?:to|until|till)\s+(?P<check_out>.+?))?)?"
    r"(?:\s+(?:for|with)\s+(?P<guests>\d+|one|two|three|four|five|six|seven|eight)\s+(?:guests?|people|adults?|nights?))?",
    re.IGNORECASE,
)
_DOC_EXTRACT = _LazyPattern(
    r"(?:"
    r"what (?:are|is) the (?:dates?|amounts?|details?|important details?)"
    r"(?: and (?:amounts?|dates?|details?))? in (?P<n1>.+)"
    r"|read the (?:important )?details? (?:from|in|of) (?P<n2>.+)"
    r"|what does (?P<n3>.+?) say about .+"
    r")",
    re.IGNORECASE,
)
_TRAVEL_DOC_NOUN = (
    r"passport|visa|licen[cs]e|id|identification|insurance|registration|"
    r"green card|credit card|sim card|certificate|health certificate|vaccination"
)
_TRAVEL_DOC_ADD = _LazyPattern(
    rf"(?:remember|note|save|store)\s+(?:my\s+|the\s+)?(?P<doc>{_TRAVEL_DOC_NOUN})\s+"
    rf"(?:that\s+)?(?:it\s+)?expires?\s+(?:on\s+|in\s+|by\s+)?(?P<expires>.+)",
    re.IGNORECASE,
)
_TRAVEL_DOC_WHEN = _LazyPattern(
    rf"when does (?:my\s+|the\s+)?(?P<doc>{_TRAVEL_DOC_NOUN})\s+expire[s]?",
    re.IGNORECASE,
)
_TRAVEL_DOC_LIST = _LazyPattern(
    r"(?:what|which) travel documents (?:do i have|i have|are there|do you have)"
    r"|(?:list|show)(?: me)? (?:my )?travel documents",
    re.IGNORECASE,
)
_TRAVEL_DOC_FORGET = _LazyPattern(
    rf"(?:forget|delete|remove|drop) (?:my\s+|the\s+)?(?P<doc>{_TRAVEL_DOC_NOUN})\b",
    re.IGNORECASE,
)
_EVENT_NOUN = (
    r"birthday party|birthday|dinner party|dinner|barbecue|barbeque|bbq|cookout|"
    r"picnic|wedding|gathering|get[- ]?together|reunion|fundraiser|celebration|"
    r"feast|banquet|party"
)
_EVENT_PLAN = _LazyPattern(
    rf"(?:help me )?(?:plan|organise|organize|arrange)\s+(?:an?\s+|the\s+|my\s+)?"
    rf"(?P<event>{_EVENT_NOUN})\s*(?P<tail>.*)",
    re.IGNORECASE,
)
_CONVO_SUMMARY = _LazyPattern(
    r"(?:summarize|summarise|sum up|recap)(?: (?:our|the|this|my))? conversation"
    r"|what did we (?:decide|agree)(?: on)?"
    r"|what are my action items(?: from (?:this|our) conversation)?",
    re.IGNORECASE,
)
_TRIP_DAYS = r"one|two|three|four|five|six|seven|weekend"
_TRIP_NOUN = r"trip|trips|itinerary|itineraries|getaway|getaways|vacation|vacations|holiday|holidays|weekend"
_TRIP_PLAN = _LazyPattern(
    rf"(?:plan|make) (?:an? |my )?(?:(?P<days>{_TRIP_DAYS})|(?P<noun>{_TRIP_NOUN}))(?P<tail>.+)",
    re.IGNORECASE,
)
_TRIP_DAY_WORD = _LazyPattern(r"\b(one|two|three|four|five|six|seven|weekend)\b", re.IGNORECASE)
_TRIP_CONNECTOR = _LazyPattern(r"\b(?:to|in|for)\b", re.IGNORECASE)
_TRIP_READ = _LazyPattern(
    r"(?:read|show) (?:me )?(?:my |the )?(?:trip|itinerary|getaway|vacation|holiday)(?: (?:to|for))? (?P<place>.+)",
    re.IGNORECASE,
)
_TRIP_FORGET = _LazyPattern(
    r"(?:forget|delete|remove) (?:my |the )?(?:trip|itinerary|getaway|vacation|holiday)(?: (?:to|for))? (?P<place>.+)",
    re.IGNORECASE,
)
_PROJECT_STEPS = _LazyPattern(
    r"break down (?P<g1>.+?)(?: into steps)?"
    r"|help me plan (?P<g2>.+)"
    r"|what are the steps to (?P<g3>.+)"
    r"|make a plan for (?P<g4>.+)",
    re.IGNORECASE,
)
_BACKUP_NOW = _LazyPattern(
    r"back up (?:my |voxa(?:'s)? )?(?:data|notes|lists|files|everything)"
    r"|(?:make|create) a backup",
    re.IGNORECASE,
)
_BACKUP_LAST = _LazyPattern(
    r"when (?:was|did) (?:my |the )?last backup(?: run| happen)?"
    r"|do i have a backup",
    re.IGNORECASE,
)
_SORT_PREVIEW = _LazyPattern(
    r"(?:how|what) (?:do|does|would|will|should) (?:my |the )?(.+?) (?:folder|directory)? (?:sort|sorts|sorted)"
    r"|(?:preview|sort) (?:my |the )?(.+?) (?:folder|directory)?",
    re.IGNORECASE,
)
_MEAL_IDEA = _LazyPattern(
    r"what(?:'s| is| should we have| should i make| can i cook) for dinner(?: tonight)?"
    r"|(?:give me|suggest) (?:a |an )?(?P<tag>quick|vegetarian|chicken|beef|fish|pasta|soup|salad)? ?(?:dinner|meal|recipe)(?: idea)?"
    r"|what should i cook(?: tonight)?",
    re.IGNORECASE,
)
_MEAL_PLAN = _LazyPattern(
    r"plan (?:my |our |the )?(?:meals|dinners)(?: for (?:the|this) week)?"
    r"|(?:make|give me) a meal plan",
    re.IGNORECASE,
)
_MEAL_SHOP = _LazyPattern(
    r"add (?:the |its |those )?ingredients(?: for (?P<name>.+?))? to (?:my |the )?shopping list"
    r"|i(?:'ll| will) make (?P<name2>that|.+)",
    re.IGNORECASE,
)
_PROJECT_STATUS = _LazyPattern(
    # "get status" is how the speech engine hears "git status"; "of the project" with
    # no name means the one project Voxa can find in the home folder.
    r"what(?:'s| is) the (?:git|get) status(?: of (?:the |my )?(?:project|repo(?:sitory)?))?"
    r"|what(?:'s| is) the (?:git|get) status of (?:the |my )?(?P<n1>.+?)"
    r"|what(?:'s| is) the status(?: of (?:the |my )?(?P<n4>project|repo(?:sitory)?)"
    r"| of (?:the |my )?(?P<n2>.+?)(?: project| repo(?:sitory)?)|)?"
    r"|how is (?:the |my )?(?P<n3>.+?) (?:project| repo(?:sitory)?)(?: doing)?",
    re.IGNORECASE,
)
_MODEL_STATUS = _LazyPattern(
    r"is (?:the local model|strata|the coding model) (?:running|up|working|busy)"
    r"|what is (?:the local model|strata) (?:doing|working on)"
    r"|(?:local model|strata) status",
    re.IGNORECASE,
)
_HEADS_UP = _LazyPattern(
    r"what should i know(?: today| about today)?|what(?:'s| is) (?:important|going on) today"
    r"|anything i should know|(?:give me )?a heads up"
    r"|give me (?:a |your |some )?hands? up",
    re.IGNORECASE,
)
_FORGOTTEN = _LazyPattern(
    r"what am i forgetting|(?:did|have) i forg(?:et|otten)? anything|what have i missed",
    re.IGNORECASE,
)
_SUGGEST_NEXT = _LazyPattern(
    r"what do you (?:recommend|suggest)(?: i do)?(?: next| now)?|what would you do (?:next|now)",
    re.IGNORECASE,
)
_MEETING_BRIEF = _LazyPattern(
    r"(?:brief me on|prepare me for|what do i need for|tell me about) (?:my |the )?(?P<title>.+?)"
    r"(?: appointment| meeting)",
    re.IGNORECASE,
)
_CAL_WEEK_Q = _LazyPattern(
    r"what(?:'s| is) (?:on |happening )?this week"
    r"|what does (?:my|the|our) week look like"
    r"|what(?:'s| is) (?:the|our) family schedule(?: this week)?",
    re.IGNORECASE,
)
_CAL_WEEK_PERSON = _LazyPattern(
    r"what does (?P<name>[a-z]+) have(?: on)? this week"
    r"|what(?:'s| is) (?P<name2>[a-z]+) doing this week"
    r"|what(?:'s| is) on (?P<name3>[a-z]+)'s (?:calendar|schedule)(?: this week)?",
    re.IGNORECASE,
)
_CAL_BUSY = _LazyPattern(
    r"how busy (?:am i|is my week|is this week)|how many appointments do i have this week",
    re.IGNORECASE,
)
_CAL_CONFLICTS = _LazyPattern(
    r"(?:do i have|are there) any (?:conflicts|clashes)(?: on my calendar| this week)?"
    r"|check my calendar for (?:conflicts|clashes)",
    re.IGNORECASE,
)
_WEEKDAY_WORD = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_CAL_WEEKLY1 = _LazyPattern(rf"(?:add|put|schedule) (?P<title>.+?) every (?P<day>{_WEEKDAY_WORD}) at (?P<time>.+?)(?: (?:on|to|in) my calendar)?", re.IGNORECASE)
_CAL_WEEKLY2 = _LazyPattern(rf"i have (?P<title>.+?) every (?P<day>{_WEEKDAY_WORD}) at (?P<time>.+)", re.IGNORECASE)
_CAL_WEEKLY3 = _LazyPattern(rf"(?P<title>.+?) is every (?P<day>{_WEEKDAY_WORD}) at (?P<time>.+)", re.IGNORECASE)


def _canonical_time(spoken: str) -> str:
    """Canonical spoken time for a tool argument: '9am' -> '9 am', 'noon' -> 'noon'."""
    parsed = parse_time(spoken)
    if parsed is None:
        return " ".join(spoken.split()).strip()
    return spoken_time(parsed).lower()
_CONVERT_TO = _LazyPattern(
    r"convert (?:the |my )?(?:file |document )?(?P<name>.+?) (?:into|in|to) (?:a |an )?(?P<fmt>.+?)"
    r"(?: file| document)?(?: in (?:the |my )?(?P<folder>.+?)(?: folder)?)?",
    re.IGNORECASE,
)
_CONVERT_AS = _LazyPattern(r"(?:save|export) (?:the |my )?(?P<name>.+?) as (?:a |an )?(?P<fmt>.+?)", re.IGNORECASE)
_CONVERT_MAKE = _LazyPattern(r"make (?:a |an )?(?P<fmt>.+?) (?:of|from) (?:the |my )?(?P<name>.+?)", re.IGNORECASE)
_TRANSCRIBE = _LazyPattern(
    r"transcrib(?:e|ption) (?:the |my |this )?(?:file |recording |audio |clip |voice ?memo )?(?P<name>.+?)"
    r"(?: in (?:the |my )?(?P<folder>.+?)(?: folder)?)?",
    re.IGNORECASE,
)
# crhy/voxa#195: stop a running transcription, and keep what it got done before it stopped.
_CANCEL_TRANSCRIBE = _LazyPattern(
    r"(?:cancel|stop|end|abort) (?:the |my )?(?:transcription|transcribing|recording)(?: now)?",
    re.IGNORECASE,
)
_KEEP_PARTIAL = _LazyPattern(
    r"(?:keep|save) (?:the |what )?(?:partial(?: (?:transcription|transcript))?|incomplete(?: (?:transcription|transcript))?|what you have)",
    re.IGNORECASE,
)
# crhy/voxa#65: notes on a call, and what was decided in one already taken.
_MEETING_NOTE_SAVE = _LazyPattern(
    r"(?:take|make|keep|record|note|write|summariz(?:e|ing)|transcrib(?:e|ing))"
    r" (?:me |my |a |an )?(?:meeting |call |conversation |recording |voice ?memo )?notes?"
    r"(?: (?:on|about|for|from) (?:the |my |this |that )?(?P<name>.+?))?"
    r"(?: in (?:the |my )?(?P<folder>.+?)(?: folder)?)?",
    re.IGNORECASE,
)
_MEETING_NOTE_DECIDED = _LazyPattern(
    r"what (?:did we|was|were) (?:decid\w*|agree\w*|settle\w*)(?: on| about)? (?P<scope>.+)",
    re.IGNORECASE,
)
_MEETING_NOTE_READ = _LazyPattern(
    r"(?:read|show|open|list) (?:me |my |the )?(?:meeting |call |conversation )notes?"
    r"(?: (?:on|about|for) (?:the |my )?(?P<keyword>.+?))?",
    re.IGNORECASE,
)
_MEETING_NOTE_ACTIONS = _LazyPattern(
    r"(?:(?:turn|make|take|put|add|save|schedule|move) )?"
    r"(?:(?:the |my |our )|(?P<lead>\w+'s) )?"
    r"(?P<items>action items?|actions?|to dos?|todos?)"
    r"(?: (?:from|of|in|for) (?:my |the )?(?P<name>.+?))?"
    r"(?: (?:on|to|in|into|for|onto) (?:my |the )?calendar(?: (?:entries?|items?|appointments?)|(?P<when>.+))?)?",
    re.IGNORECASE,
)
_NOTE_CONNECTIVE = _LazyPattern(r"(?:on|about|of|for|regarding)", re.IGNORECASE)


def _note_scope(scope: str) -> tuple[str, str]:
    """Split a scope such as "the dentist call yesterday at 3" into its day phrase and its keyword."""
    text = " ".join(scope.strip().split())
    tail = re.search(r" at (?P<time>.+)$", text)
    if tail is not None and parse_time(tail.group("time")) is not None:
        text = text[: tail.start()]
    words = text.split()
    for cut in range(1, len(words) + 1):
        phrase = " ".join(words[cut - 1 :])
        if relative_span(phrase, date.today()) is not None:
            keyword = " ".join(words[: cut - 1])
            return (phrase, "" if _NOTE_CONNECTIVE.fullmatch(keyword) else keyword)
    if _NOTE_CONNECTIVE.fullmatch(text):
        return ("", "")
    return ("", text)
_FOCUS_DURATION = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)[\s-]+(?:minutes?|hours?)"
_FOCUS_START = _LazyPattern(
    rf"(?:start|begin)\s+(?:a |an |at )?(?:(?P<dur1>{_FOCUS_DURATION})\s+)?focus\s+(?:session|time|timer|block)"
    rf"(?:\s+for\s+(?P<dur2>{_FOCUS_DURATION}))?(?:\s+(?:on|for)\s+(?P<what>.+))?",
    re.IGNORECASE,
)
_FOCUS_NEED = _LazyPattern(rf"i\s+need\s+to\s+focus(?:\s+for\s+(?P<dur>{_FOCUS_DURATION}))?", re.IGNORECASE)
_FOCUS_POMODORO = _LazyPattern(r"(?:start|begin)\s+(?:a\s+)?(?:pomm?[ao]doro|pal[ai]doro|pamodoro)(?:\s+(?:timer|session))?", re.IGNORECASE)
_FOCUS_PROTECT = _LazyPattern(rf"protect\s+(?:the\s+next\s+)?(?P<dur>{_FOCUS_DURATION})(?:\s+for\s+(?P<what>.+))?", re.IGNORECASE)
_FOCUS_STATUS = _LazyPattern(
    r"how\s+much\s+focus\s+time\s+(?:is|do\s+i\s+have)\s+left"
    r"|how\s+long\s+(?:is\s+left|until\s+my\s+break)"
    r"|am\s+i\s+(?:still\s+)?in\s+(?:a\s+)?focus(?:\s+(?:session|time))?",
    re.IGNORECASE,
)
_FOCUS_STOP = _LazyPattern(
    r"(?:stop|end|cancel)\s+(?:the\s+|my\s+)?focus(?:\s+(?:session|time|timer))?"
    r"|i'?m\s+done\s+focusing",
    re.IGNORECASE,
)
_LIST_READ = _LazyPattern(
    rf"(?:what's|what is) on (?P<a>{_LIST})|read(?: me)? (?P<b>{_LIST_NAMED})|show (?:me )?(?P<c>{_LIST_NAMED})",
    re.IGNORECASE,
)
_LIST_DONE = _LazyPattern(
    rf"check(?:ed)? off (?P<i1>.+?) (?:on|from) (?P<l1>{_LIST})|mark(?:ed)? (?P<i2>.+?) (?:as |is )?done(?: (?:on|from) (?P<l2>{_LIST}))?"
    rf"|i finished (?P<i3>.+?)(?: (?:on|from) (?P<l3>{_LIST}))?|cross(?:ed)? off (?P<i4>.+?)(?: (?:on|from) (?P<l4>{_LIST}))?",
    re.IGNORECASE,
)
_LIST_REMOVE = _LazyPattern(rf"(?:remove|take) (?P<item>.+?) (?:from|off) (?P<list>{_LIST})", re.IGNORECASE)
_LIST_CLEAR = _LazyPattern(rf"(?:clear|empty) (?P<list>{_LIST_NAMED})", re.IGNORECASE)
_LIST_PROGRESS = _LazyPattern(
    r"how am i doing(?: on my (?P<list>to[- ]?do|todo|task|tasks)? ?list)?"
    r"|(?:give me )?(?:a |my )?progress report"
    r"|what have i (?:finished|done|completed)(?: today)?",
    re.IGNORECASE,
)
_LIST_PENDING = _LazyPattern(
    r"what(?:'s| is) (?:still )?(?:pending|left|outstanding)(?: on my lists?)?"
    r"|what(?:'s| is) still open(?: on my lists)?"
    r"|what do i still have to do"
    r"|what(?:'s| is) left to do",
    re.IGNORECASE,
)
_LIST_NEXT = _LazyPattern(
    r"what should i (?:do|work on)(?: next| first| now)?"
    r"|what(?:'s| is) (?:my )?(?:next task|top priority|most important)(?: today)?"
    r"|what do i do next",
    re.IGNORECASE,
)
_SECRET_SAVE = _LazyPattern(
    r"(?:remember|save|set|store|put)\s+(?:my|the)\s+"
    r"(?P<noun>password|passcode|pin|api\s*key|secret|token|credential)"
    r"(?:\s+(?:is|to|:))?\s+(?P<value>\S.*)",
    re.IGNORECASE,
)
_SECRET_FORGET = _LazyPattern(
    r"forget\s+(?:my\s+|the\s+)?(?P<qual>wifi\s+|email\s+|bank\s+)?"
    r"(?P<noun>password|passcode|pin|api\s*key|secret|token|credential)",
    re.IGNORECASE,
)
_MEMORY_REMEMBER = _LazyPattern(
    # "Remember when we went to the beach?" and "Remember me?" talk about the past; nothing is stored (#235).
    r"(?:remember|don't forget|keep in mind) (?:that )?(?!to\b|(?:when|how) (?:we|you|i|he|she|they)\b|(?:me|us|him|her|them|it|that|this)$"
    r"|(?:(?:the|that) )?(?:time|day|night|summer|year) (?:when |that )?(?:we|you|i|he|she|they)\b)(?P<fact>.+)",
    re.IGNORECASE,
)
_MEMORY_RECALL = _LazyPattern(
    r"(?:(?:tell me )?what (?:do )?you (?P<know>know)|do you (?P<know2>know)(?: anything)?) about (?P<t1>.+)"
    r"|(?:tell me )?what (?:do )?you remember about (?P<t2>.+)"
    r"|do you remember (?:anything about |what i (?:said|told you) about )?(?!(?:me|my name)$)(?P<t3>.+)"
    r"|what did i (?:tell you|say) about (?P<t4>.+)"
    # "Do you know who wrote Hamlet?" is a question to her, not to the user's notes (#236).
    r"|do you (?P<know3>know) (?!(?:how|why|what|who|where|when|which|if|whether|that|any|some|an?|it|him|her|them|me|my name)\b)(?P<t5>.+)"
    r"|do you know (?:who|what|where|when) (?P<t6>my .+?)(?: is| are)?",
    re.IGNORECASE,
)
_MEMORY_LIST = _LazyPattern(
    r"what do you remember|what (?:do )?you (?:know|remember) about me|what have i told you|show (?:me )?(?:your|my) memory",
    re.IGNORECASE,
)
_MEMORY_FORGET = _LazyPattern(
    r"forget (?:what i said |what i told you )?about (?!(?:it|this|that|him|her|them|me|us)$)(?P<t1>.+)|forget that (?P<t2>.+)",
    re.IGNORECASE,
)
_CAL = r"calendar|schedule|agenda"
_CAL_DAY = (
    r"today|tomorrow|on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
)
_CAL_ADD1 = _LazyPattern(r"(?:add|put|book|plan) (?P<title>.+?) (?:on|to|in) my calendar(?: (?:for|on )?(?P<when>.+))?", re.IGNORECASE)
_CAL_ADD2 = _LazyPattern(r"(?:add|put|book|plan) (?P<title>.+?) (?P<when>.+?) (?:on|to|in) my calendar", re.IGNORECASE)
_CAL_ADD3 = _LazyPattern(r"(?:schedule|book|plan) (?P<title>.+?) (?:for|on) (?P<when>.+)", re.IGNORECASE)
_CAL_ADD4 = _LazyPattern(r"i have (?P<title>.+?) (?P<when>.+)", re.IGNORECASE)
_CAL_DAY1 = _LazyPattern(rf"what(?:'s| is) on my (?:{_CAL})(?: (?P<day>{_CAL_DAY}))?", re.IGNORECASE)
_CAL_DAY2 = _LazyPattern(rf"what do i have (?:on )?(?P<day>{_CAL_DAY})", re.IGNORECASE)
_CAL_DAY3 = _LazyPattern(rf"what(?:'s| is) my (?:schedule|agenda|day)(?: look like)?(?: (?P<day>{_CAL_DAY}))?", re.IGNORECASE)
_CAL_DAY4 = _LazyPattern(rf"do i have anything(?: (?P<day>{_CAL_DAY}))?", re.IGNORECASE)
_CAL_NEXT = _LazyPattern(
    r"what(?:'s| is) (?:my )?next(?: appointment| meeting| event)?|what(?:'s| is) next on my calendar",
    re.IGNORECASE,
)
_CAL_FREE_NEED = r"(?:half |half an |a |an |one |two |three |four |five |six |seven |eight |nine |ten |eleven |twelve |fifteen |twenty |thirty |forty |\d+)?\s*(?:hour|hours|minute|minutes)"
_CAL_FREE = _LazyPattern(
    rf"(?:when|what time) (?:am i|do i have|will i be|are i) (?:any |some )?free(?: time)?"
    rf"(?: (?:for|in) (?P<need1>{_CAL_FREE_NEED}))?(?: (?P<day1>.+))?"
    rf"|(?:find|show|check|get) (?:me )?(?:some |any |my )?free time(?: (?P<day2>.+))?"
    rf"|when (?:do|does) i have (?P<need3>{_CAL_FREE_NEED}) free(?: (?P<day3>.+))?",
    re.IGNORECASE,
)
_CAL_MOVE = _LazyPattern(
    r"(?:move|reschedule|change) (?:my |the )?(?P<title>.+?) (?:to|for|on) (?P<when>.+)",
    re.IGNORECASE,
)
_CAL_CANCEL = _LazyPattern(
    r"(?:cancel|remove|delete) (?:my |the )?(?P<title>.+?)(?: appointment| meeting)?(?: from my calendar)?",
    re.IGNORECASE,
)
_CAL_NAMED = _LazyPattern(r"calendar|appointment|meeting", re.IGNORECASE)
_EXPENSE_CATEGORY = r"food|transport|home|fun|health|other"
_EXPENSE_PERIOD = r"today|this week|this month|this year"
# Where a receipt lives: a folder word, or a file name with a picture's ending.
_RECEIPT_EXT = r"\.(?:png|jpe?g|tif|tiff|webp|bmp|gif)"
_RECEIPT_FILE = rf"[^ ]+{_RECEIPT_EXT}"
_RECEIPT_WHERE = (
    r"(?:my |the )?(?:downloads?|download folder|documents?|desktop|pictures|photos)(?: folder)?"
    rf"|{_RECEIPT_FILE}"
)
_RECEIPT_LOG = _LazyPattern(
    r"(?:"
    r"(?:log|add|file|record|read|scan) (?:this |the |my |an? )?(?:photo |scan |image )?"
    rf"(?P<f1>receipt(?:{_RECEIPT_EXT})?)"
    rf"(?: (?:from|in|off|of) (?P<w1>{_RECEIPT_WHERE}))?"
    rf"(?: (?P<w3>{_RECEIPT_FILE}))?"
    rf"(?: (?:to|into|as|for) (?:my |the )?(?:expenses?|spending|ledger))?"
    r"|(?:what|how much) (?:did )?i spen[dt] according to (?:this |the |my |an? )?receipt"
    rf"(?: (?:from|in) (?P<w2>{_RECEIPT_WHERE}))?"
    r")",
    re.IGNORECASE,
)
_EXPENSE_ADD = _LazyPattern(
    r"i spent (?P<a1>.+?) on (?P<w1>.+)|i paid (?P<a2>.+?) for (?P<w2>.+)"
    r"|add an expense of (?P<a3>.+?) for (?P<w3>.+)|log (?P<a4>.+?) for (?P<w4>.+)",
    re.IGNORECASE,
)
_EXPENSE_TOTAL = _LazyPattern(
    rf"how much (have i|did i) spen[dt](?: on (?P<c1>{_EXPENSE_CATEGORY}))?(?: (?P<p1>{_EXPENSE_PERIOD}))?"
    rf"|what did i spend(?: on (?P<c2>{_EXPENSE_CATEGORY}))?(?: (?P<p2>{_EXPENSE_PERIOD}))?",
    re.IGNORECASE,
)
_EXPENSE_BREAKDOWN = _LazyPattern(
    rf"(?:show|give me|what is|what's) my (?:spending|expenses|budget)(?: breakdown)?(?: (?P<p1>{_EXPENSE_PERIOD}))?"
    rf"|where (?:did|does) my money go(?: (?P<p2>{_EXPENSE_PERIOD}))?",
    re.IGNORECASE,
)
_EXPENSE_UNDO = _LazyPattern(r"(?:remove|delete|undo) (?:the |my )?last expense", re.IGNORECASE)
_EXPENSE_SHEET = _LazyPattern(
    r"(?:make|create|open) (?:a |my )?(?:spreadsheet|sheet) (?:of|with|from) my (?:expenses|spending)"
    r"|export my (?:expenses|spending)(?: to a spreadsheet)?",
    re.IGNORECASE,
)
# A statement the user already has on disk: import it, compare two months, report on it.
_STATEMENT_MONTH = r"(?:this|last|the previous|previous) month"
_STATEMENT_IMPORT = _LazyPattern(
    r"(?:import|read|load|add|file) (?:the |my |a |an )?(?:bank |credit card |debit card )?statement"
    r"(?: (?:file|document|csv|pdf|export))?"
    r"(?: (?:called|named) (?P<n1>.+)| (?P<n2>.+))?",
    re.IGNORECASE,
)
_STATEMENT_COMPARE = _LazyPattern(
    rf"compare (?:my )?(?:spending|expenses|budget|this month)(?: (?:with|to|against|and) (?P<m1>{_STATEMENT_MONTH}|.+?))?"
    rf"|(?:this month|my spending|my expenses) (?:compared?|versus|vs)(?: (?:with|to))? (?P<m2>{_STATEMENT_MONTH})"
    rf"|how much (?:did|have) i spen[dt](?: on (?P<c1>.+?))? (?P<m3>{_STATEMENT_MONTH})"
    rf"|what did i spend(?: on (?P<c2>.+?))? (?P<m3b>{_STATEMENT_MONTH})",
    re.IGNORECASE,
)
_STATEMENT_REPORT = _LazyPattern(
    r"(?:report|print|write)(?: on)? (?:my |the |a )?(?:spending|expenses|budget|statement)(?: report)?(?: (?:for|on|in) (?P<m1>.+))?"
    r"|(?:spending|expenses|budget|statement) report(?: (?:for|on|in) (?P<m2>.+))?"
    r"|(?:what|which) (?:is|was|are) (?:the |my |a )?(?:biggest|largest|most expensive|unusual|surprising)"
    r"(?: (?:charge|charges|expense|expenses|transaction|transactions|item|items))(?: (?:this|last) month)?"
    r"|what (?:is|was) unusual(?: in my (?:spending|expenses|statement))?"
    r"|(?:any|show me|what are) unusual (?:charges?|expenses?|items?)(?: in my (?:spending|expenses|statement))?",
    re.IGNORECASE,
)
_BUDGET_SET = _LazyPattern(
    rf"set (?:my |the )?(?P<c1>{_EXPENSE_CATEGORY}) budget to (?P<a1>.+?)(?: a month)?"
    rf"|my (?P<c2>{_EXPENSE_CATEGORY}) budget is (?P<a2>.+)",
    re.IGNORECASE,
)
_BUDGET_STATUS = _LazyPattern(
    rf"how am i doing on my(?: (?P<c1>{_EXPENSE_CATEGORY}))? budget"
    rf"|how much is left in my (?P<c2>{_EXPENSE_CATEGORY}) budget"
    rf"|(?:show|what is|what's) my budgets?",
    re.IGNORECASE,
)
_TRIP_ADD = _LazyPattern(r"i spent (?P<a1>.+?) on (?P<w1>.+?) (?:for|on) the (?P<t1>.+) trip", re.IGNORECASE)
_TRIP_COST = _LazyPattern(
    r"how much (?:did|has) the (?P<n1>.+?) trip cost(?: so far)?"
    r"|what did i spend on the (?P<n2>.+?) trip",
    re.IGNORECASE,
)
_INVOICE_KIND = r"(?:invoice|delivery\s+slip)s?"
_INVOICE_EMAIL = _LazyPattern(
    rf"(?:email|send)\s+(?:me\s+)?(?:the\s+)?(?:last|newest|most recent)?\s*{_INVOICE_KIND}\s+to\s+(?P<to>.+)",
    re.IGNORECASE,
)
_INVOICE_MADE = _LazyPattern(
    rf"(?:make|create|generate|write|draft|issue|build)\s+(?:me\s+)?(?:an?|the|one)?\s*(?:new\s+)?{_INVOICE_KIND}"
    rf"\b(?:[\s,:]+(?P<rest>.*))?",
    re.IGNORECASE,
)
_INVOICE_BARE = _LazyPattern(
    rf"{_INVOICE_KIND}\s+(?P<rest>(?:net|freight|taxes|tax|for)\b.*|[$\u00a3\u00a4\u00a5\u20ac].*)",
    re.IGNORECASE,
)
_INVOICE_READ = _LazyPattern(
    r"(?:read|repeat|say)\s+(?:me\s+)?(?:the\s+)?invoice\s+(?:back|again)(?:\s+to\s+me)?"
    r"|read\s+(?:me\s+)?(?:the\s+)?(?:last|newest|most recent)\s+invoice(?:\s+back)?"
    r"|(?:what|how) (?:did\s+)?(?:the\s+)?invoice (?:say|read)"
    r"|invoice\s+back",
    re.IGNORECASE,
)
_DATE_KIND = r"birthday|anniversary"
_DATE_REMEMBER = _LazyPattern(
    rf"(?:remember (?:that )?)?(?P<name>.+?)'s (?P<kind>{_DATE_KIND}) is (?:on )?(?P<when>.+)",
    re.IGNORECASE,
)
_DATE_DUE = _LazyPattern(r"(?:the )?(?P<name>.+?) is due (?:on |by )?(?P<when>.+)", re.IGNORECASE)
_DATE_DEADLINE = _LazyPattern(r"(?P<name>.+?) deadline is (?:on )?(?P<when>.+)", re.IGNORECASE)
_DATE_WHEN = _LazyPattern(
    rf"when is (?P<name>.+?)'s (?P<kind>{_DATE_KIND})|when is (?:the )?(?P<due>.+?) (?:due|do|2)",
    re.IGNORECASE,
)
_DATE_UPCOMING = _LazyPattern(
    r"(?:what|any|which) (?:birthdays|anniversaries|deadlines|dates)(?: (?:are|do i have))?(?: (?:coming up|this week|this month|soon))?"
    r"|what(?:'s| is) (?:coming up|due|do)(?: (?:this week|this month|soon))?",
    re.IGNORECASE,
)
_DATE_FORGET = _LazyPattern(
    r"forget (?P<name>.+?)'s (?:birthday|anniversary)|forget the (?P<deadline>.+?) deadline"
    r"|forget the (?P<bill>.+?) bill"
    r"|forget the (?P<subscription>.+?) subscription"
    r"|forget the (?P<service>.+?\b(?:service|inspection|registration|maintenance|oil change|check-?up))",
    re.IGNORECASE,
)
_DATE_BILL = _LazyPattern(
    r"(?:the |my )?(?P<name>.+?) bill is due (?:on |by )?(?P<when>.+)"
    r"|i pay (?:the |my )?(?P<pay>.+?)(?: bill)? (?:on |by )(?P<paywhen>.+)",
    re.IGNORECASE,
)
_DATE_SUBSCRIPTION = _LazyPattern(
    r"(?:the |my )?(?P<name>.+?) subscription (?:renews|is due|bills|charges) (?:on |by )?(?P<when>.+)"
    r"|(?P<renew>.+?) renews (?:on |by )?(?P<renewwhen>.+)",
    re.IGNORECASE,
)
# the small brain hears "is due on" as "do 1"/"do 2" and drops the plural s: "the oil changes do 1 March 3rd"
_DATE_SERVICE = _LazyPattern(
    r"(?:the |my )?(?P<name>.+?\b(?:service|inspection|registration|oil change|check-?up|maintenance))"
    r"(?:s|es)? (?:is due|does|do|due|2)(?:s)? (?:on |in |1 |one )?(?P<when>.+)",
    re.IGNORECASE,
)
_DATE_BILLS_QUESTION = _LazyPattern(
    r"what bills (?:are|do i have)(?: coming up| due)?(?: this week| this month)?",
    re.IGNORECASE,
)
_DATE_SUBSCRIPTIONS_QUESTION = _LazyPattern(
    r"what subscriptions do i have|(?:list|show) my subscriptions",
    re.IGNORECASE,
)
_DATE_WHEN_BILL = _LazyPattern(r"when is (?:the |my )?(?P<name>.+?) bill due", re.IGNORECASE)
# the small brain hears "when does" as "windows"/"when's": "windows netflix renew" is a date_when question
_DATE_WHEN_RENEW = _LazyPattern(
    r"(?:when does|when'?s|windows) (?:the |my )?(?P<name>.+?)(?: subscription)? renews?",
    re.IGNORECASE,
)


# #60: bills and subscriptions found in the spending log. These come before the date rules
# because "this week" means "what the spending log says is due", while "this month" keeps
# answering from the dates you remembered by hand.
_BILLS_DUE = _LazyPattern(
    r"(?:what|which) (?:bills?|charges?|payments?) (?:is|are|do i have)(?: due)? this week"
    r"|what do i (?:all )?have to pay for this week"
    r"|(?:am i|will i be) charged this week",
    re.IGNORECASE,
)
_SUBSCRIPTIONS_LIST = _LazyPattern(
    r"(?:what|which) subscriptions? do i pay for"
    r"|(?:what|which) subscriptions? (?:am i|do i) pay(?: for)?"
    r"|(?:list|show) (?:the )?subscriptions i pay for",
    re.IGNORECASE,
)
_BILLS_REMIND = _LazyPattern(
    r"(?:remind me about|watch|track|keep an eye on) (?:my |the )?(?:bills?|subscriptions?|charges?)"
    r"|(?:set up|create|add|get) (?:bill|subscription|recurring charge)(?:s)? reminders?",
    re.IGNORECASE,
)


def _date_name(phrase: str) -> str:
    """"my mom" -> "mom": the bare name the date tools expect."""
    out = re.sub(r"^(?:remember|note|keep in mind|don'?t forget)(?: that)?\s+", "", (phrase or "").strip(), flags=re.IGNORECASE)
    return re.sub(r"^(?:my|the)\s+", "", out, flags=re.IGNORECASE)


_FREE_DAY_HEAD = _LazyPattern(r"^(?:on|in|at|for|during|by)\s+", re.IGNORECASE)
_FREE_DAY_TAIL = _LazyPattern(
    r"(?:\b(?:in|at|during|this|the|a|any)\b\s+)*(?:morning|afternoon|evening|night)\b\s*$",
    re.IGNORECASE,
)


def _free_day_phrase(spoken: str) -> str:
    """The day part of a free-time question: "on friday" -> "friday", "this afternoon" -> "" (today)."""
    phrase = " ".join((spoken or "").strip().split())
    today = date.today()
    head = _FREE_DAY_HEAD.sub("", phrase, count=1)
    for candidate in (phrase, head):
        if split_when(candidate, today) is not None:
            return candidate
    for candidate in (phrase, head):
        trimmed = " ".join(_FREE_DAY_TAIL.sub("", candidate).split())
        if not trimmed or split_when(trimmed, today) is not None:
            return trimmed
    return phrase


def _list_word(phrase: str | None) -> str:
    """"my shopping list" -> "shopping": the bare name the list tools expect."""
    return re.sub(r"\s+list$", "", re.sub(r"^(?:my|the)\s+", "", (phrase or "").strip(), flags=re.IGNORECASE), flags=re.IGNORECASE)


_TAKE_PICTURE = _LazyPattern(
    r"(?:take|snap|shoot|grab)\s+(?:a\s+|my\s+|me\s+a\s+)?(?:picture|photo|photograph|selfie|pic)"
    r"(?:\s+of\s+me|\s+with\s+the\s+(?:web\s?cam|camera))?(?:\s+please)?",
    re.IGNORECASE,
)
_SHOW_PICTURE = _LazyPattern(
    r"(?:show|open)(?:\s+me)?\s+(?:the|that|my)\s+(?:picture|photo|selfie)|let\s+me\s+see\s+(?:it|the\s+(?:picture|photo))",
    re.IGNORECASE,
)
_TAKE_SCREENSHOT = _LazyPattern(
    r"(?:take|grab|capture|make) (?:a |me a )?(?:screen ?shot|picture of (?:the|my) screen)"
    r"(?: of (?:the|my) screen)?(?: please)?|screen ?shot(?: this| that| the screen)?",
    re.IGNORECASE,
)

_BROWSE = _LazyPattern(
    r"(?:browse to|go to the website|open the page)\s+(.+)", re.IGNORECASE
)
_READ_PAGE = _LazyPattern(
    r"read (?:this|the) page|read this to me|what does (?:this|the) page say", re.IGNORECASE
)
_FORM_READ = _LazyPattern(
    r"read\s+(?:my|this|the)?\s*form"
    r"|what fields does (?:my|this|the)?\s*form have"
    r"|list (?:my|this|the)?\s*form fields",
    re.IGNORECASE,
)
_FORM_FILL = _LazyPattern(
    r"fill\s+(?:in|out)?\s*(?:the|this|my)?\s*form",
    re.IGNORECASE,
)
_FORM_SUBMIT = _LazyPattern(
    r"(?:yes,?\s+)?(?:submit|send)\s+(?:the|this)?\s*form",
    re.IGNORECASE,
)
# crhy/voxa#63 (f672): naming a single field types into it with the browser fill_field tool
# ("fill in the name field with rhY", "set the email field to ..."); "and submit" presses Enter
# through fill_and_submit. The word "field" is required, so bare "fill the form" keeps routing to
# form_fill and "fill and submit the form" (no field/value) stays unrouted.
_FIELD_FILL = _LazyPattern(
    r"fill(?:\s+(?:in|out))?\s+(?:the\s+)?(?P<field>.+?)\s+field\s+(?:with|to)\s+(?P<value>.+)"
    r"|set\s+(?:the\s+)?(?P<field2>.+?)\s+field\s+(?:with|to)\s+(?P<value2>.+)",
    re.IGNORECASE,
)
_FIELD_FILL_AND_SUBMIT = _LazyPattern(
    r"fill\s+and\s+submit\s+(?:the\s+)?(?P<field>.+?)\s+field\s+with\s+(?P<value>.+)"
    r"|fill\s+(?:the\s+)?(?P<field2>.+?)\s+field\s+and\s+submit\s+(?P<value2>.+)",
    re.IGNORECASE,
)
_DOWNLOAD_FILE = _LazyPattern(
    r"download\s+(?:the|this|that)?\s*(?P<noun>file|link|document|report|invoice|pdf)"
    r"(?:\s+(?P<name>.+))?",
    re.IGNORECASE,
)
_WAIT_FOR = _LazyPattern(
    r"wait\s+until\s+(?:the\s+)?page\s+shows\s+(?P<text>.+)",
    re.IGNORECASE,
)
_PAGE_OUTLINE = _LazyPattern(
    r"(?:outline|list)\s+(?:me\s+)?(?:(?:what(?:'s| is) on|(?:\w+\s+){1,3}on)\s+)?"
    r"(?:this|that|the|my)?\s*(?:web\s+)?(?:page|screen)",
    re.IGNORECASE,
)
_CLICK = _LazyPattern(
    r"click (?:on )?(.+)|press the (.+) button|follow the (.+) link", re.IGNORECASE
)
_UI_PRESS_IN = _LazyPattern(
    r"(?:press|click|push|hit|tap)(?: on)?(?: the)? (.+?) in (?:the )?(.+?)(?: window| app| program)?",
    re.IGNORECASE,
)
_UI_PRESS_BUTTON = _LazyPattern(
    r"(?:press|click|push|hit|tap)(?: on)?(?: the)? (.+?) button", re.IGNORECASE
)
_UI_LIST_BUTTONS = _LazyPattern(
    r"(?:what|which) buttons (?:are there|can i press|do you see|are on (?:the |this )?screen)(?: in (.+))?"
    r"|list (?:the )?buttons(?: in (.+))?",
    re.IGNORECASE,
)
_UI_READ_WINDOW = _LazyPattern(
    r"read (?:this|the) window(?: to me)?|what does (?:this|the) window say|what(?:'s| is) on (?:the|my) screen",
    re.IGNORECASE,
)
_SEARCH_SITE = _LazyPattern(
    r"search (?:this site|here|this page) for (.+)", re.IGNORECASE
)
_SCROLL = _LazyPattern(
    r"(?:scroll|page)\s+(down|up)(?:\s+a\s+little)?"
    r"|scroll\s+to\s+the\s+(top|bottom)"
    r"|go\s+to\s+the\s+(top|bottom)(?:\s+of\s+the\s+page)?",
    re.IGNORECASE,
)
_KEEP_SCROLLING = _LazyPattern(r"keep scrolling", re.IGNORECASE)
_LAST_SCROLL_DIRECTION = "down"
_GO_BACK = _LazyPattern(r"go back|previous page", re.IGNORECASE)
_UPDATE_SYSTEM = _LazyPattern(
    r"(?:please )?(?:update|upgrade) (?:spaced(?: linux)?|the (?:system|computer|os|operating system)"
    r"|my (?:system|computer)|everything|this computer|linux)(?: now| please)?"
    r"|(?:install|get|run|do) (?:all )?(?:the )?(?:latest |system |available )?updates(?: now| please)?"
    r"|open spaced update and (?:install|run|do|apply) (?:all )?(?:the )?(?:latest )?updates?"
    r"|run (?:a |the )?(?:system|os|full) update",
    re.IGNORECASE,
)
_CHECK_VERSION = _LazyPattern(
    r"(?:what|which) version of spaced(?: linux)? (?:am i|is this|do i have)(?: on| running)?"
    r"|(?:am i|is (?:this|my) (?:computer|system)) (?:up to date|on the latest(?: version| release)?)"
    r"|is spaced(?: linux)? up to date",
    re.IGNORECASE,
)
_ISO_ARCH_WORD = r"(?:amd64|x86_?64|arm64|aarch64|i386|(?:32|64)[-_ ]?bit)"
_DOWNLOAD_ISO = _LazyPattern(
    r"(?:download|fetch|get|save|grab) (?:the |a |my )?(?:latest |newest |most recent )?"
    r"(?:spaced(?: linux)? |linux )?"
    r"(?:(?P<arch>" + _ISO_ARCH_WORD + r") )?"
    r"(?:spaced(?: linux)? )?"
    r"(iso|iso image|disk image|boot image|linux image|image)"
    r"(?: (?:for|of) (?P<arch2>" + _ISO_ARCH_WORD + r"))?"
    r"(?: (?:to|in|into|for) (?P<folder>.+))?",
    re.IGNORECASE,
)
_ISO_ARCH_NAMES = {
    "amd64": "amd64",
    "x8664": "amd64",
    "64bit": "amd64",
    "arm64": "arm64",
    "aarch64": "arm64",
    "i386": "i386",
    "32bit": "i386",
}

ROUTED_TOOLS = frozenset(
    {
        "open_site",
        "open_url",
        "summarize_site",
        "compose_gmail",
        "mail_read",
        "mail_summary",
        "mail_find",
        "play_youtube",
        "play_video",
        "play_music",
        "play_on_app",
        "resume_app",
        "now_playing",
        "play_latest",
        "set_youtube_channel",
        "voxa_help",
        "report_problem",
        "identity",
        "set_github_owner",
        "set_noise_cancellation",
        "get_noise_cancellation",
        "set_contact_email",
        "get_contact_email",
        "forget_contact_email",
        "set_name",
        "get_name",
        "forget_name",
        "set_home_address",
        "get_home_address",
        "forget_home_address",
        "set_phone_number",
        "get_phone_number",
        "forget_phone_number",
        "media_control",
        "system_volume",
        "mic_level",
        "compiz_control",
        "search_youtube",
        "web_search",
        "press_key",
        "copy_file",
        "move_file",
        "trash_file",
        "empty_trash",
        "find_file",
        "find_large_files",
        "search_file_contents",
        "open_file",
        "open_folder",
        "install_app",
        "uninstall_app",
        "list_folder",
        "rename_file",
        "make_folder",
        "undo_file_action",
        "hidden_files",
        "computer_switch",
        "screen_brightness",
        "speaking_speed",
        "say_again",
        "use_that",
        "type_text",
        "file_dialog",
        "send_gmail",
        "open_app",
        "close_app",
        "close_window",
        "lock_screen",
        "switch_to",
        "minimize_app",
        "update_system",
        "check_system_version",
        "download_iso",
        "maximize_app",
        "restore_app",
        "minimize_all",
        "minimize_self",
        "maximize_self",
        "change_character",
        "list_characters",
        "turn_log_show",
        "turn_log_clear",
        "list_open_windows",
        "active_window_name",
        "browse",
        "read_page",
        "page_outline",
        "click_on",
        "search_site",
        "scroll",
        "go_back",
        "download_file",
        "wait_for",
        "press_button",
        "list_buttons",
        "read_window",
        "form_read",
        "form_fill",
        "form_submit",
        "fill_field",
        "fill_and_submit",
        "set_timer",
        "set_reminder",
        "list_reminders",
        "cancel_reminders",
        "cancel_reminder",
        "cancel_timer",
        "timer_left",
        "timer_add",
        "snooze",
        "take_note",
        "read_notes",
        "delete_last_note",
        "open_notes",
        "list_add",
        "presentation_make",
        "finance_undo",
        "finance_count",
        "family_add",
        "family_week",
        "family_remove",
        "doc_extract",
        "event_plan",
        "conversation_summary",
        "trip_plan",
        "trip_read",
        "trip_forget",
        "travel_doc_add",
        "travel_doc_forget",
        "travel_doc_list",
        "travel_doc_when",
        "travel_options",
        "hotel_options",
        "backup_now",
        "backup_last",
        "sort_folder_preview",
        "meal_idea",
        "meal_plan",
        "meal_shop",
        "project_status",
        "project_steps",
        "model_status",
        "flight_status",
        "track_package",
        "track_order",
        "order_status",
        "orders_arriving",
        "compare_prices",
        "look_up",
        "market",
        "exchange_rate",
        "bitcoin_price",
        "bitcoin_balance",
        "bitcoin_orders",
        "bitcoin_buy",
        "fact_check",
        "convert_file",
        "list_done",
        "list_remove",
        "list_clear",
        "list_progress",
        "list_pending",
        "list_next",
        "focus_start",
        "focus_status",
        "focus_stop",
        "remember_fact",
        "recall_fact",
        "list_facts",
        "forget_fact",
        "calendar_add",
        "calendar_day",
        "calendar_next",
        "calendar_move",
        "calendar_free",
        "calendar_cancel",
        "calendar_conflicts",
        "calendar_add_weekly",
        "calendar_busy",
        "calendar_week",
        "expense_add",
        "expense_total",
        "bills_due",
        "bills_remind",
        "subscriptions_list",
        "expense_breakdown",
        "expense_undo",
        "expense_spreadsheet",
        "receipt_log",
        "budget_set",
        "budget_status",
        "trip_cost",
        "make_invoice",
        "invoice_read",
        "email_invoice",
        "import_statement",
        "statement_compare",
        "statement_report",
        "date_remember",
        "date_when",
        "date_upcoming",
        "date_forget",
        "heads_up",
        "what_did_i_forget",
        "suggest_next_action",
        "meeting_brief",
        "take_screenshot",
        "take_picture",
        "say_in_language",
        "interpreter_start",
        "interpreter_stop",
        "interpreter_status",
        "interpreter_switch",
        "daily_briefing",
        "play_radio",
        "list_radio",
        "radio_genre",
        "play_tv",
        "stop_tv",
        "list_tv",
        "local_weather",
        "where_am_i",
        "local_news",
        "local_events",
        "show_picture",
        "home_turn",
        "home_set",
        "home_scene",
        "home_status",
        "home_cover",
        "home_lock",
        "home_toggle",
        "home_colour",
        "home_devices",
        "find_deal",
        "product_results",
        "deal_results",
        "ride_quote",
        "set_location",
        "reservation_plan",
        "reservation_fill",
        "tell_time",
        "transcribe_file",
        "cancel_transcription",
        "keep_partial_transcript",
        "meeting_note_actions",
        "meeting_note_from_recording",
        "meeting_note_recall",
        "tell_date",
        "date_math",
        "world_time",
        "time_difference",
        "calculate",
        "disk_space",
        "memory_free",
        "gpu_status",
        "gpu_choose",
        "cpu_status",
        "system_health",
        "battery_level",
        "top_cpu",
        "top_memory",
        "system_problems",
    }
)


def _prepare(text: str) -> str:
    s = text.strip()
    while True:
        match = _LEADING.match(s)
        if not match:
            break
        s = s[match.end():]
    s = s.strip(".!?,;").strip()
    while True:
        match = _TRAILING.search(s)
        if not match:
            break
        s = s[: match.start()]
    return s.strip(".!?,;").strip()


_DICTATION_STARTS = frozenset(
    {
        "start dictating",
        "start dictation",
        "start the dictation",
        "begin dictation",
        "take dictation",
        "take a dictation",
        "start to take",
        "start to take dictation",
        "dictate",
        "dictate this",
        "dictation mode",
        "dictation",
        "start typing",
        "type what i say",
    }
)


def _dictation_request(text: str) -> tuple[bool, str | None]:
    """Return whether this starts dictation and its optional destination app."""
    s = _prepare(normalize(text))
    folded = s.casefold()
    if folded in _DICTATION_STARTS:
        return True, None
    # Keep this deliberately narrower than a general prefix match: for example,
    # "start typing the email" is an editing request, not a mode switch.
    for command in sorted(_DICTATION_STARTS, key=len, reverse=True):
        for separator in (" into the ", " in the ", " into ", " in "):
            prefix = command + separator
            if folded.startswith(prefix):
                target = s[len(prefix) :].strip()
                if target:
                    return True, clean_spoken_app_name(target)
    return False, None


def is_start_dictation(text: str) -> bool:
    """True when the utterance asks the assistant to start dictation."""
    return _dictation_request(text)[0]


def dictation_target(text: str) -> str | None:
    """The named destination app in a dictation request, if one was supplied."""
    matched, target = _dictation_request(text)
    return target if matched else None


_COMPOUND_JOIN = _LazyPattern(r"\s*(?:and then|then|after that|and also|and|,)\s+")


def is_compound(text: str) -> bool:
    """True when the utterance chains two commands, e.g. "close X and open Y"."""
    from voxa.agent.planner import COMMAND_VERBS

    s = text.casefold()
    for match in _COMPOUND_JOIN.finditer(s):
        word = re.match(r"[a-z]+", s[match.end():])
        if word is not None and word.group(0) in COMMAND_VERBS:
            return True
    return False


_FLIGHT_STATUS = _LazyPattern(
    r"(?:what(?:'s| is) the status of|track|is|check(?: if)?) flight (?P<flight>.+?)(?: is)?(?: on time| delayed| running late)?"
    r"|flight status (?:for |of )?(?P<flight2>.+)",
    re.IGNORECASE,
)
_TRACK_PACKAGE = _LazyPattern(
    r"track (?:my |the )?(?:package|parcel|order|delivery)(?: number)? (?P<tracking>.+)"
    r"|where is (?:my )?(?:package|parcel) (?P<tracking2>.+)",
    re.IGNORECASE,
)
_TRACK_ORDER = _LazyPattern(
    r"track (?:this|these|those) (?:package|parcel|order|delivery|shipment)s?(?: number)? ?(?P<text>.*)",
    re.IGNORECASE,
)
_ORDER_NOTE = _LazyPattern(
    r"where(?:'s| is) (?P<note>.*?)(?:'s|s)? order"
    r"|what(?:'s| is) (?P<note2>.*?)(?:'s|s)? order",
    re.IGNORECASE,
)
_ARRIVING = _LazyPattern(
    r"what(?:'s|s| is)? arriving(?: (?P<when>this week|today|soon|tomorrow|this month))?"
    r"|(?:when|what) (?:'s|s|is) (?:my |the )?(?:next |any )?(?:order|package|parcel|delivery|shipment)s?"
    r" (?:is |was )?(?:arriving|arrives|due)(?: (?P<when2>this week|today|soon|tomorrow|this month))?",
    re.IGNORECASE,
)
_COMPARE_PRICES = _LazyPattern(
    r"compare prices (?:for |of |on )?(?P<item>.+)"
    r"|who has the (?:best |lowest |cheapest )?price (?:for |on )?(?P<item2>.+)"
    r"|where is (?P<item3>.+) cheapest",
    re.IGNORECASE,
)
_LOOK_UP_COMPANY = _LazyPattern(
    r"(?:look ?up|research|tell me about|who is|what is) (?:the )?company (?P<name>.+)",
    re.IGNORECASE,
)
_LOOK_UP_WIKI = _LazyPattern(
    r"(?:look ?up|research) (?:the person )?(?P<name>.+?) on wikipedia",
    re.IGNORECASE,
)
_LOOK_UP_PERSON = _LazyPattern(r"who is (?P<name>.+)", re.IGNORECASE)
_EXCHANGE_RATE = _LazyPattern(
    r"(?:what(?:'s| is) )?(?:the )?exchange rate (?:from |for |of )?(?P<base2>.+?) (?:to|in|and) (?P<quote2>.+)"
    r"|how many (?P<quote3>.+?) (?:is|are|do i get for|can i get for) (?P<base3>.+)"
    r"|(?:(?:what(?:'s| is| are) (?:the )?(?:price|value) of|what(?:'s| is| are)|how much (?:is|are)|convert|change) )?"
    r"(?:one |the )?(?P<base>.+?) (?:worth )?(?:in|to|into) (?P<quote>.+)",
    re.IGNORECASE,
)
# Bitcoin questions go to the user's own exchange (issue #46, read-only slice). They
# are matched before _EXCHANGE_RATE and _MARKET so "what's Bitcoin at?" never falls
# into the stock-market rule, while gold, silver and company quotes keep going there.
_BITCOIN_PRICE = _LazyPattern(
    r"what(?:'s| is) (?:the )?(?:current )?(?:price|spot price)(?: of)?(?: the)? bitcoin(?: in (?P<cur1>.+))?"
    r"|what(?:'s| is) bitcoin(?: (?:price|at|right now|today|currently))?(?: in (?P<cur2>.+))?"
    r"|how much is (?:a |one )?bitcoin(?: in (?P<cur3>.+))?"
    r"|what(?:'s| is) (?:the )?(?:current )?bitcoin(?: (?:price|spot price))?(?: in (?P<cur4>.+))?"
    r"|(?:tell me )?(?:the )?(?:current )?bitcoin (?:price|spot price)(?: in (?P<cur5>.+))?",
    re.IGNORECASE,
)
# The other direction (vx14): "what is the price of the British pound in Bitcoin?"
# answers from the same ticker instead of opening a Google search.
_BITCOIN_INVERSE = _LazyPattern(
    r"what(?:'s| is) (?:the )?(?:price|value) of (?:the |one |a )?(?P<cur1>.+?) in bitcoin"
    r"|what(?:'s| is) (?:the |one |a )?(?P<cur2>.+?) (?:worth|value) in bitcoin"
    r"|how much is (?:the |one |a )?(?P<cur3>.+?) in bitcoin",
    re.IGNORECASE,
)
_BITCOIN_BALANCE = _LazyPattern(
    r"how much bitcoin (?:do i have|have i got|do i hold|i (?:have|hold))"
    r"|what(?:'s| is) my bitcoin (?:balance|holdings?|wallet)"
    r"|(?:show|read|tell me) (?:me )?my bitcoin (?:balance|holdings?)"
    r"|my bitcoin (?:balance|holdings?)",
    re.IGNORECASE,
)
_BITCOIN_ORDERS = _LazyPattern(
    r"(?:show|read|list|tell me|what are) (?:me )?(?:my |the |your )?"
    r"(?:recent|latest|last|newest) (?:bitcoin |exchange )?(?:orders?|trades?|purchases?)"
    r"|my (?:bitcoin |exchange )?(?:recent|latest|last) (?:orders?|trades?)"
    r"|(?:bitcoin|exchange) (?:recent |latest |last )?(?:orders?|trades?|history)",
    re.IGNORECASE,
)
# Recognised so the phrase reaches the tool, which refuses it: how much may be spent
# is the decision issue #43 records, and it is not made yet.
_BITCOIN_BUY = _LazyPattern(
    r"(?:buy|spend) (?:(?P<amount1>.*?)\s+)?(?:dollars?|bucks|pounds?|euros?|yen) of bitcoin"
    r"|buy bitcoin"
    r"|(?:buy|spend) (?P<amount2>.+?) bitcoin",
    re.IGNORECASE,
)
_MARKET = _LazyPattern(
    r"how is the (?:stock )?market(?: doing)?(?: today)?"
    r"|what(?:'s| is) (?:the )?(?:current )?price (?:of|for) (?P<what>.+)"
    r"|what(?:'s| is) (?:the )?(?:current )?(?:stock|share) price (?:of|for) (?P<what9>.+)"
    r"|what(?:'s| is) (?:the )?(?:current )?(?P<what_missing>(?:stock|share) price)(?: right now| today| currently)?"
    r"|what(?:'s| is) (?P<what3>.+?) (?:stock price|trading at)"
    r"|how much is (?P<what4>.+?) stock"
    r"|(?:tell me )?(?:the )?stock price (?:of|for) (?P<what5>.+)"
    r"|tell me (?P<what6>.+?) (?:stock|share) price"
    r"|how is (?P<what7>.+?) (?:stock|shares?)(?: doing)?"
    r"|what(?:'s| is) (?P<what8>.+?) (?:stock |shares? )?at"
    r"|how much is (?:a |one )?(?P<what2>bitcoin|ethereum|gold|silver)"
    r"|check (?:the )?(?:stock )?market(?: doing| today| right now)?",
    re.IGNORECASE,
)
_FACT_CHECK = _LazyPattern(
    r"fact check (?:that )?(?P<claim>.+)"
    r"|is it true that (?P<claim2>.+)"
    r"|verify (?:that )?(?P<claim3>.+)",
    re.IGNORECASE,
)

# Reading a product search back aloud instead of only opening it (crhy/voxa#51).
# The whole phrase has to end at the price noun, so "compare prices for a PS5"
# still goes to compare_prices and "best price on a 4070 Ti Super" to find_deal.
_PRODUCT_NOUN = r"(?:products?|prices?|deals?|ones?|rated|results?|options?|choices?)"
_PRODUCT_COUNT = r"(?:top|best|first|cheapest|three|two|few|several|\d+)"
_PRODUCT_READ = _LazyPattern(
    r"(?:read|recite|say|tell)(?:\s+back)?\s+(?:me\s+)?(?:the\s+|these\s+|those\s+)?"
    rf"(?:{_PRODUCT_COUNT}\s+)*(?:{_PRODUCT_NOUN}|{_PRODUCT_COUNT}|them|these|those)\b"
    rf"|(?:what|how|who|where)\w*\b\s+(?:are|is)\s+(?:the\s+|these\s+|those\s+|their\s+)?"
    rf"(?:{_PRODUCT_COUNT}\s+)*(?:{_PRODUCT_NOUN}|{_PRODUCT_COUNT})\b"
    rf"|(?:compare|rank)\s+(?:the\s+|these\s+|those\s+|their\s+)?"
    rf"(?:{_PRODUCT_COUNT}\s+)*(?:{_PRODUCT_NOUN}|{_PRODUCT_COUNT}|them|these|those)\b",
    re.IGNORECASE,
)


def _iso_arch(spoken: str) -> str:
    """The architecture name Spaced uses for a spoken arch word ("" when unknown)."""
    key = re.sub(r"[^a-z0-9]", "", spoken.casefold())
    return _ISO_ARCH_NAMES.get(key, key)


def _route_iso_download(s: str) -> ToolCall | None:
    """download_iso for an ISO request, tried only after every other rule has failed.

    The request must name an ISO, Spaced, Linux or an architecture, so "download the
    image" is left to the model instead of fetching a multi-gigabyte file.
    """
    match = _DOWNLOAD_ISO.fullmatch(s)
    if match is None:
        return None
    folded = s.casefold()
    if not re.search(r"(?:iso|spaced|linux)", folded) and not re.search(_ISO_ARCH_WORD, folded):
        return None
    arch = _iso_arch(match.group("arch") or match.group("arch2") or "") or "amd64"
    args = {"arch": arch}
    folder = (match.group("folder") or "").strip()
    if folder:
        args["folder"] = folder
    return ToolCall("download_iso", args)
# Reading a price or booking search back aloud instead of only opening it (crhy/voxa#48).
_DEAL_NOUN = r"(?:results?|options?|choices?|fares?|flights?|hotels?|tickets?|deals?|prices?|ones?)"
_DEAL_COUNT = r"(?:top|best|first|cheapest|three|two|few|several|\d+)"
_DEAL_READ = _LazyPattern(
    r"(?:read|recite|speak|tell)(?:\s+back)?\s+(?:me\s+)?(?:the\s+|these\s+|those\s+|my\s+)?"
    rf"(?:{_DEAL_COUNT}\s+)*(?:{_DEAL_NOUN}|{_DEAL_COUNT})\b"
    rf"|(?:what|how)\b.*?\b(?:are|is)\s+(?:the\s+)?(?:{_DEAL_COUNT}\s+)*{_DEAL_NOUN}\b"
    rf"|(?:compare|rank)\s+(?:the\s+|these\s+|my\s+|both\s+)?"
    rf"(?:{_DEAL_COUNT}\s+)*(?:{_DEAL_NOUN}|them|these|those)\b",
    re.IGNORECASE,
)

def route(text: str) -> ToolCall | None:
    """Map a spoken command to a tool call, or None when no rule matches."""
    if is_talk(text):
        return None
    call = _route_command(text)
    if call is not None:
        return call
    s = _prepare(normalize(text))
    iso_call = _route_iso_download(s)
    if iso_call is not None:
        return iso_call
    # Tried only when the whole text matched nothing, so a command that already
    # routed can never change meaning by having a greeting cut off its first word.
    glued = _GLUED_LEADING.sub("", s, count=1).strip(" .,!?").strip()
    if glued and glued != s:
        return _route_command(glued) or _route_iso_download(glued)
    # The same single retry for a filler word kept in front of the command: when nothing
    # matched, cut it once ("up, read my notes") and try again.
    junked = _JUNK_LEADING.sub("", s, count=1).strip(" .,!?").strip()
    if junked and junked != s:
        call = _route_command(junked) or _route_iso_download(junked)
        if call is not None:
            return call
    # Last: an everyday way to ask ("it's way too loud in here") stands for a plain command (#234).
    asked = plain_request(text)
    if asked is None:
        return None
    return _route_command(asked) if isinstance(asked, str) else ToolCall(*asked)


def _route_command(text: str) -> ToolCall | None:
    global _LAST_SCROLL_DIRECTION

    s = _prepare(normalize(text))
    if not s:
        return None
    if "percent" in s:  # "fifty percent" is "50 percent" for every rule below (#249)
        s = _PERCENT_WORDS.sub(lambda found: calc.spoken_number(calc.parse_number(found[1].replace("-", " ")) or 0) + " percent", s)

    def call(tool: str, **args: str) -> ToolCall:
        return ToolCall(tool, args)

    if is_start_dictation(s):
        return None
    if _IDENTITY.fullmatch(s):
        return call("identity")
    if _BRIEFING.fullmatch(s):
        return call("daily_briefing")
    # Before is_compound: "yes, send the form" chains a yes and a command verb, so the
    # compound guard would drop it before the form tools are ever reached (crhy/voxa#63).
    if _FORM_READ.fullmatch(s):
        return call("form_read")
    if _FORM_FILL.fullmatch(s):
        return call("form_fill")
    if _FORM_SUBMIT.fullmatch(s):
        return call("form_submit")
    # Before _FIELD_FILL: "fill and submit the name field with rhY" would otherwise be caught by the
    # looser fill pattern with the field name swallowing "and submit" (crhy/voxa#63, f672).
    field_fill_and_submit = _FIELD_FILL_AND_SUBMIT.fullmatch(s)
    if field_fill_and_submit:
        return call(
            "fill_and_submit",
            field=(field_fill_and_submit.group("field") or field_fill_and_submit.group("field2")).strip(),
            value=(field_fill_and_submit.group("value") or field_fill_and_submit.group("value2")).strip(),
        )
    field_fill = _FIELD_FILL.fullmatch(s)
    if field_fill:
        return call(
            "fill_field",
            field=(field_fill.group("field") or field_fill.group("field2")).strip(),
            value=(field_fill.group("value") or field_fill.group("value2")).strip(),
        )
    if is_compound(s):
        type_match = _TYPE.fullmatch(s)
        if type_match and not _DOCUMENT.match(type_match.group(1)):
            return ToolCall("type_text", {"text": type_match.group(1)})
        return None

    slower = _REPEAT_SLOWER.fullmatch(s)
    if slower:
        return call("say_again", change="faster" if slower["how"] in {"faster", "quicker"} else "slower")
    for rule, how in ((_WRITE_THAT_DOWN, "note"), (_TYPE_THAT, "type"), (_REMEMBER_THAT, "remember")):
        that = rule.fullmatch(s)
        if that and not (how == "remember" and _REMEMBERS.match(text)):
            words = next(filter(None, that.groups())).casefold()
            return call("use_that", how=how, whose="hers" if "you" in words else "mine" if " i " in words else "")
    if _REPEAT_LAST.fullmatch(s):
        return call("repeat_last")
    if _READ_BACK.fullmatch(s):
        return call("read_back_last")
    interpreter_start = _INTERPRETER_START.fullmatch(s)
    if interpreter_start:
        sides = interpreter.pair_in(interpreter_start.group(1) or "")
        if sides is not None:
            return call("interpreter_start", language_a=sides[0], language_b=sides[1])
        tail = " ".join(re.findall(r"[a-z']+", (interpreter_start.group(1) or "").lower()))
        if not tail or all(word in _INTERPRETER_TAIL_FILLERS for word in tail.split()):
            return call("interpreter_start", language_a="", language_b="")
    if _INTERPRETER_STOP.fullmatch(s):
        return call("interpreter_stop")
    if _INTERPRETER_STATUS.fullmatch(s):
        return call("interpreter_status")
    if _INTERPRETER_SWITCH.fullmatch(s):
        return call("interpreter_switch")
    if _TURN_LOG_CLEAR.fullmatch(s):
        return call("turn_log_clear")
    if _TURN_LOG_SHOW.fullmatch(s):
        return call("turn_log_show")
    say_in_match = _SAY_IN.fullmatch(s)
    if say_in_match and translate.language_name(say_in_match.group(2)) is not None:
        return call("say_in_language", phrase=say_in_match.group(1).strip("\"'“”"), language=say_in_match.group(2))
    after_me_match = _REPEAT_AFTER_ME.fullmatch(s)
    if after_me_match:
        return call("say_text", text=after_me_match.group(1))
    say_match = _SAY_TEXT.fullmatch(s)
    if say_match and normalize(text).strip().casefold().startswith("say "):
        return call("say_text", text=say_match.group(1))

    timer_call = timertalk.parse(s)
    if timer_call is not None:
        return call(timer_call[0], **timer_call[1])
    timer_match = _TIMER_SET.fullmatch(s)
    if timer_match:
        return call("set_timer", duration=(timer_match.group("dur") or timer_match.group("dur2") or "").strip())
    if _BILLS_DUE.fullmatch(s):
        return call("bills_due")
    if _SUBSCRIPTIONS_LIST.fullmatch(s):
        return call("subscriptions_list")
    # "Remind me about my bills" is a bills reminder, not a reminder without a time (#252).
    if _BILLS_REMIND.fullmatch(s):
        return call("bills_remind")
    remind_to = _REMIND_TO.fullmatch(s)
    # "Remind me tonight to call mum", "remind me to meet Ana at the shop at five", "set an alarm for seven" (#239)
    reminder = reminders.parse_request(s, datetime.now())
    if reminder is not None and (remind_to is None or reminder[1]["text"] != remind_to.group(1)):
        return call(reminder[0], **reminder[1])
    if remind_to:
        return call("set_reminder", when=remind_to.group(2), text=remind_to.group(1))
    remind_when = _REMIND_WHEN.fullmatch(s)
    if remind_when:
        return call("set_reminder", when=f"{remind_when.group(1)} {remind_when.group(2)}", text=remind_when.group(3))
    if _LIST_REMINDERS.fullmatch(s):
        return call("list_reminders")
    if _CANCEL_TIMERS_TOO.fullmatch(s):
        return call("cancel_reminders", which=timertalk.ALL)
    if _CANCEL_REMINDERS.fullmatch(s):
        return call("cancel_reminders")
    date_remember = _DATE_REMEMBER.fullmatch(s)
    if date_remember:
        return call("date_remember", kind=date_remember.group("kind").lower(), name=_date_name(date_remember.group("name")), when=date_remember.group("when"))
    date_bill = _DATE_BILL.fullmatch(s)
    if date_bill:
        bill_when = date_bill.group("when") or date_bill.group("paywhen")
        if dates.parse_monthly(bill_when) is None and dates.parse_day(bill_when, date.today()) is None:
            date_bill = None
    if date_bill:
        return call("date_remember", kind="bill", name=_date_name(date_bill.group("name") or date_bill.group("pay")), when=bill_when)
    date_subscription = _DATE_SUBSCRIPTION.fullmatch(s)
    if date_subscription:
        sub_when = date_subscription.group("when") or date_subscription.group("renewwhen")
        if dates.parse_monthly(sub_when) is None and dates.parse_day(sub_when, date.today()) is None:
            date_subscription = None
    if date_subscription:
        return call("date_remember", kind="subscription", name=_date_name(date_subscription.group("name") or date_subscription.group("renew")), when=sub_when)
    date_service = _DATE_SERVICE.fullmatch(s)
    if date_service and dates.parse_monthly(date_service.group("when")) is None and dates.parse_day(date_service.group("when"), date.today()) is None:
        date_service = None
    if date_service:
        return call("date_remember", kind="service", name=_date_name(date_service.group("name")), when=date_service.group("when"))
    date_due = _DATE_DUE.fullmatch(s)
    if date_due and (
        dates.parse_day(date_due.group("when"), date.today()) is None
        or re.match(r"(?:what|who|when|where|why|how)\b", date_due.group("name"), re.IGNORECASE)
    ):
        date_due = None  # "what is due process": not a deadline unless a real date follows
    if date_due:
        return call("date_remember", kind="deadline", name=_date_name(date_due.group("name")), when=date_due.group("when"))
    date_deadline = _DATE_DEADLINE.fullmatch(s)
    if date_deadline:
        return call("date_remember", kind="deadline", name=_date_name(date_deadline.group("name")), when=date_deadline.group("when"))
    if _DATE_BILLS_QUESTION.fullmatch(s):
        return call("date_upcoming", kind="bill")
    if _DATE_SUBSCRIPTIONS_QUESTION.fullmatch(s):
        return call("date_upcoming", kind="subscription", days="365")
    when_bill = _DATE_WHEN_BILL.fullmatch(s)
    if when_bill:
        return call("date_when", name=_date_name(when_bill.group("name")))
    when_renew = _DATE_WHEN_RENEW.fullmatch(s)
    if when_renew:
        return call("date_when", name=_date_name(when_renew.group("name")))
    date_when = _DATE_WHEN.fullmatch(s)
    if date_when:
        return call("date_when", name=_date_name(date_when.group("name") or date_when.group("due")))
    if _DATE_UPCOMING.fullmatch(s):
        return call("date_upcoming")
    date_forget = _DATE_FORGET.fullmatch(s)
    if date_forget:
        return call("date_forget", name=_date_name(date_forget.group("name") or date_forget.group("deadline") or date_forget.group("bill") or date_forget.group("subscription") or date_forget.group("service")))
    trip_add = _TRIP_ADD.fullmatch(s)
    if trip_add:
        return call("expense_add", amount=trip_add.group("a1"), what=trip_add.group("w1"), tag=trip_add.group("t1"))
    trip_cost = _TRIP_COST.fullmatch(s)
    if trip_cost:
        return call("trip_cost", name=trip_cost.group("n1") or trip_cost.group("n2"))
    budget_set = _BUDGET_SET.fullmatch(s)
    if budget_set:
        return call(
            "budget_set",
            category=budget_set.group("c1") or budget_set.group("c2"),
            amount=budget_set.group("a1") or budget_set.group("a2"),
        )
    budget_status = _BUDGET_STATUS.fullmatch(s)
    if budget_status:
        return call("budget_status", category=budget_status.group("c1") or budget_status.group("c2") or "")
    expense_add = _EXPENSE_ADD.fullmatch(s)
    if expense_add:
        return call(
            "expense_add",
            amount=expense_add.group("a1") or expense_add.group("a2") or expense_add.group("a3") or expense_add.group("a4"),
            what=expense_add.group("w1") or expense_add.group("w2") or expense_add.group("w3") or expense_add.group("w4"),
        )
    expense_total = _EXPENSE_TOTAL.fullmatch(s)
    if expense_total:
        return call(
            "expense_total",
            period=expense_total.group("p1") or expense_total.group("p2") or "",
            category=expense_total.group("c1") or expense_total.group("c2") or "",
        )
    expense_breakdown = _EXPENSE_BREAKDOWN.fullmatch(s)
    if expense_breakdown:
        return call("expense_breakdown", period=expense_breakdown.group("p1") or expense_breakdown.group("p2") or "")
    expense_undo = _EXPENSE_UNDO.fullmatch(s)
    if expense_undo:
        return call("expense_undo")
    if _EXPENSE_SHEET.fullmatch(s):
        return call("expense_spreadsheet")
    invoice_email = _INVOICE_EMAIL.fullmatch(s)
    if invoice_email:
        return call("email_invoice", to=invoice_email.group("to"))
    invoice_made = _INVOICE_MADE.fullmatch(s)
    if invoice_made:
        return call("make_invoice", line=s)
    invoice_bare = _INVOICE_BARE.fullmatch(s)
    if invoice_bare:
        return call("make_invoice", line=s)
    invoice_read = _INVOICE_READ.fullmatch(s)
    if invoice_read:
        return call("invoice_read")
    receipt_log = _RECEIPT_LOG.fullmatch(s)
    if receipt_log:
        named = receipt_log.group("f1") or ""
        path = (
            receipt_log.group("w1")
            or receipt_log.group("w2")
            or receipt_log.group("w3")
            or (named if "." in named else "")
        )
        return call("receipt_log", path=path.strip())
    statement_import = _STATEMENT_IMPORT.fullmatch(s)
    if statement_import:
        return call(
            "import_statement",
            name=(statement_import.group("n1") or statement_import.group("n2") or "").strip(),
        )
    statement_compare = _STATEMENT_COMPARE.fullmatch(s)
    if statement_compare:
        return call(
            "statement_compare",
            month=(
                statement_compare.group("m1")
                or statement_compare.group("m2")
                or statement_compare.group("m3")
                or statement_compare.group("m3b")
                or ""
            ),
            category=statement_compare.group("c1") or statement_compare.group("c2") or "",
        )
    statement_report = _STATEMENT_REPORT.fullmatch(s)
    if statement_report:
        return call("statement_report", month=statement_report.group("m1") or statement_report.group("m2") or "")
    event_plan = _EVENT_PLAN.fullmatch(s)
    if event_plan:
        event = event_plan.group("event").strip()
        tail = event_plan.group("tail").strip()
        when = re.sub(r"^(?:for|on)\s+", "", tail, flags=re.IGNORECASE).strip()
        return call("event_plan", event=event, when=when)
    # crhy/voxa#65 step 2: the action items of a meeting note become calendar entries. It sits
    # before the calendar rules so "add the action items ... to my calendar" is not read as an
    # appointment called "the action items"; the rules above keep spending intact.
    note_actions = _MEETING_NOTE_ACTIONS.fullmatch(s)
    if note_actions:
        spoken = note_actions.group("name") or (note_actions.group("lead") or "").removesuffix("'s")
        day, keyword = _note_scope(spoken)
        return call(
            "meeting_note_actions",
            name=keyword,
            day=day,
            when=(note_actions.group("when") or "").strip(),
        )
    hotel = _HOTEL_OPTIONS.fullmatch(s)
    if hotel:
        found = hotel.groupdict()
        hotel_args = {"city": (found["city"] or "").strip()}
        for hotel_key in ("check_in", "check_out", "guests"):
            if (found[hotel_key] or "").strip():
                hotel_args[hotel_key] = found[hotel_key].strip()
        return call("hotel_options", **hotel_args)
    for _cal_add in (_CAL_ADD1, _CAL_ADD2, _CAL_ADD3, _CAL_ADD4):
        _cal_m = _cal_add.fullmatch(s)
        if _cal_m and _cal_m.group("when") and split_when(_cal_m.group("when"), date.today()) is not None:
            return call("calendar_add", title=_cal_m.group("title").strip(), when=_cal_m.group("when").strip())
    cal_day = _CAL_DAY1.fullmatch(s) or _CAL_DAY2.fullmatch(s) or _CAL_DAY3.fullmatch(s) or _CAL_DAY4.fullmatch(s)
    if cal_day:
        return call("calendar_day", day=cal_day.group("day") or "")
    if _CAL_NEXT.fullmatch(s):
        return call("calendar_next")
    cal_free = _CAL_FREE.fullmatch(s)
    if cal_free:
        free_day = _free_day_phrase(cal_free.group("day1") or cal_free.group("day2") or cal_free.group("day3") or "")
        if free_day and split_when(free_day, date.today()) is None:
            cal_free = None
    if cal_free:
        return call(
            "calendar_free",
            day=free_day,
            minutes=(cal_free.group("need1") or cal_free.group("need3") or "").strip(),
        )
    cal_move = _CAL_MOVE.fullmatch(s)
    if cal_move and cal_move.group("when") and split_when(cal_move.group("when"), date.today()) is not None:
        return call("calendar_move", title=cal_move.group("title").strip(), when=cal_move.group("when").strip())
    cal_cancel = _CAL_CANCEL.fullmatch(s)
    if cal_cancel and _CAL_NAMED.search(s):
        return call("calendar_cancel", title=cal_cancel.group("title"))
    travel_add = _TRAVEL_DOC_ADD.fullmatch(s)
    if travel_add:
        return call("travel_doc_add", document=travel_add.group("doc").strip(), expires=travel_add.group("expires").strip())
    travel_when = _TRAVEL_DOC_WHEN.fullmatch(s)
    if travel_when:
        return call("travel_doc_when", document=travel_when.group("doc").strip())
    if _TRAVEL_DOC_LIST.fullmatch(s):
        return call("travel_doc_list")
    travel_forget = _TRAVEL_DOC_FORGET.fullmatch(s)
    if travel_forget:
        return call("travel_doc_forget", document=travel_forget.group("doc").strip())
    secret_save = _SECRET_SAVE.fullmatch(s)
    if secret_save:
        return call("save_secret", name=secret_save.group("noun").strip(), value=secret_save.group("value").strip())
    secret_forget = _SECRET_FORGET.fullmatch(s)
    if secret_forget:
        name = ((secret_forget.group("qual") or "") + secret_forget.group("noun")).strip()
        return call("forget_secret", name=name)
    mem_remember = _MEMORY_REMEMBER.fullmatch(s)
    if mem_remember:
        return call("remember_fact", fact=mem_remember.group("fact"))
    if _MEMORY_LIST.fullmatch(s):
        return call("list_facts")
    mem_recall = _MEMORY_RECALL.fullmatch(s)
    if mem_recall:
        topic = next(mem_recall.group(name) for name in ("t1", "t2", "t3", "t4", "t5", "t6") if mem_recall.group(name))
        asked_her = mem_recall.group("know") or mem_recall.group("know2") or mem_recall.group("know3")
        if asked_her and not re.search(r"\b(?:my|our|i|me|we)\b", topic, re.IGNORECASE):
            return call("recall_fact", topic=topic, or_answer="yes")
        return call("recall_fact", topic=topic)
    mem_forget = _MEMORY_FORGET.fullmatch(s)
    if mem_forget:
        return call("forget_fact", topic=mem_forget.group("t1") or mem_forget.group("t2"))
    list_progress = _LIST_PROGRESS.fullmatch(s)
    if list_progress:
        return call("list_progress", list=_list_word(list_progress.group("list")))
    if _LIST_PENDING.fullmatch(s):
        return call("list_pending")
    if _LIST_NEXT.fullmatch(s):
        return call("list_next")
    focus_start = _FOCUS_START.fullmatch(s)
    if focus_start:
        return call(
            "focus_start",
            duration=focus_start.group("dur1") or focus_start.group("dur2") or "",
            what=focus_start.group("what") or "",
        )
    focus_need = _FOCUS_NEED.fullmatch(s)
    if focus_need:
        return call("focus_start", duration=focus_need.group("dur") or "", what="")
    if _FOCUS_POMODORO.fullmatch(s):
        return call("focus_start", duration="", what="")
    focus_protect = _FOCUS_PROTECT.fullmatch(s)
    if focus_protect:
        return call("focus_start", duration=focus_protect.group("dur"), what=focus_protect.group("what") or "")
    if _FOCUS_STATUS.fullmatch(s):
        return call("focus_status")
    if _FOCUS_STOP.fullmatch(s):
        return call("focus_stop")
    convert_to = _CONVERT_TO.fullmatch(s)
    if convert_to and target_extension(convert_to.group("fmt")) is not None:
        return call("convert_file", name=convert_to.group("name"), format=convert_to.group("fmt"), folder=convert_to.group("folder") or "")
    convert_as = _CONVERT_AS.fullmatch(s)
    if convert_as and target_extension(convert_as.group("fmt")) is not None:
        return call("convert_file", name=convert_as.group("name"), format=convert_as.group("fmt"), folder="")
    convert_make = _CONVERT_MAKE.fullmatch(s)
    if convert_make and target_extension(convert_make.group("fmt")) is not None:
        return call("convert_file", name=convert_make.group("name"), format=convert_make.group("fmt"), folder="")
    transcribe = _TRANSCRIBE.fullmatch(s)
    if transcribe:
        return call("transcribe_file", name=transcribe.group("name"), folder=transcribe.group("folder") or "")
    if _CANCEL_TRANSCRIBE.fullmatch(s):
        return call("cancel_transcription")
    if _KEEP_PARTIAL.fullmatch(s):
        return call("keep_partial_transcript")
    note_save = _MEETING_NOTE_SAVE.fullmatch(s)
    if note_save:
        return call(
            "meeting_note_from_recording",
            name=note_save.group("name") or "",
            folder=note_save.group("folder") or "",
        )
    note_decided = _MEETING_NOTE_DECIDED.fullmatch(s)
    if note_decided:
        day, keyword = _note_scope(note_decided.group("scope"))
        # "what did we decide" on its own stays the conversation summary; only a day
        # or a topic asks the meeting archive.
        if day or keyword:
            return call("meeting_note_recall", day=day, keyword=keyword)
    note_read = _MEETING_NOTE_READ.fullmatch(s)
    if note_read:
        day, keyword = _note_scope(note_read.group("keyword") or "")
        return call("meeting_note_recall", day=day, keyword=keyword)
    if _CAL_CONFLICTS.fullmatch(s):
        return call("calendar_conflicts")
    for _cal_weekly in (_CAL_WEEKLY1, _CAL_WEEKLY2, _CAL_WEEKLY3):
        _cal_w = _cal_weekly.fullmatch(s)
        if _cal_w and parse_time(_cal_w.group("time")) is not None:
            return call(
                "calendar_add_weekly",
                title=_cal_w.group("title").strip(),
                weekday=_cal_w.group("day").lower(),
                time=_canonical_time(_cal_w.group("time")),
            )
    if _CAL_WEEK_Q.fullmatch(s):
        return call("calendar_week", person="")
    week_person = _CAL_WEEK_PERSON.fullmatch(s)
    if week_person:
        return call(
            "calendar_week",
            person=week_person.group("name") or week_person.group("name2") or week_person.group("name3"),
        )
    if _CAL_BUSY.fullmatch(s):
        return call("calendar_busy")
    if _WHY_SLOW.fullmatch(s):
        return call("top_cpu")
    if _WHY_MEMORY.fullmatch(s):
        return call("top_memory")
    if _TROUBLE.fullmatch(s):
        return call("system_problems")
    if _HEADS_UP.fullmatch(s):
        return call("heads_up")
    if _FORGOTTEN.fullmatch(s):
        return call("what_did_i_forget")
    if _SUGGEST_NEXT.fullmatch(s):
        return call("suggest_next_action")
    meeting_brief = _MEETING_BRIEF.fullmatch(s)
    if meeting_brief:
        return call(
            "meeting_brief",
            title=meeting_brief.group("title") or meeting_brief.group("title2"),
        )
    project_status = _PROJECT_STATUS.fullmatch(s)
    if project_status:
        name = (
            project_status.group("n1")
            or project_status.group("n2")
            or project_status.group("n3")
            or project_status.group("n4")
            or ""
        )
        return call("project_status", name=name)
    if _MODEL_STATUS.fullmatch(s):
        return call("model_status")
    meal_shop = _MEAL_SHOP.fullmatch(s)
    if meal_shop:
        return call("meal_shop", name=meal_shop.group("name") or meal_shop.group("name2") or "")
    meal_plan = _MEAL_PLAN.fullmatch(s)
    if meal_plan:
        return call("meal_plan")
    meal_idea = _MEAL_IDEA.fullmatch(s)
    if meal_idea:
        return call("meal_idea", tag=meal_idea.group("tag") or "")
    backup_now = _BACKUP_NOW.fullmatch(s)
    if backup_now:
        return call("backup_now")
    backup_last = _BACKUP_LAST.fullmatch(s)
    if backup_last:
        return call("backup_last")
    sort_preview = _SORT_PREVIEW.fullmatch(s)
    if sort_preview:
        spoken = sort_preview.group(1) or sort_preview.group(2) or ""
        if folder_key(spoken) is not None:
            return call("sort_folder_preview", folder=spoken)
    project_steps = _PROJECT_STEPS.fullmatch(s)
    if project_steps:
        goal = project_steps.group("g1") or project_steps.group("g2") or project_steps.group("g3") or project_steps.group("g4")
        return call("project_steps", goal=goal)
    trip_plan = _TRIP_PLAN.fullmatch(s)
    if trip_plan:
        days = (trip_plan.group("days") or "").lower()
        tail = trip_plan.group("tail")
        if not days:
            day_match = _TRIP_DAY_WORD.search(tail)
            if day_match:
                days = day_match.group(1).lower()
                tail = tail[: day_match.start()] + tail[day_match.end():]
        tail = re.sub(rf"\b(?:{_TRIP_NOUN})\b", "", tail, flags=re.IGNORECASE)
        tail = re.sub(r"^\s*days?\b", "", tail, flags=re.IGNORECASE)
        place = _TRIP_CONNECTOR.split(tail)[-1]
        place = re.sub(r"\s+", " ", place).strip()
        return call("trip_plan", place=place, days=days)
    trip_read = _TRIP_READ.fullmatch(s)
    if trip_read:
        return call("trip_read", place=trip_read.group("place").strip())
    trip_forget = _TRIP_FORGET.fullmatch(s)
    if trip_forget:
        return call("trip_forget", place=trip_forget.group("place").strip())
    if _CONVO_SUMMARY.fullmatch(s):
        return call("conversation_summary")
    doc_extract = _DOC_EXTRACT.fullmatch(s)
    if doc_extract:
        found = doc_extract.groupdict()
        name = next(found[key] for key in ("n1", "n2", "n3") if found[key])
        return call("doc_extract", name=name.strip())
    travel = _TRAVEL_OPTIONS.fullmatch(s)
    if travel:
        found = travel.groupdict()
        if found["what"]:
            return call("travel_options", what=found["what"], place=found["place"].strip(), problem=found["problem"])
        return call("travel_options", what=found["what2"], place=found["place2"].strip(), problem="missed")
    family_add = _FAMILY_ADD.fullmatch(s)
    if family_add and split_when(family_add.group("when"), date.today()) is not None:
        return call(
            "family_add",
            person=family_add.group("person").strip(),
            event=family_add.group("event").strip(),
            when=family_add.group("when").strip(),
        )
    if _FAMILY_WEEK.fullmatch(s):
        return call("family_week", person="")
    family_remove = _FAMILY_REMOVE.fullmatch(s)
    if family_remove:
        return call(
            "family_remove",
            person=family_remove.group("person").strip(),
            event=family_remove.group("event").strip(),
        )
    finance_sort = _FINANCE_SORT.fullmatch(s)
    if finance_sort:
        return call("finance_sort")
    finance_undo = _FINANCE_UNDO.fullmatch(s)
    if finance_undo:
        return call("finance_undo")
    finance_count = _FINANCE_COUNT.fullmatch(s)
    if finance_count:
        kind = finance_count.group("kind1") or finance_count.group("kind2")
        return call("finance_count", kind=kind)
    presentation = _PRESENTATION.fullmatch(s)
    if presentation:
        return call(
            "presentation_make",
            topic=presentation.group("topic").strip(),
            count=presentation.group("count") or "",
        )
    if _A_RIDE.fullmatch(s):
        return call("ride_quote", request=s)
    grocery = _GROCERY_ORDER.fullmatch(s)
    if grocery:
        found = grocery.groupdict()
        if found["items"]:
            return call(
                "grocery_order",
                items=found["items"].strip(),
                store=(found["store"] or "").strip(),
            )
        return call(
            "grocery_order",
            items=(found["gitems"] or "").strip(),
            store=(found["gstore"] or "").strip(),
        )
    list_add = _LIST_ADD.fullmatch(s)
    if list_add:
        return call("list_add", item=list_add.group("item"), list=_list_word(list_add.group("list")))
    list_added = _LIST_ADDED.fullmatch(s)
    if list_added:
        return call("list_add", item=list_added.group("item"), list=_list_word(list_added.group("list")))
    list_read = _LIST_READ.fullmatch(s)
    if list_read:
        return call("list_read", list=_list_word(list_read.group("a") or list_read.group("b") or list_read.group("c")))
    list_done = _LIST_DONE.fullmatch(s)
    if list_done:
        found = list_done.groupdict()
        return call(
            "list_done",
            item=next(found[key] for key in ("i1", "i2", "i3", "i4") if found[key]),
            list=_list_word(next((found[key] for key in ("l1", "l2", "l3", "l4") if found[key]), "")),
        )
    list_remove = _LIST_REMOVE.fullmatch(s)
    if list_remove:
        return call("list_remove", item=list_remove.group("item"), list=_list_word(list_remove.group("list")))
    list_clear = _LIST_CLEAR.fullmatch(s)
    if list_clear:
        return call("list_clear", list=_list_word(list_clear.group("list")))
    take_note = _TAKE_NOTE.fullmatch(s)
    if take_note:
        return call("take_note", text=take_note.group(1))
    note_says = _NOTE_SAYS.fullmatch(s)
    if note_says:
        return call("take_note", text=note_says.group(1))
    write_down = _WRITE_DOWN.fullmatch(s)
    if write_down:
        return call("take_note", text=write_down.group(1))
    if _READ_NOTES.fullmatch(s):
        return call("read_notes")
    if _DELETE_LAST_NOTE.fullmatch(s):
        return call("delete_last_note")
    if _OPEN_NOTES.fullmatch(s):
        return call("open_notes")
    if _TAKE_SCREENSHOT.fullmatch(s):
        return call("take_screenshot")
    if _TAKE_PICTURE.fullmatch(s):
        return call("take_picture")
    if _SHOW_PICTURE.fullmatch(s):
        return call("show_picture")

    browse_match = _BROWSE.fullmatch(s)
    if browse_match and "." in browse_match.group(1):
        return call("browse", url=browse_match.group(1))
    recite_by = _RECITE_BY.fullmatch(s)
    if recite_by:
        return call("recite_poem", author=recite_by.group(1))
    if re.fullmatch(r"(?:recite|read|say)\s+(?:me\s+)?(?:a|some|another)\s+poem", s, re.IGNORECASE):
        return call("recite_poem")
    recite_title = _RECITE_TITLE.fullmatch(s)
    if recite_title:
        if recite_title.group(2):
            return call("recite_poem", title=recite_title.group(1), author=recite_title.group(2))
        return call("recite_poem", title=recite_title.group(1))
    # Before read_page: "read this text file" must not read the web page.
    if _READ_THIS_FILE.fullmatch(s):
        return call("read_text_file")
    read_file_match = _READ_FILE.fullmatch(s)
    if read_file_match:
        return call("read_text_file", name=read_file_match.group(1))
    if _PAGE_OUTLINE.fullmatch(s):
        return call("page_outline")
    if _READ_PAGE.fullmatch(s):
        return call("read_page")
    if _READ_CLIPBOARD.fullmatch(s):
        return call("read_clipboard_aloud")
    download_match = _DOWNLOAD_FILE.fullmatch(s)
    if download_match:
        link = (download_match.group("name") or download_match.group("noun")).strip()
        if link:
            return call("download_file", link=link)
    wait_match = _WAIT_FOR.fullmatch(s)
    if wait_match:
        return call("wait_for", text=wait_match.group("text").strip())
    ui_in_match = _UI_PRESS_IN.fullmatch(s)
    if ui_in_match:
        return call("press_button", label=ui_in_match.group(1), app=ui_in_match.group(2))
    click_probe = _CLICK.fullmatch(s)
    if not (click_probe and click_probe.group(2)):
        ui_button_match = _UI_PRESS_BUTTON.fullmatch(s)
        if ui_button_match:
            return call("press_button", label=ui_button_match.group(1))
    ui_list_match = _UI_LIST_BUTTONS.fullmatch(s)
    if ui_list_match:
        app = next((g for g in ui_list_match.groups() if g), "")
        return call("list_buttons", app=app)
    if _UI_READ_WINDOW.fullmatch(s):
        return call("read_window")
    click_match = _CLICK.fullmatch(s)
    if click_match:
        text_value = next(g for g in click_match.groups() if g is not None)
        return call("click_on", text=text_value)
    search_match = _SEARCH_SITE.fullmatch(s)
    if search_match:
        return call("search_site", query=search_match.group(1))
    scroll_match = _SCROLL.fullmatch(s)
    if scroll_match:
        if scroll_match.group(2) or scroll_match.group(3):
            amount = scroll_match.group(2) or scroll_match.group(3)
        elif "a little" in s:
            amount = "little"
        else:
            amount = "page"
        if amount == "top":
            direction = "up"
        elif amount == "bottom":
            direction = "down"
        else:
            direction = "up" if "up" in s else "down"
        _LAST_SCROLL_DIRECTION = direction
        return call("scroll", direction=direction, amount=amount)
    if _KEEP_SCROLLING.fullmatch(s):
        return call("scroll", direction=_LAST_SCROLL_DIRECTION, amount="page")
    if _GO_BACK.fullmatch(s):
        return call("go_back")

    if _TV_LIST.fullmatch(s):
        return call("list_tv")
    if _TV_PLAY.fullmatch(s):
        return call("play_tv", name="")
    tv_match = _TV_CHANNEL.fullmatch(s)
    if (tv_match and livetv.is_channel(tv_match.group(1)) and re.search(
        r"\b(?:tv|television|channel|live)\b", s, re.IGNORECASE
    )) or (tv_match and livetv.clean_request(tv_match.group(1)) in _TV_NAMES):
        return call("play_tv", name=livetv.find(tv_match.group(1)).name)
    if _WHERE_AM_I.fullmatch(s):
        return call("where_am_i")
    if _LOCAL_NEWS.fullmatch(s):
        return call("local_news")
    if _NEWS_PAGE.fullmatch(s):
        return call("local_news", page="1")
    events_match = _LOCAL_EVENTS.fullmatch(s)
    if events_match:
        when = (events_match.group(2) or events_match.group(3) or "").casefold()
        return call("local_events", what=" ".join(events_match.group(1).casefold().split()), when=" ".join(when.split()))
    weather_in = _WEATHER_IN.fullmatch(s)
    if weather_in:
        place = _WEATHER_TIME_TAIL.sub("", weather_in.group(1).strip()).strip(" ,.")
        if place and not re.fullmatch(r"my\s+area|here|town", place, re.IGNORECASE):
            return call("local_weather", place=place)
    if _LOCAL_WEATHER.fullmatch(s) or weather_in or _RAIN_ASK.fullmatch(s):
        return call("local_weather")

    reservation = parse_reservation(s, date.today())
    if reservation is not None:
        if _RESERVATION_PAGE.search(s) or not missing_details(reservation):
            return call("reservation_fill", request=s)
        return call("reservation_plan", request=s)

    from_match = _DIRECTIONS_FROM.fullmatch(s)
    if from_match:
        return call("directions", origin=from_match.group(1).strip(), destination=from_match.group(2).strip())
    loose_match = _DIRECTIONS_LOOSE.fullmatch(s)
    if loose_match:
        return call("directions", destination=loose_match.group(1).strip())
    directions_match = _DIRECTIONS.fullmatch(s)
    if directions_match:
        destination = next(g for g in directions_match.groups() if g).strip()
        # "navigate to github.com" is a web address, not a place: leave it to the URL rules below.
        if not re.fullmatch(r"[\w-]+(?:\.[\w-]+)+(?:/\S*)?", destination):
            mode = re.search(r"\b(walking|walk|on foot|biking|bike|cycling|transit|bus|train)\b", s, re.IGNORECASE)
            if mode:
                return call("directions", destination=destination, mode=mode.group(1).casefold())
            return call("directions", destination=destination)
    nearby_match = _NEAREST.fullmatch(s) or _NEAR_ME.fullmatch(s)
    if nearby_match:
        return call("find_nearby", what=nearby_match.group(1).strip())

    for pattern in (_IMAGE_SEARCH_FOR, _IMAGE_SEARCH_DO, _IMAGE_LOOK_LIKE, _IMAGE_OF, _IMAGE_BARE, _IMAGE_KIND):
        image_match = pattern.fullmatch(s)
        if not image_match:
            continue
        query = image_match.group(1)
        if pattern is _IMAGE_KIND:
            if query.lower() in _IMAGE_OWN_WORDS:
                continue
            if image_match.group(0).lower().endswith("wallpapers"):
                query = f"{query} wallpapers"
        return call("image_search", query=query)

    location_match = _LOCATION_SET.fullmatch(s)
    if location_match:
        return call("set_location", city=location_match.group(1))
    location_use = _LOCATION_USE.fullmatch(s)
    if location_use:
        return call("set_location", city=location_use.group(1))
    if _LOCATION_FORGET.fullmatch(s):
        return call("set_location", city="")

    # Bitcoin questions go to the user's own exchange (issue #46, read-only slice). They
    # are matched before the deal, currency and stock-market rules below, so "what's
    # Bitcoin at?" never falls into the stock-market rule while gold, silver and company
    # quotes keep going there.
    bitcoin_price_match = _BITCOIN_PRICE.fullmatch(s)
    spoken_currency = ""
    if bitcoin_price_match:
        spoken_currency = (bitcoin_price_match.group("cur1") or bitcoin_price_match.group("cur2")
                           or bitcoin_price_match.group("cur3") or bitcoin_price_match.group("cur4")
                           or bitcoin_price_match.group("cur5") or "")
        if spoken_currency and lookups.currency_code(spoken_currency) is None:
            bitcoin_price_match = None
    if bitcoin_price_match:
        return call("bitcoin_price",
                    currency=(lookups.currency_code(spoken_currency) or ""))
    bitcoin_inverse_match = _BITCOIN_INVERSE.fullmatch(s)
    if bitcoin_inverse_match:
        inverse_currency = lookups.currency_code(
            bitcoin_inverse_match.group("cur1") or bitcoin_inverse_match.group("cur2")
            or bitcoin_inverse_match.group("cur3") or "")
        if inverse_currency:
            return call("bitcoin_price", currency=inverse_currency, inverse="yes")
    if _BITCOIN_BALANCE.fullmatch(s):
        return call("bitcoin_balance")
    if _BITCOIN_ORDERS.fullmatch(s):
        return call("bitcoin_orders")
    bitcoin_buy_match = _BITCOIN_BUY.fullmatch(s)
    if bitcoin_buy_match:
        spoken_amount = (bitcoin_buy_match.group("amount1")
                         or bitcoin_buy_match.group("amount2") or "")
        value = parse_amount(spoken_amount)
        return call("bitcoin_buy", amount=(f"{value:g}" if value is not None else ""))
    # strata/f160: #48's read-back reader and #51's product reader share these phrases;
    # the older, broader flight/booking rule is tried first, and #51 keeps the phrases
    # only it matches ("products", "standing desk" style requests).
    if _DEAL_READ.fullmatch(s):
        return call("deal_results", request=s)
    if _PRODUCT_READ.fullmatch(s):
        return call("product_results", request=s)
    if parse_ride_request(s, date.today(), "") is not None:
        return call("ride_quote", request=s)

    if parse_request(s, date.today()):
        return call("find_deal", request=s)

    list_folder_match = _LIST_FOLDER.fullmatch(s)
    if list_folder_match and folder_key(list_folder_match.group(1)) is not None:
        return call("list_folder", folder=list_folder_match.group(1))

    where_file_match = _FIND_FILE.fullmatch(s)
    if where_file_match and re.match(r"where(?:'s| is)\s+(?:the |my |a )file\b", s, re.IGNORECASE):
        return call("find_file", name=where_file_match.group(1))

    set_email_match = _SET_EMAIL.fullmatch(s)
    if set_email_match:
        name = set_email_match.group(1)
        raw_email = set_email_match.group(2)
        spoken_email = spoken_address(raw_email)
        if not spoken_email and "@" not in raw_email and " at " not in raw_email.lower():
            low = raw_email.lower()
            nlow = name.lower()
            if nlow and low.startswith(nlow):
                rest = low[len(nlow):]
                for glue in ("at", "an"):
                    if rest.startswith(glue):
                        tail = rest[len(glue):]
                        if re.search(r"\.[a-z]{2,}$", tail):
                            spoken_email = f"{nlow}@{tail}"
                            break
        if spoken_email:
            address = spoken_email if " " not in raw_email else raw_email
            return call("set_contact_email", name=name, address=address)
    get_email_match = _GET_EMAIL.fullmatch(s)
    if get_email_match:
        return call("get_contact_email", name=get_email_match.group(1))
    forget_email_match = _FORGET_EMAIL.fullmatch(s)
    if forget_email_match:
        return call("forget_contact_email", name=forget_email_match.group(1))

    name_match = _SET_NAME.fullmatch(s)
    if name_match:
        return call("set_name", name=name_match.group(1).strip())
    if _GET_NAME.fullmatch(s):
        return call("get_name")
    if _FORGET_NAME.fullmatch(s):
        return call("forget_name")
    address_match = _SET_ADDRESS.fullmatch(s)
    if address_match:
        return call("set_home_address", home_address=address_match.group(1).strip())
    if _GET_ADDRESS.fullmatch(s):
        return call("get_home_address")
    if _FORGET_ADDRESS.fullmatch(s):
        return call("forget_home_address")
    phone_match = _SET_PHONE.fullmatch(s)
    if phone_match:
        return call("set_phone_number", phone_number=phone_match.group(1).strip())
    if _GET_PHONE.fullmatch(s):
        return call("get_phone_number")
    if _FORGET_PHONE.fullmatch(s):
        return call("forget_phone_number")

    if _RADIO_LIST.fullmatch(s):
        return call("list_radio")
    if _RADIO_WHAT.fullmatch(s):
        return call("radio_genre")
    if _REPORT_ASK.fullmatch(s):
        return call("report_problem")
    if _HELP_ASK.fullmatch(s):
        return call("voxa_help")
    help_topic = _HELP_TOPIC.fullmatch(s)
    if help_topic:
        topic = help_topic.group(1) or help_topic.group(2)
        if topic_for(topic) is not None:
            return call("voxa_help", topic=topic)

    world_time_match = _WORLD_TIME.fullmatch(s)
    if world_time_match and worldtime.zone_for(world_time_match.group(1)) is not None:
        return call("world_time", place=world_time_match.group(1))
    time_diff_match = _TIME_DIFF.fullmatch(s)
    if time_diff_match:
        place = time_diff_match.group(1) or time_diff_match.group(2) or time_diff_match.group(3)
        if worldtime.zone_for(place) is not None:
            return call("time_difference", place=place)
    if _TELL_TIME.fullmatch(s):
        return call("tell_time")
    if _TELL_DATE.fullmatch(s):
        return call("tell_date")
    if datemath.answer(s) is not None:
        return call("date_math", question=s)
    if calc.answer(s) is not None:
        return call("calculate", expression=s)
    if _DISK_SPACE.fullmatch(s):
        return call("disk_space")
    if _MEMORY_FREE.fullmatch(s):
        return call("memory_free")
    if _GPU_STATUS.fullmatch(s):
        return call("gpu_status")
    if _GPU_BRAIN_MOVE.fullmatch(s):
        return call("gpu_choose", move="cpu" if "cpu" in s else "other")
    if _GPU_BRAIN_WHERE.fullmatch(s):
        return call("gpu_status")
    if _CPU_STATUS.fullmatch(s):
        return call("cpu_status")
    if _SYSTEM_HEALTH.fullmatch(s):
        return call("system_health")
    if _BATTERY_LEVEL.fullmatch(s):
        return call("battery_level")

    if _WHICH_WINDOW.fullmatch(s):
        return call("active_window_name")
    if _WHATS_OPEN.fullmatch(s):
        return call("list_open_windows")

    if _CHECK_VERSION.fullmatch(s):
        return call("check_system_version")

    if _LIST_CHARACTERS.fullmatch(s):
        return call("list_characters")

    # Live quote questions must be handled before the general-question handoff below.
    exchange_match = _EXCHANGE_RATE.fullmatch(s)
    if exchange_match:
        found = exchange_match.groupdict()
        amount, base = lookups.money(found["base"] or found["base2"] or found["base3"])
        quote = lookups.currency_code(found["quote"] or found["quote2"] or found["quote3"])
        if base and quote:
            return call("exchange_rate", base=base, quote=quote, **({"amount": amount} if amount else {}))
    market_match = _MARKET.fullmatch(s)
    if market_match:
        return call("market", what=(market_match.group("what") or market_match.group("what2")
                                    or market_match.group("what3") or market_match.group("what4")
                                    or market_match.group("what5") or market_match.group("what6")
                                    or market_match.group("what7") or market_match.group("what8")
                                    or market_match.group("what9") or market_match.group("what_missing") or ""))

    if _NOW_PLAYING.fullmatch(s):
        return call("now_playing")

    order_note_match = _ORDER_NOTE.fullmatch(s)
    if order_note_match:
        return call(
            "order_status",
            note=order_note_match.group("note") or order_note_match.group("note2") or "",
        )
    arriving_match = _ARRIVING.fullmatch(s)
    if arriving_match:
        return call(
            "orders_arriving",
            when=arriving_match.group("when") or arriving_match.group("when2") or "",
        )
    # The spoken "summarise" verb (#56, f657) must be seen before _MAIL_READ, so
    # the verb is never read as "read": a scope word with a singular email means the
    # AI summary of the newest message, every other shape is the newest-N inbox scan.
    summarise_match = _MAIL_SUMMARISE.fullmatch(s)
    if summarise_match:
        scope = (summarise_match.group("scope") or "").strip()
        noun = (summarise_match.group("noun") or "").strip().casefold()
        if scope and noun in _MAIL_SUMMARISE_SINGULAR:
            return call("summarize_email")
        return call("summarize_inbox")
    # Reading the inbox hands-free (#56, part 1) must be seen before the general-question
    # handoff below, because "how many unread emails?" and "what's in my inbox?" are questions.
    # "open gmail", "show my email" and "check my inbox" still open the browser further down.
    mail_read_match = _MAIL_READ.fullmatch(s)
    if mail_read_match:
        who = (mail_read_match.group("who") or "").strip()
        if who:
            return call("mail_read", who=who)
        return call("mail_summary")
    if _MAIL_SUMMARY.fullmatch(s):
        return call("mail_summary")
    mail_find_match = _MAIL_FIND.fullmatch(s)
    if mail_find_match:
        kind = "tracking" if mail_find_match.group("tracking") else "ticket"
        who = (mail_find_match.group("who") or "").strip()
        if who:
            return call("mail_find", kind=kind, who=who)
        return call("mail_find", kind=kind)

    if _QUESTION.match(s):
        return None

    if _OPEN_MAIL.fullmatch(s):
        return call("open_site", name="gmail")
    if _COMPOSE.fullmatch(s):
        return call("compose_gmail")

    set_channel_match = _SET_CHANNEL.fullmatch(s)
    if set_channel_match:
        return call("set_youtube_channel", name=set_channel_match.group(1))

    set_owner_match = _SET_GITHUB_OWNER.fullmatch(s)
    if set_owner_match:
        return call("set_github_owner", name=set_owner_match.group(1))

    if _NOISE_ON.fullmatch(s):
        return call("set_noise_cancellation", state="on")
    if _NOISE_OFF.fullmatch(s):
        return call("set_noise_cancellation", state="off")
    if _NOISE_GET.fullmatch(s):
        return call("get_noise_cancellation")

    resume_app = _RESUME_APP.fullmatch(s)
    if resume_app:
        return call("resume_app", app=resume_app.group(1).strip())

    on_app = _PLAY_ON_APP.fullmatch(s)
    if on_app:
        action, query, app = (part.strip() for part in on_app.groups())
        app_key = app.casefold()
        if (
            # Streaming services are excluded from _NOT_AN_APP for the web player, but
            # "play X on spotify" must still reach play_on_app, which drives the desktop
            # player; every other _NOT_AN_APP member stays excluded.
            (app_key in STREAMING_APPS or app_key not in _NOT_AN_APP)
            and len(app.split()) <= 3
            and (action.casefold() != "open" or app_key in _OPEN_MEDIA_APPS)
        ):
            return call("play_on_app", query=query, app=app)

    theme_match = _CHANGE_THEME.fullmatch(s)
    if theme_match:
        return call("change_theme", name=next(g for g in theme_match.groups() if g).strip())

    radio_match = _RADIO_PLAY.fullmatch(s)
    if radio_match:
        return call("play_radio", name=radio.clean_request(radio_match.group(1) or ""))
    station_match = _PLAY_ANY.fullmatch(s)
    if station_match and radio.is_station(station_match.group(1)):
        return call("play_radio", name=radio.clean_request(station_match.group(1)))
    bare_radio = _RADIO_BARE.fullmatch(s)
    if bare_radio:
        wanted = radio.clean_request(s)
        if wanted and not any(w in _RADIO_BARE_STOP for w in wanted.split()):
            return call("play_radio", name=wanted)

    for pattern, tool in (
        (_PLAY_YT_MUSIC, "play_youtube"),
        (_PLAY_LATEST, "play_latest"),
        (_PLAY_YT_ON, "play_youtube"),
        (_PLAY_MUSIC_BY, "play_music"),
        (_PLAY_MUSIC_QUERY, "play_music"),
        (_PLAY_SOME_MUSIC, "play_music"),
        (_PLAY_GENRE_MUSIC, "play_music"),
        (_PLAY_SOMETHING_MOOD, "play_music"),
        (_PLAY_SOME_GENRE, "play_music"),
        (_LISTEN_TO, "play_music"),
        (_PUT_ON_SOME, "play_music"),
        (_PLAY_THE_SONG, "play_music"),
        (_PLAY_BY_ARTIST, "play_music"),
        (_PLAY_THE_VIDEO, "play_video"),
        (_PLAY_VIDEO_SUFFIX, "play_video"),
        (_WATCH_ANY, "play_video"),
        (_PLAY_YT, "play_music"),
        (_SEARCH_YT, "search_youtube"),
        (_FIND_YT, "search_youtube"),
        (_SEARCH_WEB, "web_search"),
        (_GOOGLE, "web_search"),
        (_LOOK_UP, "web_search"),
    ):
        match = pattern.fullmatch(s)
        if not match:
            continue
        if pattern is _PLAY_LATEST:
            return call(tool, channel=match.group(1))
        if pattern is _PLAY_SOME_MUSIC:
            query = "music"
        elif pattern in (_PLAY_MUSIC_BY, _PLAY_GENRE_MUSIC, _PLAY_SOMETHING_MOOD, _PLAY_SOME_GENRE, _PUT_ON_SOME):
            query = match.group(1) + " music"
        elif pattern is _PLAY_BY_ARTIST:
            query = match.group(1) + " " + match.group(2)
        else:
            query = match.group(1)
        return call(tool, query=query)

    if s.casefold() == "google":
        return call("web_search", query="google")

    if _UPDATE_SYSTEM.fullmatch(s):
        return call("update_system")

    install_match = _INSTALL_APP.fullmatch(s)
    if install_match:
        captured = (install_match.group(1) or install_match.group(2) or "").strip()
        if captured and not any(
            captured == skip or captured.startswith(skip) for skip in _INSTALL_SKIP
        ):
            return call("install_app", name=captured)

    uninstall_match = _UNINSTALL_APP.fullmatch(s)
    if uninstall_match:
        return call("uninstall_app", name=uninstall_match.group(1).strip())

    open_file_folder_match = _OPEN_FILE_FOLDER.fullmatch(s)
    if open_file_folder_match and folder_key(open_file_folder_match.group(2)) is not None:
        return call(
            "open_file",
            name=open_file_folder_match.group(1),
            folder=open_file_folder_match.group(2),
        )
    open_file_match = _OPEN_FILE.fullmatch(s)
    if open_file_match and not (
        open_file_match.group(1).casefold() == "manager"
        and s.casefold() in {"open the file manager", "open my file manager"}
    ):
        return call("open_file", name=open_file_match.group(1), folder="")

    spoken_url = _SPOKEN_URL.fullmatch(s)
    # Only for an address said as words ("open air ships dot com"); a typed one is left to the rules below.
    if spoken_url and (" " in spoken_url.group(1).strip() or re.search(r"\sdot\s", s, re.IGNORECASE)):
        if re.search(r"\sdot\s", s, re.IGNORECASE):
            # The user said "dot": the address is fully given, join it and open it ("open wikipedia dot org").
            site = re.sub(r"[^a-z0-9-]", "", spoken_url.group(1).casefold())
            if site:
                return call("open_url", url=f"{site}.{spoken_url.group(2).casefold()}")
        # vx20: an address whose words run together goes to open_site, which maps a spoken site to
        # the real domain ("rhye music com" -> rhymusic.com when it resolves or was just named).
        words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", spoken_url.group(1).casefold())
        if words:
            return call("open_site", name=" ".join(words) + " " + spoken_url.group(2).casefold())
    glued_url = _OPEN_GLUED_URL.fullmatch(s)
    # Whisper can glue "open" onto the address ("openspacedlinux.com"): still open + that address.
    if glued_url:
        return call("open_url", url=glued_url.group(1))
    url_match = _URL.fullmatch(s)
    if url_match and "." in url_match.group(1):
        return call("open_url", url=url_match.group(1))
    site_match = _SITE.fullmatch(s)
    if site_match and site_url(site_match.group(1)) is not None:
        return call("open_site", name=site_match.group(1))
    spaced_tld = _OPEN_TLD_WORD.fullmatch(s)
    if spaced_tld and not any(w in _OPEN_TLD_STOP for w in spaced_tld.group(1).casefold().split()):
        return call("open_site", name=spaced_tld.group(1).casefold().strip() + " " + spaced_tld.group(2).casefold())
    site_summary = _SUMMARIZE_SITE.fullmatch(s)
    if site_summary:
        names = ("site", "site2", "site3", "site4", "site5")
        site = next((g for g in (site_summary.group(n) for n in names) if g), "")
        return call("summarize_site", url=re.sub(r"\s+dot\s+", ".", site).strip())

    if _PLAY_PAUSE.fullmatch(s) and s.casefold() != "pause":
        # A bare "pause" is for Voxa herself (handled by the window); media needs to be named.
        action = "resume" if "resume" in s.casefold() else "pause"
        return call("media_control", action=action)
    if s.casefold() == "play":
        return call("press_key", key="play pause")
    if _STOP.fullmatch(s):
        return call("media_control", action="stop")
    if _SKIP_AHEAD.fullmatch(s):
        return call("media_control", action="forward")
    if _GO_BACK_30.fullmatch(s):
        return call("media_control", action="back")
    if _NEXT.fullmatch(s):
        return call("media_control", action="next")
    if _PREVIOUS.fullmatch(s):
        return call("media_control", action="previous")
    # crhy/voxa#192: the selected microphone's own level, before the speakers' volume
    # rules - the mic word keeps "set the volume to 50" with system_volume.
    if _MIC_LEVEL.fullmatch(s) or _MIC_CALIBRATE.fullmatch(s) or _MIC_INPUT_LEVEL.fullmatch(s):
        return call("mic_level", action="calibrate")
    if _MIC_LEVEL_UNDO.fullmatch(s):
        return call("mic_level", action="undo")
    if _VOLUME_UP.fullmatch(s):
        return call("system_volume", action="louder")
    if _VOLUME_DOWN.fullmatch(s):
        return call("system_volume", action="quieter")
    if _MUTE.fullmatch(s):
        return call("system_volume", action="unmute" if s.casefold().startswith("unmute") else "mute")
    if _SET_VOLUME.fullmatch(s):
        return call("system_volume", action="set", percent=_SET_VOLUME.fullmatch(s).group(1))
    if _MAX_VOLUME.fullmatch(s):
        return call("system_volume", action="set", percent="100")
    if _HALF_VOLUME.fullmatch(s):
        return call("system_volume", action="set", percent="50")
    if _GET_VOLUME.fullmatch(s):
        return call("system_volume", action="get")
    if _VOLUME_NUM.fullmatch(s):
        return call("system_volume", action="set", percent=_VOLUME_NUM.fullmatch(s).group(1))
    if _CUBE_SPIN.fullmatch(s):
        return call("compiz_control", action="spin")
    if _CUBE_SPIN_STOP.fullmatch(s):
        return call("compiz_control", action="spin_stop")
    if _CUBE_RIGHT.fullmatch(s):
        return call("compiz_control", action="cube_right")
    if _CUBE_LEFT.fullmatch(s):
        return call("compiz_control", action="cube_left")
    if _ZOOM_IN_MORE.fullmatch(s):
        return call("compiz_control", action="zoom_in_more")
    if _ZOOM_IN.fullmatch(s):
        return call("compiz_control", action="zoom_in")
    if re.fullmatch(r"zoom\s+(?:back\s+)?out(?:\s+more)?", s, re.IGNORECASE):
        return call("compiz_control", action="zoom_out")
    if re.fullmatch(r"(?:reset|stop|cancel)\s+(?:the\s+)?zoom|zoom\s+(?:all the way out|reset|off)|normal size", s, re.IGNORECASE):
        return call("compiz_control", action="zoom_reset")
    if re.fullmatch(r"what(?:'s| is)\s+the\s+volume(?:\s+(?:at|level))?|how loud is it|volume level", s, re.IGNORECASE):
        return call("system_volume", action="get")
    if _ZOOM_LEFT.fullmatch(s):
        return call("compiz_control", action="zoom_left")
    if _ZOOM_RIGHT.fullmatch(s):
        return call("compiz_control", action="zoom_right")
    if _COPY_THAT.fullmatch(s):
        return call("press_key", key="copy")
    key_match = _PRESS_KEY.fullmatch(s)
    if key_match:
        return call("press_key", key=key_match.group(1))
    if s.casefold() in _BARE_KEYS:
        return call("press_key", key=s.casefold())

    hidden_files_match = _HIDDEN_FILES.fullmatch(s)
    if hidden_files_match:
        verb = hidden_files_match.group(1).casefold()
        if verb in ("show", "check", "turn on"):
            return call("hidden_files", show="on")
        if verb in ("hide", "uncheck", "turn off"):
            return call("hidden_files", show="off")
        return call("hidden_files", show="toggle")

    home_on = _HOME_TURN_ON.fullmatch(s)
    home_off = _HOME_TURN_OFF.fullmatch(s)
    home_suffix = _HOME_TURN_SUFFIX.fullmatch(s)
    asked = plain_request(s) if home_on or home_off or home_suffix or any(rule.fullmatch(s) for rule in (_HOME_STATUS, _HOME_DIM, _HOME_SET)) else None
    if isinstance(asked, tuple):  # a part of the computer, not a lamp of that name (#241)
        return ToolCall(*asked)
    if asked is not None and (other := _route_command(asked)) is not None:
        return other
    if home_on or home_off or home_suffix:
        if home_on:
            name, state = home_on.group(1), "on"
        elif home_off:
            name, state = home_off.group(1), "off"
        else:
            name, state = home_suffix.group(1), home_suffix.group(2)
        if name.strip().casefold() not in _HOME_APP_NOUNS:
            return call("home_turn", name=name, state=state)
    dim_match = _HOME_DIM.fullmatch(s)
    if dim_match:
        return call("home_set", name=dim_match.group(1), value=dim_match.group(2))
    thermo_match = _HOME_THERMOSTAT.fullmatch(s)
    if thermo_match:
        return call("home_set", name="thermostat", value=thermo_match.group(1))
    set_match = _HOME_SET.fullmatch(s)
    if set_match:
        return call("home_set", name=set_match.group(1), value=set_match.group(2))
    scene_match = _HOME_SCENE.fullmatch(s)
    if scene_match:
        return call("home_scene", name=scene_match.group(1))
    status_match = _HOME_STATUS.fullmatch(s)
    if status_match:
        return call("home_status", name=status_match.group(1))
    if _HOME_DEVICES.fullmatch(s):
        return call("home_devices")
    cover_match = _HOME_COVER.fullmatch(s)
    if cover_match:
        name = cover_match.group(2).strip()
        words = name.split()
        if words and words[-1] in _HOME_COVER_NOUNS:
            return call("home_cover", name=name, action=cover_match.group(1).casefold())
    lock_match = _HOME_LOCK.fullmatch(s)
    if lock_match:
        name = lock_match.group("name").strip()
        words = name.split()
        if words and words[-1] in _HOME_LOCK_NOUNS:
            return call("home_lock", name=name, action=lock_match.group("action").casefold())
    toggle_match = _HOME_TOGGLE.fullmatch(s)
    if toggle_match:
        return call("home_toggle", name=toggle_match.group(1).strip())
    colour_match = _HOME_COLOUR.fullmatch(s)
    if colour_match:
        name, colour = colour_match.group(1).strip(), colour_match.group(2).strip()
        if name.casefold() not in _HOME_COLOUR_STOPS and colour_payload(colour):
            return call("home_colour", name=name, colour=colour)

    if _CLOSE_YOURSELF.fullmatch(s) or _CLOSE_YOURSELF.fullmatch(_prepare(text)):
        return call("close_yourself")
    if _CLOSE_WINDOW.fullmatch(s):
        return call("close_window")
    if _LOCK_SCREEN.fullmatch(s):
        return call("lock_screen")
    close_file_match = _CLOSE_FILE.fullmatch(s)
    if close_file_match:
        return call("file_dialog", action="close")
    close_match = _CLOSE_APP.fullmatch(s)
    if close_match and plain_request(s) == ("stop_tv", {}):  # not a program of that name (#249)
        return call("stop_tv")
    if close_match:
        return call("close_app", name=close_match.group(1))
    if is_default_voice_name(s):
        # vfix6: "go back to my original voice" is not a character name.
        return call("change_character", name="original voice")
    switch_match = _SWITCH_TO.fullmatch(s)
    if switch_match:
        name = switch_match.group(1) or switch_match.group(2)
        character = find_character(name)
        if character is not None:
            return call("change_character", name=character)
        if site_url(name) is not None and "." not in name:
            return call("open_site", name=name.casefold())
        return call("switch_to", name=name)
    character_match = _CHARACTER_CHANGE.fullmatch(s)
    if character_match:
        character = find_character(character_match.group(1))
        if character is not None:
            return call("change_character", name=character)
    if _LIST_CHARACTERS.fullmatch(s):
        return call("list_characters")
    if _MINIMIZE_ALL.fullmatch(s):
        return call("minimize_all")
    if _RESTORE_ALL.fullmatch(s):
        return call("restore_all")
    if _MINIMIZE_ACTIVE.fullmatch(s):
        return call("minimize_app", name="")
    if _MINIMIZE_SELF.fullmatch(s):
        return call("minimize_self")
    if _MAXIMIZE_SELF.fullmatch(s):
        return call("maximize_self")
    minimize_match = _MINIMIZE_APP.fullmatch(s)
    if minimize_match:
        return call("minimize_app", name=minimize_match.group(1))
    if _MAXIMIZE_ACTIVE.fullmatch(s):
        return call("maximize_app", name="")
    maximize_match = _MAXIMIZE_APP.fullmatch(s)
    if maximize_match:
        return call("maximize_app", name=maximize_match.group(1) or maximize_match.group(2))
    if _UNDO_FILE.fullmatch(s):
        if s.lower() == "undo that":
            return call("undo_file_action", otherwise="key")
        return call("undo_file_action")
    if _RESTORE_ACTIVE.fullmatch(s):
        return call("restore_app", name="")
    restore_match = _RESTORE_APP.fullmatch(s)
    if restore_match:
        return call("restore_app", name=restore_match.group(1))

    copy_match = _COPY_FILE.fullmatch(s)
    if copy_match and folder_key(copy_match.group(2)) is not None and folder_key(copy_match.group(3)) is not None:
        return call(
            "copy_file",
            name=copy_match.group(1),
            source=copy_match.group(2),
            destination=copy_match.group(3),
        )
    move_match = _MOVE_FILE.fullmatch(s)
    if move_match and folder_key(move_match.group(2)) is not None and folder_key(move_match.group(3)) is not None:
        return call(
            "move_file",
            name=move_match.group(1),
            source=move_match.group(2),
            destination=move_match.group(3),
        )
    trash_match = _TRASH_FILE.fullmatch(s)
    if trash_match and folder_key(trash_match.group(2)) is not None:
        return call("trash_file", name=trash_match.group(1), folder=trash_match.group(2))
    if _EMPTY_TRASH.fullmatch(s):
        return call("empty_trash")
    contents_match = _FILE_CONTENTS.fullmatch(s)
    if contents_match:
        words = next((group for group in contents_match.groups()[1:] if group), "")
        return call("search_file_contents", text=words, folder=contents_match.group(1) or "documents")
    large_match = _LARGE_FILES.fullmatch(s)
    if large_match:
        return call("find_large_files", amount=large_match.group(1), unit=large_match.group(2))
    find_match = _FIND_FILE.fullmatch(s)
    if find_match:
        return call("find_file", name=find_match.group(1))
    open_folder_match = _OPEN_FOLDER.fullmatch(s)
    if open_folder_match and folder_key(open_folder_match.group(1)) is not None:
        return call("open_folder", folder=open_folder_match.group(1))
    rename_match = _RENAME_FILE.fullmatch(s)
    if rename_match and folder_key(rename_match.group(2)) is not None:
        return call(
            "rename_file",
            name=rename_match.group(1),
            folder=rename_match.group(2),
            new_name=rename_match.group(3),
        )
    make_folder_match = _MAKE_FOLDER.fullmatch(s)
    if make_folder_match and folder_key(make_folder_match.group(2)) is not None:
        return call("make_folder", name=make_folder_match.group(1), folder=make_folder_match.group(2))

    # Spoken bulk clean-up (#56, f660) is checked before the text clean-up block
    # below: inbox/newsletters/mail are mailbox nouns, so "clean up my inbox"
    # reaches mail_clean while "clean up my email" stays with cleanup_text.
    if _MAIL_CLEAN.fullmatch(s):
        return call("mail_clean")

    if _CLEANUP_DOCUMENT.fullmatch(s):
        return call("cleanup_text", scope="document")
    if (
        _CLEANUP_TEXT.fullmatch(s)
        or _FIX_TEXT.fullmatch(s)
        or _PROOFREAD.fullmatch(s)
        or _EDIT_CLARITY.fullmatch(s)
        or _CLEANUP_SELECTION.fullmatch(s)
        or _FIX_SELECTION.fullmatch(s)
        or _CLEAN_IT_UP.fullmatch(s)
    ):
        return call("cleanup_text")

    if _READ_SELECTION.fullmatch(s):
        return call("read_selection")
    if _SUMMARIZE_SELECTION.fullmatch(s):
        return call("summarize_selection")

    type_match = _TYPE.fullmatch(s)
    if type_match and not _DOCUMENT.match(type_match.group(1)):
        return call("type_text", text=type_match.group(1))
    if _SEND.fullmatch(s):
        return call("send_gmail")

    save_match = _SAVE_FILE.fullmatch(s)
    if save_match:
        name = save_match.group(1) or save_match.group(2) or ""
        if name:
            return call("file_dialog", action="save", name=name)
        return call("file_dialog", action="save")
    load_match = _LOAD_FILE.fullmatch(s)
    if load_match:
        return call("file_dialog", action="load")
    new_match = _NEW_DOC.fullmatch(s)
    if new_match:
        return call("file_dialog", action="new")
    if _NEW_TAB.fullmatch(s):
        return call("press_key", key="new tab")
    flight_match = _FLIGHT_STATUS.fullmatch(s)
    if flight_match:
        return call("flight_status", flight=flight_match.group("flight") or flight_match.group("flight2"))
    package_match = _TRACK_PACKAGE.fullmatch(s)
    if package_match:
        return call("track_package", tracking=package_match.group("tracking") or package_match.group("tracking2"))
    order_text_match = _TRACK_ORDER.fullmatch(s)
    if order_text_match:
        return call("track_order", text=order_text_match.group("text"))
    price_match = _COMPARE_PRICES.fullmatch(s)
    if price_match:
        return call("compare_prices",
                    item=price_match.group("item") or price_match.group("item2") or price_match.group("item3"))
    company_match = _LOOK_UP_COMPANY.fullmatch(s)
    if company_match:
        return call("look_up", name=company_match.group("name"), kind="company")
    wiki_match = _LOOK_UP_WIKI.fullmatch(s)
    if wiki_match:
        return call("look_up", name=wiki_match.group("name"), kind="person")
    person_match = _LOOK_UP_PERSON.fullmatch(s)
    if person_match and lookups.person_words_ok(person_match.group("name")):
        return call("look_up", name=person_match.group("name"), kind="person")
    fact_match = _FACT_CHECK.fullmatch(s)
    if fact_match:
        return call("fact_check",
                    claim=fact_match.group("claim") or fact_match.group("claim2") or fact_match.group("claim3"))
    app_match = _OPEN_APP.fullmatch(s)
    if app_match:
        name = clean_spoken_app_name(app_match.group(1))
        # A question about the assistant is never open_app, and open_app needs a name
        # that could be an app at all; the tool still checks the real menu.
        if not _QUESTION_OPEN.match(text) and plausible_app_name(name):
            return call("open_app", name=name)
    return None


def read_ahead() -> None:
    """Compile every rule while nobody waits: the first sentence took 150 ms on the window's thread, the next one 4 (#226)."""
    route_spoken("hello there how was your day")


def route_spoken(text: str) -> tuple[ToolCall | None, str]:
    """route(), forgiving of someone else talking in the room.

    The microphone sometimes delivers the request together with a sentence that was not meant for
    Voxa ("Add pay the rent to my to-do list. Dude, it's bothering you."). When the whole text is
    not a command but exactly one of its sentences is, that sentence is the request. Returns the
    call and the words it was made from.
    """
    call = route(text)
    if call is not None:
        return call, text
    parts = [part.strip(" ,") for part in re.split(r"(?<=[.!?])\s+|\s+,\s+", text) if len(part.split()) >= 2]
    if len(parts) < 2:
        return None, text
    found = [(route(part), part) for part in parts]
    found = [(call, part) for call, part in found if call is not None]
    return found[0] if len(found) == 1 else (None, text)
