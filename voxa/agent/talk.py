"""Ordinary talk that only begins like a command (#235): "Open minds are rare", "Look, I'm not angry", "Watch out".

Such a sentence opened an app, played a video or stored a "fact". It belongs to the conversation, so no rule may take it.
"""

from __future__ import annotations

import re

# A verb that runs a program, followed later by "is" or "was": the first word was not an order.
# "Open the file that is on my desktop" keeps its order: a "that" stands in between.
_STATEMENT = (
    r"(?:open|launch|start|run|close|quit|exit|kill|mute|turn|press|check|save|focus)(?:ing)? "
    r"(?:(?!(?:that|which|what|who|where|when|if|whether|and|then|because|while|the|my|this)\b)\S+ ){1,5}?(?:is|are|was|were|cannot|can't)\b.*"
)
# "Look, I'm not angry" / "Stop, you're making me laugh" / "Look at that, it's snowing"
_REMARK = (
    r"(?:look(?: at (?:that|this|him|her|them))?|check|go on|go ahead|say), ?"
    r"(?:i|you|it|he|she|we|they|that|there|this|what|how|do|did|are|is)\b.*"
    # The comma is gone once the words are cleaned up. "Stop, it's too loud" stays a request.
    r"|(?:look(?: at (?:that|this))?|go ahead),? (?:i'm|you're|it's|he's|she's|we're|they're|that's|there's|i) .*"
    r"|stop,? (?:you're|i'm|you are|i am) .*"
)
# "Write what you know, they say."
_QUOTE = r".+, (?:he|she|they|people|you|we|i|my \w+) (?:say|says|said|told me)"
_SET_PHRASES = (
    r"go on|go ahead|keep going|say something(?: \w+){0,3}|bring it on|watch out|watch (?:your|my|his|her) (?:mouth|back|step|tone|language)|check ?mate"
    r"|close enough|show off|move over|press on|turn around|set in stone|play dumb|read my lips|save your breath|save the (?:planet|world|whales)"
    r"|run for (?:your|our|my) (?:life|lives)|open up(?: to (?:me|him|her|them|people|others))?|open your (?:heart|mind|eyes)"
    r"|search your (?:heart|soul|feelings)|put yourself in .+ shoes|start with the basics|show me some (?:respect|love)"
    r"|turn that frown upside down|stop me if .+|find something (?:you|that you) (?:love|like|enjoy)\b.*"
    r"|(?:play|exercise|sleep) is (?:important|good|healthy|fun)\b.*|type (?:one|two|1|2) diabet\w+\b.*"
)
_TALK = re.compile(rf"(?:(?:oh|well|hey|so|and|but|please|just),? )*(?:{_SET_PHRASES}|{_REMARK}|{_QUOTE}|{_STATEMENT})", re.IGNORECASE)


def is_talk(text: str) -> bool:
    """True when the whole sentence is plainly part of a conversation, whatever its first word is."""
    return _TALK.fullmatch(" ".join(text.replace("\u2019", "'").split()).strip(" .!?\u2026")) is not None
