"""Language requests: "can I get that in German" -> German, with a voice that speaks it.

Pure module: no GTK, no state. It answers two questions about a sentence —
which language (if any) the sentence asks the answer to be in, and whether
nothing but that request remains.
"""

from __future__ import annotations

import re

# name -> (locale, female voice, male voice). Kokoro speaks the "local:" ones
# (voxa/kokorovoice.py); eSpeak NG, a plainer voice, the four Kokoro cannot pronounce.
LANGUAGES: dict[str, tuple[str, str, str]] = {
    "English": ("en-US", "local:grace", "local:jack"),
    "Spanish": ("es-MX", "local:spanish-female", "local:spanish-male"),
    "French": ("fr-FR", "local:french-female", "local:french-male"),
    "German": ("de-DE", "local:german-female", "local:german-male"),
    "Italian": ("it-IT", "local:italian-female", "local:italian-male"),
    "Portuguese": ("pt-BR", "local:portuguese-female", "local:portuguese-male"),
    "Japanese": ("ja-JP", "espeak:ja+f3", "espeak:ja"),
    "Korean": ("ko-KR", "espeak:ko+f3", "espeak:ko"),
    "Chinese": ("zh-CN", "espeak:cmn+f3", "espeak:cmn"),
    "Arabic": ("ar-SA", "espeak:ar+f3", "espeak:ar"),
    "Hindi": ("hi-IN", "local:hindi-female", "local:hindi-male"),
    "Russian": ("ru-RU", "local:russian-female", "local:russian-male"),
}

# Words a sentence may use to name the language, lowercase, accents included.
ALIASES: dict[str, tuple[str, ...]] = {
    "English": ("english",),
    "Spanish": ("spanish", "español"),
    "French": ("french", "français"),
    "German": ("german", "deutsch"),
    "Italian": ("italian", "italiano"),
    "Portuguese": ("portuguese", "português"),
    "Japanese": ("japanese",),
    "Korean": ("korean",),
    "Chinese": ("chinese",),
    "Arabic": ("arabic",),
    "Hindi": ("hindi",),
    "Russian": ("russian",),
}

# Prepositions and verbs that turn a bare language name into a request for it.
# A bare name alone ("tell me about German shepherds") is never a request.
_TRIGGERS = (
    r"in\s+{alias}",
    r"into\s+{alias}",
    r"(?:speak|speaks|speaking)\s+{alias}",
    r"back\s+to\s+{alias}",
    r"auf\s+{alias}",
    r"en\s+{alias}",
    r"translate\s+to\s+{alias}",
)

# Words that carry no content: a sentence made only of these plus the language
# name is nothing but a language request ("can I get that in German").
_FILLERS = frozenset(
    """
    can i get that it this please the a answer say says speak speaking in into
    back to auf en could you would will for me now just only translate respond
    reply switch change turn mode language talk use keep stay always again do
    """.split()
)


def language_name(spoken: str) -> str | None:
    """The language NAME Voxa has a voice for, from how it was said ("japanese", "Spanish."); None when she has none."""
    wanted = "".join(ch for ch in (spoken or "").casefold() if ch.isalpha() or ch == " ").strip()
    for name, aliases in ALIASES.items():
        if wanted == name.lower() or wanted in {a.lower() for a in aliases}:
            return name
    return None


def _ends_the_request(text: str, end: int) -> bool:
    """True when the language word ending at ``end`` finishes a request, not a noun phrase.

    vx12 (rhY 2026-12-04, "she also switched voices suddenly"): "answer in German" and
    "in English please" ask for a language; "the films in German cinemas" describes
    CINEMAS, and switching her voice for it is the switch the user never asked for.
    Only end of sentence, punctuation and filler words follow a real request.
    """
    rest = text[end:].lstrip(" ,;:.!?")
    if not rest:
        return True
    word = re.match(r"[a-z']+", rest)
    return word is None or word.group(0) in _FILLERS


def requested_language(text: str) -> str | None:
    """The language NAME the sentence asks for, or None.

    A language word used as an adjective ("in German cinemas") is never a request:
    her voice only switches when the sentence asks for the language itself.
    """
    lowered = text.lower()
    for name, aliases in ALIASES.items():
        for alias in aliases:
            for pattern in _TRIGGERS:
                for match in re.finditer(pattern.format(alias=alias), lowered):
                    if _ends_the_request(lowered, match.end()):
                        return name
    return None


def is_only_a_language_request(text: str) -> bool:
    """True when nothing but the language request remains in the sentence."""
    name = requested_language(text)
    if name is None:
        return False
    aliases = set(ALIASES[name])
    for token in re.findall(r"[^\W\d_]+", text.lower(), re.UNICODE):
        if token not in aliases and token not in _FILLERS:
            return False
    return True


def language_voice(language: str | None, own: str, character_id: str | None) -> str:
    """The voice that speaks the reply language in the character's gender, or ""
    when it is the user's own language (avatar lookup stays lazy: no GTK here)."""
    from .ui.avatars import get_avatar

    if not language or language not in LANGUAGES or language == own:
        return ""
    _, female, male = LANGUAGES[language]
    return female if getattr(get_avatar(character_id), "gender", "Other") == "Female" else male


def note_reply_language(speaking_with: str, language: str | None, own: str,
                        character_id: str | None) -> None:
    """vx12: log the voice switch a user-requested reply language causes (barge.log)."""
    from .speech import log_voice_switch

    target = language_voice(language, own, character_id)
    if target:
        log_voice_switch("reply language requested", speaking_with, target)
