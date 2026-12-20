"""Web search for questions a local model cannot answer from its own memory.

No endpoint needs an account or API key. Only the question text leaves the
machine, and only when the question looks like it needs current information
(or the user explicitly asks to search).

DuckDuckGo answers a POST with the browser user agent (its anomaly challenge
catches the plain "Voxa" UA and every GET), lite.duckduckgo is blocked, Brave
rate limits (429) and Mojeek/Startpage serve captchas, so search is a cascade
of backends tried in order until one returns results: DuckDuckGo html,
DuckDuckGo lite, Brave, Bing, then Wikipedia REST. A blocked or challenge page
is a failure that moves to the next backend, never a silent "found nothing";
only a clean page with zero results means "found nothing".

Question types the engines answer badly get a direct answer instead: weather
from wttr.in, crypto prices from CoinGecko, time/date from the local clock.
Cascade results are kept only when the title and snippet contain the
question's key words, so a wrong page (Wikipedia "Linux" for "Spaced Linux")
is rejected instead of spoken.
"""

from __future__ import annotations

import base64
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date

SEARCH_URL = "https://html.duckduckgo.com/html/"
# The html/ endpoint answers these POSTs with a 202 anti-bot "anomaly" page (no results) on
# this machine (rhY, issue #130). The lite/ endpoint answers with real results and needs no JS;
# the cascade below takes it as soon as html/ shows a challenge or a non-200 status (_fetch).
LITE_URL = "https://lite.duckduckgo.com/lite/"
BRAVE_URL = "https://search.brave.com/search"
BING_URL = "https://www.bing.com/search"
WIKI_SEARCH_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
API_UA = "Voxa/1.0 (https://github.com/crhy/voxa) web search"
TIMEOUT_SECONDS = 10
MAX_RESULTS = 5
MAX_QUERY_WORDS = 12
TOTAL_BUDGET_SECONDS = 4.0
PER_BACKEND_SECONDS = 1.5
CIRCUIT_OPEN_SECONDS = 300.0
WIKI_SUMMARY_PAGES = 3

# DuckDuckGo anomaly challenge, Brave "too many", and similar block pages.
# DuckDuckGo/Startpage anti-bot mints (anomaly.js, Anubis), Brave "too many", captchas.
_BLOCKED = re.compile(
    r"anomaly\.js|anomaly-modal|challenge-form|anubis|captcha|too many|unusual (?:traffic|from)|"
    r"blocked|error 429|status 429",
    re.IGNORECASE,
)

WTTR_URL = "https://wttr.in/"
COINGECKO_PRICE_URL = "https://api.coingecko.com/api/v3/simple/price"
DIRECT_TIMEOUT_SECONDS = 2.5

_WEATHER = re.compile(r"\b(weather|forecast|temperature|how (?:hot|cold|warm)|raining|snowing)\b", re.IGNORECASE)
_CITY = re.compile(
    r"\b(?:weather|forecast|temperature)\s*(?:for|today|tomorrow)?\s*(?:in|for|around|near)\s+"
    r"([A-Z][a-z]+(?:[ -][A-Z][a-z]+)*)",
)
_WEATHER_CITY = re.compile(r"\bin\s+([A-Z][a-z]+(?:[ -][A-Z][a-z]+)*)")
_COINS = {
    "bitcoin": "bitcoin", "btc": "bitcoin", "ethereum": "ethereum", "eth": "ethereum",
    "dogecoin": "dogecoin", "doge": "dogecoin", "litecoin": "litecoin", "cardano": "cardano",
    "solana": "solana", "ripple": "ripple", "xrp": "ripple", "tether": "tether",
    "tron": "tron", "polkadot": "polkadot", "avalanche": "avalanche", "chainlink": "chainlink",
    "shiba": "shiba-inu", "monero": "monero",
}
_CLOCK = re.compile(
    r"\b(?:what(?:'?s| is)?|current|today'?s|tell me)\b[^?.]*\b(time|date|day)\b"
    r"|\b(time|date)\b[^?.]*\b(right now|is it|today)\b",
    re.IGNORECASE,
)


class SearchFailure(RuntimeError):
    """One backend failed: blocked, challenge, rate limited, or unreachable."""

# Backends that hang (timed-out connections) are skipped for CIRCUIT_OPEN_SECONDS
# so they cannot eat the whole budget on every search.
_circuit_open: dict[str, float] = {}


class AllBackendsFailed(RuntimeError):
    """Every backend failed, so the search itself failed (not "found nothing")."""

_EXPLICIT = re.compile(
    r"^\s*(?:please\s+)?(?:search|google|look\s+up|look\s+online|find\s+online)"
    r"(?:\s+(?:the\s+web|the\s+internet|online|for|up))*\s*(?P<query>.*)$",
    re.IGNORECASE,
)
_FRESHNESS = re.compile(
    r"\b(latest|news|today|tonight|tomorrow|yesterday|current(?:ly)?|right now|now|"
    r"this (?:week|month|year|weekend)|weather|forecast|score|scores|standings|"
    r"price of|prices?|stock|who won|release date|releases?|version|schedule|"
    r"election|record|records|championship|sports?|202[4-9]|203\d)\b",
    re.IGNORECASE,
)
_ABOUT = re.compile(
    r"\b(tell\s+me\s+about|what\s+do\s+you\s+know\s+about|(?:everything|all)\s+you\s+know\s+about|"
    r"who\s+(?:is|was|are)|"
    r"what\s+(?:is|was|are)|what's|who's|describe|explain|"
    r"give\s+me\s+(?:some\s+)?(?:info(?:rmation)?|details?|background)\s+(?:on|about)|"
    r"have\s+you\s+heard\s+of|do\s+you\s+know|look\s+up|info\s+on|history\s+of|"
    r"when\s+(?:did|was|is)|where\s+(?:is|was|are)|how\s+(?:many|much|old|tall|far)|which)\b",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"^\s*(?:what|who|how|where|when|which|why|when|is|are|was|were|do|does|did|"
    r"can|could|will|would|should|will|tell|explain|describe|give)\b",
    re.IGNORECASE,
)
_TELL_EXPLAIN = re.compile(r"\b(tell\s+me|explain|describe)\b", re.IGNORECASE)
_SMALL_TALK = re.compile(
    r"^\s*(?:hi|hello|hey|yo|hiya|howdy|good\s+(?:morning|afternoon|evening|day|night)|"
    r"how\s+are\s+you|how\s'?s\s+it\s+going|how\s+do\s+you\s+do|nice|nice\s+one|"
    r"cool|ok(?:ay)?|sure|yes|no|nope|thanks?|thank\s+you|cheers|bye|goodbye|"
    r"see\s+you|later|sorry|pardon|excuse\s+me|who\s+are\s+you|what\s+can\s+you\s+do|"
    r"what'?s\s+your\s+name|who\s'?s\s+voxa|voxa)[\s.!?,]*$",
    re.IGNORECASE,
)
_CREATIVE = re.compile(
    r"\b(write|compose|make|generate|draw|invent)\b.*\b(poem|story|joke|song|haiku|essay|"
    r"limerick|fable|tale)\b|\btell\s+me\s+a\s+(?:joke|story|poem|tale)\b",
    re.IGNORECASE,
)
_VOX_ABOUT = re.compile(
    r"^\s*(?:what\s+can\s+(?:you|i)\s+do|what\s+(?:can|should)\s+i\s+(?:say|ask)|"
    r"who\s+(?:are|is)\s+(?:you|voxa)|what'?s\s+your\s+name|"
    r"what\s+(?:is|are)\s+voxa|what\s+are\s+voxa'?s)\b[\s\S]*$",
    re.IGNORECASE,
)
_PRONOUN = re.compile(
    r"\b(they|them|their|he|she|it|his|her|its|that|those)\b",
    re.IGNORECASE,
)
_LEAD = re.compile(
    r"^\s*(?:please\s+|voxa[,.\s]+|hey\s+|ok(?:ay)?[,.\s]+|can\s+you\s+|could\s+you\s+|"
    r"would\s+you\s+|will\s+you\s+|tell\s+me\s+about\s+|tell\s+me\s+|explain\s+|describe\s+|"
    r"look\s+up\s+|search\s+for\s+|find\s+|how\s+(?:many|much|long|old|far|tall)\s+)+",
    re.IGNORECASE,
)
# vb07 (#116): a measurement question searches well with its measurement words kept -
# stripping "how far" from "how far is the Moon from Earth" leaves a worse query.
_MEASUREMENT = re.compile(
    r"^\s*how\s+(?:far|long|old|tall|deep|high|wide|big)\b",  # not much/many: counts keep the old stripping
    re.IGNORECASE,
)
_MATH_WORDS = {
    "plus", "minus", "times", "multiply", "multiplied", "divide", "divided", "over",
    "by", "squared", "cubed", "percent", "modulo", "mod", "equals", "equal", "to",
    "the", "of", "is", "are", "what", "add", "subtract", "total", "sum", "double",
    "half", "x",
}
COMMON_WORDS = frozenset(
    """
    a about above across after again against all almost alone already also always
    and any anything around as at away back be because been before begin behind being
    below best better big bigger both bottom buy can cannot cant could day days deal
    did do does doing done down each early enough every everyone first five four free
    full get getting got great half hand happen happy has have head hear hearing heard
    hello help here high him his hold home house how however i if in inside into is
    it its itself just keep kept kind know known knows large last late least left less
    let like likely line little long look looking made make making man many may mean
    means might more most move moved much must name near next no not nothing now off
    old on once one only other our out over own part people person place possible put
    quite rather real right run same say saying says second see seen she should side
    simple since small so some something soon still such sure system take taken tell
    tells than that the their them there these they thing things think this those three
    through time to told too top toward two under until up upon us use used very voice
    wait want wanted was watch water way ways well went were what when where whether
    which while who whom whose why will with within without work working world year
    yes you your
    bubble sort
    """.split()
)


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str


# A small brain that does not know answers with an offer instead of an answer:
# "I can search for it if you tell me where to look." The reply path then searches
# itself and answers, instead of asking the user back (vb07, crhy/voxa#116).
_OFFER_TO_SEARCH = re.compile(
    r"(?:"
    r"\bi (?:can|could|will|'ll|am able to)\b[^.!?\n]{0,48}?"
    r"\b(?:search(?:es|ing)?\b(?: for(?: it)?)?|look(?:s|ed|ing)?\s+(?:it\s+up|up\b|for))\b"
    r"|\bsearch for it if you\b"
    r"|\bif you want\b[^.?!]{0,24}\b(?:search|look it up)\b"
    r"|\btell me where (?:i should|to) (?:look|search)\b"
    r"|\bwhere (?:you(?:'d| would)|i) (?:to )?look\b"
    r")",
    re.IGNORECASE,
)


def offer_to_search(reply: str) -> bool:
    """True when the model's reply is an offer to search rather than an answer."""
    return bool(_OFFER_TO_SEARCH.search(reply))


def forced_query(prompt: str) -> str | None:
    """A query for a question the reply path decided must be looked up (needs_lookup),
    even when auto mode would not have searched for it."""
    text = prompt.strip()
    if not text or _SMALL_TALK.match(text) or _CREATIVE.search(text) or _VOX_ABOUT.search(text):
        return None
    return _clean_query(text)


def _clean_query(text: str) -> str:
    """Prompt with leading request words removed, punctuation trimmed, 12 words max."""
    cleaned = text.strip()
    while True:
        stripped = _LEAD.sub("", cleaned)
        if stripped == cleaned or not stripped:
            break
        cleaned = stripped
    cleaned = re.sub(r"^[\s?!.:,;\"'\u201c\u201d]+|[\s?!.:,;\"'\u201c\u201d]+$", "", cleaned)
    words = cleaned.split()
    return " ".join(words[:MAX_QUERY_WORDS])


def _strip_punctuation(text: str) -> str:
    """Text with leading/trailing punctuation removed, 12 words max, lead words kept."""
    cleaned = re.sub(r"^[\s?!.:,;\"'\u201c\u201d]+|[\s?!.:,;\"'\u201c\u201d]+$", "", text.strip())
    words = cleaned.split()
    return " ".join(words[:MAX_QUERY_WORDS])


def _has_entity(fragment: str) -> bool:
    """A likely named entity: a capitalised word, a number, or two uncommon words."""
    if re.search(r"\b\d[\d,.]*\b", fragment):
        return True
    words = re.findall(r"[A-Za-z][\w'-]*", fragment)
    run = 0
    for word in words:
        if len(word) > 1 and word[0].isupper():
            return True
        if word.lower() in COMMON_WORDS:
            run = 0
        else:
            run += 1
            if run >= 2:
                return True
    return False


def _is_math(query: str) -> bool:
    tokens = re.findall(r"[\w'.%]+", query)
    return bool(tokens) and all(token.isdigit() or token.lower() in _MATH_WORDS for token in tokens)


# A current office holder (vb07, #116): asking the engine the whole question reads as
# an encyclopedia article about the office; the office words plus "current" answer it.
_OFFICE_QUERY = re.compile(
    r"^\s*who\s+(?:is|was|are|'s)\s+(?:the\s+|a\s+|an\s+)?(.{0,60}?)\s*$",
    re.IGNORECASE,
)
_OFFICE_WORDS = re.compile(
    r"\b(prime minister|president|pm|mayor|governor|chancellor|minister|chair(?:man|woman)"
    r"|ceo|coach|king|queen|senator|speaker)\b",
    re.IGNORECASE,
)


# A comparison of named options is an opinion the brain answers itself, not a
# lookup: "which is better for speed, Rust or C" searched the bare word Rust
# and the answer arrived as the Rust Belt (#116 vb07).
_COMPARISON = re.compile(
    r"^\s*(?:which|who|what|is|are|do|does)\b[^?.]{0,40}?\b(?:better|worse|faster|slower|"
    r"cheaper|stronger|older|newer|harder|easier)\b",
    re.IGNORECASE,
)


def _office_query(text: str) -> str | None:
    """'<office words> current office holder' for a who-is-the-office question, else None."""
    asked = _OFFICE_QUERY.match(text)
    if not asked:
        return None
    office = asked.group(1).strip(" ?.!")
    return f"{office} current office holder" if _OFFICE_WORDS.search(office) else None


# Making/creating: a question that asks you to make something (a plan, a draft, a
# list) is not a lookup, even when it says "this week" or "today" (#116 vb06 routed
# the big brain's creation tasks; a freshness word must not turn one into a search).
_CREATION = re.compile(
    r"(?:"
    r"\b(?:make|makes|making|created?)\b.{0,30}\bplan\b"
    r"|\bplan\b.{0,40}\b(?:trip|holiday|vacation|week|weekend|routine|itinerary|month|day)\b"
    r"|\b(?:give|give me|give us|write|draft|compose|jot)\b.{0,40}"
    r"\b(?:plan|routine|itinerary|workout)\b"
    r")",
    re.IGNORECASE,
)


def search_query_for(prompt: str, mode: str = "auto", previous_query: str | None = None) -> str | None:
    """The query to search for, or None when the question needs no web lookup."""
    text = prompt.strip()
    if not text or mode == "never":
        return None
    if mode == "always":
        if text.endswith("?") or _QUESTION_START.match(text) or _TELL_EXPLAIN.search(text):
            return _clean_query(text)
        return None
    if _SMALL_TALK.match(text) or _CREATIVE.search(text) or _VOX_ABOUT.search(text):
        return None
    explicit = _EXPLICIT.match(text)
    if explicit:
        return explicit.group("query").strip(" ?.") or text
    office = _office_query(text)
    if office:
        return office
    if _CREATION.search(text):
        return None
    if not _FRESHNESS.search(text) and _COMPARISON.search(text):
        return None
    if _FRESHNESS.search(text):
        return _clean_query(text)
    about = _ABOUT.search(text)
    if about and _has_entity(text[about.end():]) and not _is_math(_clean_query(text)):
        # vb07: a measurement question keeps its measurement words - "how far is the
        # Moon from Earth" is the words that search well, the stripped form is not.
        if _MEASUREMENT.match(text):
            return _strip_punctuation(text)
        return _clean_query(text)
    if previous_query and len(text.split()) <= 9 and _PRONOUN.search(text):
        return _clean_query(f"{previous_query} {text}")
    return None


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


# Wikipedia search/summary text carries footnote markers ("[b]", "[12]",
# "[citation needed]", "[note 1]") that the small brain copies into its answer
# (#188): they must never reach the prompt or the spoken text.
_FOOTNOTE_MARKER = re.compile(
    r"\s*\[(?:[a-z]{1,3}|\d{1,3}|citation needed|better source needed|note \d{1,2}|update|when)\]"
)


def strip_footnote_markers(text: str) -> str:
    """Text without Wikipedia footnote markers like [a], [12] and [citation needed]."""
    return _FOOTNOTE_MARKER.sub("", text)


def _real_url(href: str) -> str:
    href = html.unescape(href)
    parsed = urllib.parse.urlparse(href)
    target = urllib.parse.parse_qs(parsed.query).get("uddg")
    return target[0] if target else href


def parse_results(page: str) -> list[SearchResult]:
    results: list[SearchResult] = []
    links = list(re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.S))
    for index, link in enumerate(links):
        end = links[index + 1].start() if index + 1 < len(links) else len(page)
        snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', page[link.end() : end], re.S)
        results.append(
            SearchResult(_clean(link.group(2)), _real_url(link.group(1)), _clean(snippet.group(1)) if snippet else "")
        )
        if len(results) >= MAX_RESULTS:
            break
    return results


_LITE_LINK = re.compile(
    r"<a\b(?P<attrs>[^>]*class=[\"']result-link[\"'][^>]*)>(?P<title>.*?)</a>", re.S
)
_LITE_HREF = re.compile(r"href=[\"'](?P<href>[^\"']*)[\"']")
_LITE_SNIPPET = re.compile(
    r"<td\b[^>]*class=[\"']result-snippet[\"'][^>]*>(?P<snap>.*?)</td>", re.S
)


def parse_lite_results(page: str) -> list[SearchResult]:
    """Parse lite.duckduckgo.com/lite/?q= HTML: 'result-link' anchors and 'result-snippet' cells."""
    results: list[SearchResult] = []
    for link in _LITE_LINK.finditer(page):
        href = _LITE_HREF.search(link.group("attrs"))
        if not href:
            continue
        snippet = _LITE_SNIPPET.search(page, link.end())
        results.append(
            SearchResult(
                _clean(link.group("title")),
                _real_url(href.group("href")),
                _clean(snippet.group("snap")) if snippet else "",
            )
        )
        if len(results) >= MAX_RESULTS:
            break
    return results


def is_blocked_page(page: str) -> bool:
    """True when a page looks like a bot challenge or block page, not results."""
    return bool(_BLOCKED.search(page))


def _fetch(request: urllib.request.Request, timeout: float) -> str:
    """Response body; raises on HTTP errors and on non-200 statuses like 202."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URLs
            status = response.status
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise SearchFailure(f"HTTP {exc.code}") from exc
    if status != 200:
        raise SearchFailure(f"HTTP {status}")
    return body


def _engine_results(page: str, parse) -> list[SearchResult]:
    """Parsed results, or a failure when a zero-result page is really a block page."""
    results = parse(page)
    if not results and is_blocked_page(page):
        raise SearchFailure("blocked/challenge page")
    return results


def _browser_headers() -> dict[str, str]:
    """HTML engines only answer the browser UA; "Mozilla/5.0 ... Voxa" gets the anomaly page."""
    return {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.5",
    }


def _search_ddg_html(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    data = urllib.parse.urlencode({"q": query}).encode()
    request = urllib.request.Request(SEARCH_URL, data=data, headers=_browser_headers())
    return _engine_results(_fetch(request, timeout), parse_results)


def _parse_ddg_lite(page: str) -> list[SearchResult]:
    """lite/ markup. The (older) regex here needed href AFTER the class attribute; the real
    lite/ page writes the href first, so this delegates to the tolerant parse from issue #130."""
    return parse_lite_results(page)


def _search_ddg_lite(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    data = urllib.parse.urlencode({"q": query, "kl": "us-en"}).encode()
    request = urllib.request.Request(LITE_URL, data=data, headers=_browser_headers())
    return _engine_results(_fetch(request, timeout), _parse_ddg_lite)


def _parse_brave(page: str) -> list[SearchResult]:
    results: list[SearchResult] = []
    for block in re.finditer(r'<div class="snippet[^"]*"[^>]*>(.*?)(?=<div class="snippet|\Z)', page, re.S):
        chunk = block.group(1)
        link = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', chunk, re.S)
        if not link:
            continue
        snippet = re.search(r'<div class="desc"[^>]*>(.*?)</div>', chunk, re.S)
        results.append(
            SearchResult(_clean(link.group(2)), _real_url(link.group(1)), _clean(snippet.group(1)) if snippet else "")
        )
        if len(results) >= MAX_RESULTS:
            break
    return results


def _search_brave(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    request = urllib.request.Request(
        f"{BRAVE_URL}?{urllib.parse.urlencode({'q': query, 'source': 'web'})}",
        headers={"User-Agent": BROWSER_UA, "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.5"},
    )
    return _engine_results(_fetch(request, timeout), _parse_brave)


def _bing_real_url(href: str) -> str:
    """Bing's ck/a redirect carries the target URL base64'd after a 2-char prefix.

    The u= value is raw (URL-safe) base64 and its padding "=" is not escaped, so
    parse_qs truncates it at the first embedded "="; match the whole value.
    """
    href = html.unescape(href)
    if "bing.com/ck/a" not in href:
        return href
    match = re.search(r"(?:[?&])u=([^&]+)", urllib.parse.urlparse(href).query)
    if not match:
        return href
    encoded = match.group(1)
    candidate = encoded[2:] if encoded.startswith("a") and len(encoded) > 2 else encoded
    candidate = candidate.replace("-", "+").replace("_", "/")
    try:
        padded = candidate + "=" * (-len(candidate) % 4)
        target = base64.b64decode(padded).decode("utf-8", "replace")
    except (ValueError, UnicodeError):
        return href
    return target if target.startswith(("http://", "https://")) else href


def _parse_bing(page: str) -> list[SearchResult]:
    results: list[SearchResult] = []
    for block in re.finditer(r'<li class="b_algo"[^>]*>(.*?)(?=<li class="b_algo"|\Z)', page, re.S):
        chunk = block.group(1)
        link = re.search(r"<h2[^>]*>\s*<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>", chunk, re.S)
        if not link:
            continue
        snippet = re.search(r"<p[^>]*>(.*?)</p>", chunk, re.S)
        results.append(
            SearchResult(_clean(link.group(2)), _bing_real_url(link.group(1)), _clean(snippet.group(1)) if snippet else "")
        )
        if len(results) >= MAX_RESULTS:
            break
    return results


def _search_bing(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    request = urllib.request.Request(
        f"{BING_URL}?{urllib.parse.urlencode({'q': query})}",
        headers=_browser_headers(),
    )
    return _engine_results(_fetch(request, timeout), _parse_bing)


def _wiki_summary(title: str, timeout: float) -> str:
    request = urllib.request.Request(
        f"{WIKI_SUMMARY_URL}{urllib.parse.quote(title, safe='')}", headers={"User-Agent": API_UA, "Accept": "application/json"}
    )
    data = json.loads(_fetch(request, timeout))
    return data.get("extract") or data.get("description") or ""


_WIKI_STRIP = re.compile(
    r"^(?:what|whats|who|whose|how|why|when|where|which|tell|explain|describe|give|"
    r"is|are|was|were|the|a|an|do|does|did|can|could|you|i|me|my|please|please|"
    r"everything|all|know|about|much|many|some|would|should|died|won|made|get|got)\b[\s?!.]*",
    re.IGNORECASE,
)
WIKI_API_URL = "https://en.wikipedia.org/w/api.php"


def _wiki_query(query: str) -> str:
    """Drop question words: Wikipedia search ranks content words much better."""
    cleaned = query
    while True:
        stripped = _WIKI_STRIP.sub("", cleaned).lstrip()
        if stripped == cleaned or not stripped:
            break
        cleaned = stripped
    return cleaned or query


def _wiki_opensearch(query: str, timeout: float) -> list[tuple[str, str]]:
    """(title, description) pairs from the REST prefix search."""
    request = urllib.request.Request(
        f"{WIKI_SEARCH_URL}?{urllib.parse.urlencode({'q': query, 'limit': MAX_RESULTS})}",
        headers={"User-Agent": API_UA, "Accept": "application/json"},
    )
    pages = [
        (page.get("title", ""), page.get("description") or "")
        for page in json.loads(_fetch(request, timeout)).get("pages", [])
    ]
    return [page for page in pages if page[0]][:MAX_RESULTS]


_WEAK_VERBS = re.compile(r"\b(?:died|won|made|got|get|know|much|many)\b", re.IGNORECASE)


def _wiki_fulltext(query: str, timeout: float, relevant_to: str = "") -> list[tuple[str, str]]:
    """(title, snippet) pairs from the MediaWiki full-text search API.

    A question verb ("died") can dominate the ranking, so when the first pass
    holds nothing that answers the question, retry with the verbs removed.
    """
    attempts = [query]
    loose = re.sub(r"\s+", " ", _WEAK_VERBS.sub("", query)).strip()
    if loose and loose != query:
        attempts.append(loose)
    pairs: list[tuple[str, str]] = []
    for attempt in attempts:
        params = {"action": "query", "list": "search", "format": "json", "srlimit": MAX_RESULTS, "srsearch": attempt}
        request = urllib.request.Request(f"{WIKI_API_URL}?{urllib.parse.urlencode(params)}", headers={"User-Agent": API_UA, "Accept": "application/json"})
        hits = json.loads(_fetch(request, timeout)).get("query", {}).get("search", [])
        pairs = [(hit.get("title", ""), _clean(hit.get("snippet", ""))) for hit in hits if hit.get("title")]
        if not relevant_to or any(is_relevant(relevant_to, SearchResult(title, "", snippet)) for title, snippet in pairs):
            return pairs[:MAX_RESULTS]
    return pairs[:MAX_RESULTS]


def _search_wikipedia_pages(query: str, timeout: float, deadline: float, fetcher) -> list[SearchResult]:
    pages = fetcher(_wiki_query(query), timeout)
    results: list[SearchResult] = []
    for number, (title, description) in enumerate(pages[:MAX_RESULTS]):
        results.append(SearchResult(title, f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}", description))
        if number < WIKI_SUMMARY_PAGES and time.monotonic() < deadline:
            try:
                extract = _wiki_summary(title, min(timeout, max(0.1, deadline - time.monotonic())))
            except Exception:  # noqa: BLE001 - no summary, keep the search-result description
                extract = ""
            if extract:
                results[-1] = SearchResult(results[-1].title, results[-1].url, extract)
        if len(results) >= MAX_RESULTS:
            break
    return results


def _weather_answer(query: str, timeout: float) -> SearchResult:
    """Current conditions from wttr.in's JSON endpoint for the city in the question."""
    match = _CITY.search(query) or _WEATHER_CITY.search(query)
    city = match.group(1).strip() if match else ""
    request = urllib.request.Request(
        f"{WTTR_URL}{urllib.parse.quote(city)}?format=j1",
        headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
    )
    data = json.loads(_fetch(request, timeout))
    current = data["current_condition"][0]
    area = ((data.get("nearest_area") or [{}])[0].get("areaName") or [{}])[0].get("value", "")
    name = (city or area).title() or "your area"
    desc = (current.get("weatherDesc") or [{}])[0].get("value", "").lower()
    snippet = f"{name}: {desc}, {current['temp_C']}°C ({current['temp_F']}°F)"
    return SearchResult(f"Weather in {name}", f"{WTTR_URL}{urllib.parse.quote(name.replace(' ', '_'))}", snippet)


def _coin_answer(query: str, timeout: float) -> SearchResult:
    """CoinGecko spot price for a coin named in the question."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    coin = next((name for name in _COINS if name in words), None)
    if not coin:
        raise SearchFailure(f"no coin in {query!r}")
    params = {"ids": _COINS[coin], "vs_currencies": ["usd"]}
    request = urllib.request.Request(
        f"{COINGECKO_PRICE_URL}?{urllib.parse.urlencode(params, doseq=True)}",
        headers={"User-Agent": API_UA, "Accept": "application/json"},
    )
    data = json.loads(_fetch(request, timeout))
    price = next(iter(data.values()), {}).get("usd")
    if price is None:
        raise SearchFailure("no USD price")
    return SearchResult(
        f"{coin.title()} price",
        f"https://www.coingecko.com/en/coins/{_COINS[coin]}",
        f"{coin.title()} is worth ${price:,.2f} USD (CoinGecko, latest price).",
    )


def _clock_answer(query: str) -> SearchResult:
    """The local clock; no engine knows the user's timezone."""
    now = time.localtime()
    stamp = time.strftime("%H:%M on %A %d %B %Y", now)
    return SearchResult("Current time", "local-clock", f"It is {stamp} in your local time zone.")


# vb07 (#116): how old something is answers in the lead of the Wikipedia article;
# engine snippets cut the fact out before the number. (Distances and heights stay
# with the engines: their snippets already carry them and the wiki lead varies.)
_MEAS_ASK = re.compile(
    r"^\s*how\s+(?:old|long)\s+(?:is|are|was|were)\s+(?:the\s+)?",
    re.IGNORECASE,
)


def _measurement_answer(query: str, timeout: float) -> SearchResult | None:
    """The wiki lead for a measurement question's subject, when one answers it."""
    entity = _MEAS_ASK.sub("", query, count=1).strip(" ?!.:,;")
    if len(entity) < 3:
        return None
    for title, _ in _wiki_fulltext(entity, timeout)[:WIKI_SUMMARY_PAGES]:
        try:
            extract = _wiki_summary(title, min(timeout, 2.0))
        except Exception:  # noqa: BLE001 - no summary from this page, try the next
            continue
        if not extract:
            continue
        answer = SearchResult(
            title,
            f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            extract,
        )
        if is_relevant(query, answer):
            return answer
    return None


def _direct_results(query: str, deadline: float) -> tuple[list[SearchResult], str] | None:
    """Engine-free answers for weather, crypto prices and time/date, or None."""
    remaining = deadline - time.monotonic()
    timeout = min(remaining, DIRECT_TIMEOUT_SECONDS)
    if timeout <= 0:
        return None
    try:
        if _WEATHER.search(query):
            return [_weather_answer(query, timeout)], "wttr.in"
        if _CLOCK.search(query):
            return [_clock_answer(query)], "clock"
        if _MEAS_ASK.match(query):
            answer = _measurement_answer(query, timeout)
            if answer is not None:
                return [answer], "wikipedia"
        words = set(re.findall(r"[a-z]+", query.lower()))
        if any(name in words for name in _COINS):
            return [_coin_answer(query, timeout)], "coingecko"
    except (SearchFailure, OSError, ValueError, KeyError, IndexError):
        return None
    return None


def _key_terms(query: str) -> set[str]:
    """Words the answer must contain: capitalised words, else non-common words."""
    words = re.findall(r"[a-z][\w'\u2019-]*", query.lower(), flags=re.IGNORECASE)
    words = [w.strip("'") for w in words if len(w) > 2]
    capital = [w for w in re.findall(r"\b[A-Z][\w'\u2019-]+", query) if len(w) > 2]
    terms = {w.lower() for w in capital if w.lower() not in COMMON_WORDS}
    if terms:
        return terms
    return {
        w
        for w in words
        if w not in COMMON_WORDS and w not in _WEAK_WORDS and not any(c.isdigit() for c in w)
    }


# Question verbs that carry no entity: never required inside an answer.
_WEAK_WORDS = frozenset(
    "what whats who whose how why when where which tell explain describe give "
    "everything all know much many some would should died won made get got".split()
)


def _stem_match(word: str, term: str) -> bool:
    """Same word, or one a strict prefix of the other sharing >= 6 letters
    (Mongolian/Mongolians): mere look-alikes (space/spaced) stay rejected."""
    if word == term:
        return True
    shorter, longer = sorted((word, term), key=len)
    return len(shorter) >= 6 and longer.startswith(shorter)


def is_relevant(query: str, result: SearchResult) -> bool:
    """True when title, snippet and URL together carry every key word of the question."""
    terms = _key_terms(query)
    if not terms:
        return True
    words = set(re.findall(r"[a-z0-9]+", f"{result.title} {result.url} {result.snippet}".lower()))
    return all(any(_stem_match(word, term) for word in words) for term in terms)


def _search_wikipedia(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    return _search_wikipedia_pages(query, timeout, deadline, _wiki_opensearch)


def _search_wikipedia_fulltext(query: str, timeout: float, deadline: float) -> list[SearchResult]:
    """Full-text fallback: opensearch ranks titles, so questions phrased with
    words that appear in the body ("Mongolians died ...") miss the right page."""
    return _search_wikipedia_pages(query, timeout, deadline, lambda q, t: _wiki_fulltext(q, t, relevant_to=query))


_BACKENDS = (
    ("duckduckgo-html", _search_ddg_html),
    ("duckduckgo-lite", _search_ddg_lite),
    ("bing", _search_bing),
    ("brave", _search_brave),
    ("wikipedia", _search_wikipedia),
    ("wikipedia-fulltext", _search_wikipedia_fulltext),
)


def search_with_backend(query: str) -> tuple[list[SearchResult], str]:
    """First non-empty result set across backends, tried in order within 4 s.

    Weather, crypto and time/date questions answer directly first. Cascade
    results stay in only when relevant (see is_relevant); all-irrelevant pages
    read as "found nothing" rather than producing a wrong answer.
    """
    deadline = time.monotonic() + TOTAL_BUDGET_SECONDS
    direct = _direct_results(query, deadline)
    if direct is not None:
        return direct
    errors: list[str] = []
    clean_empty = False
    for name, backend in _BACKENDS:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if _circuit_open.get(name, 0.0) > time.monotonic():
            continue
        try:
            results = backend(query, min(remaining, PER_BACKEND_SECONDS), deadline)
        except SearchFailure as exc:
            errors.append(f"{name}: {exc}")
            if "429" in str(exc):
                _circuit_open[name] = time.monotonic() + CIRCUIT_OPEN_SECONDS
            continue
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
            if isinstance(exc, (TimeoutError, ConnectionError)) or isinstance(getattr(exc, "reason", None), (TimeoutError, ConnectionError)):
                _circuit_open[name] = time.monotonic() + CIRCUIT_OPEN_SECONDS
            continue
        relevant = [result for result in results if is_relevant(query, result)]
        if relevant:
            return relevant, name
        clean_empty = True
    if clean_empty or not errors:
        return [], ""
    raise AllBackendsFailed("; ".join(errors))


def search(query: str) -> list[SearchResult]:
    """Results for the query; raises AllBackendsFailed when every backend failed."""
    return search_with_backend(query)[0]


def _site(url: str) -> str:
    """Site name for a result URL: the host without a leading www."""
    host = urllib.parse.urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def format_for_prompt(
    query: str,
    results: list[SearchResult],
    today: date | None = None,
) -> str:
    """Instruction first, then numbered results, today's date, question last."""
    current_date = today or date.today()
    lines = [
        "Answer ONLY from these search results. Do not add facts from memory. "
        "Lead with one direct sentence that answers the question — at most 25 words — "
        "then name the source if useful."
    ]
    for number, item in enumerate(results[:MAX_RESULTS], 1):
        lines.append(
            f"{number}. {strip_footnote_markers(item.title)} — "
            f"{strip_footnote_markers(item.snippet)[:300]} ({item.url})"
        )
    lines.append(f"Today is {current_date.day} {current_date.strftime('%B %Y')}.")
    lines.append(f"Question: {query}")
    return "\n".join(lines)


def source_line(results: list[SearchResult]) -> str:
    """Display-only 'Source:' line for the first result, empty when there are none."""
    if not results:
        return ""
    return f"Source: {_site(results[0].url)}"


_GROUNDED_OVERLAP = 0.3
_GROUNDED_LEAD_WORDS = 25
_GROUNDED_KEEP_SENTENCES = 2
_GROUNDED_KEEP_WORDS = 45
# Grounding uses the same common words, but keeps the meaningful phrase "bubble sort".
_STOPWORDS = COMMON_WORDS - {"bubble", "sort"}


def _content_words(text: str) -> set[str]:
    """Lower-case content words: numbers count, stop words are dropped."""
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in _STOPWORDS}


def _sentences(text: str) -> list[str]:
    """Split into trimmed sentences on terminal punctuation."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _trim_words(text: str, limit: int) -> str:
    words = text.split()
    return " ".join(words[:limit])


def grounded_answer(reply: str, results: list[SearchResult], query: str) -> str:
    """Keep a faithful reply (shortened); replace an ungrounded one with snippets."""
    if not results or not reply.strip():
        return reply
    reply_words = _content_words(reply)
    source_text = " ".join(f"{item.title} {item.snippet}" for item in results)
    source_words = _content_words(source_text)
    overlap = len(reply_words & source_words) / len(reply_words) if reply_words else 1.0
    reply_numbers = set(re.findall(r"\d+", reply))
    source_numbers = set(re.findall(r"\d+", source_text))
    ungrounded = overlap < _GROUNDED_OVERLAP or bool(reply_numbers - source_numbers)
    if not ungrounded:
        kept = " ".join(_sentences(reply)[:_GROUNDED_KEEP_SENTENCES])
        return strip_footnote_markers(_trim_words(kept, _GROUNDED_KEEP_WORDS))
    query_words = _content_words(query)
    scored: list[tuple[int, str, str]] = []
    for item in results:
        site = _site(item.url)
        for sentence in _sentences(item.snippet):
            score = len(_content_words(sentence) & query_words)
            scored.append((score, sentence, site))
    scored.sort(key=lambda entry: -entry[0])
    # vfix9: the lead is one direct sentence (rc9 read a 40-word snippet that never
    # answered the question); the source follows it.
    chosen = [entry for entry in scored if entry[0] > 0][:1] or scored[:1]
    text = _trim_words(chosen[0][1], _GROUNDED_LEAD_WORDS)
    return strip_footnote_markers(f"{text} — from {chosen[0][2]}")


def search_record_fields(query: str, results: list[SearchResult], failed: bool) -> dict:
    """Action-log fields for a request that attempted a web search."""
    if failed:
        return {"route": "model", "args": None, "detail": "web search failed"}
    if not results:
        return {"route": "model", "args": None, "detail": "web search found nothing"}
    first = results[0].title[:80]
    return {"route": "search", "args": {"query": query}, "detail": f"{len(results)} results: {first}"}
