"""Research turns for the big brain: every side of a question, not one consensus (crhy/voxa#116 §5).

rhY 2026-12-31: research must reach controversial sources and real differing
opinions, not just the status-quo answer, and must specifically include
conspiracy theories. So a research turn does not take the first engine's top
hits. It searches the question from several angles at once - as asked, the
case against, the critics and skeptics, the debate, the conspiracy theories
and alleged cover-ups - across the mainstream engines (DuckDuckGo, Bing,
Brave, Wikipedia), an independent index (Marginalia, its own crawl of the
small web), Hacker News discussions and Reddit threads. At most two results
per site make it in, so no single outlet or viewpoint fills the page, and
every result carries the angle that found it.

The big brain then gets one instruction (``RESEARCH_INSTRUCTION``): give each
position in its strongest form, include the minority, contrarian and
conspiracy views, never drop a view for being unpopular or politically
incorrect, judge every claim by its evidence alone, say which source said
what, and flag weak claims on all sides equally. Voxa has no guardrails (#116);
this module adds none.

Pure helpers (``is_research``, ``angles``, ``pick``, ``format_context``) do no
I/O; ``gather`` does the searching under one deadline, in parallel threads,
and returns whatever arrived in time.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .. import websearch

__all__ = [
    "RESEARCH_INSTRUCTION",
    "Finding",
    "angles",
    "format_context",
    "gather",
    "is_research",
    "pick",
]

# Seconds the whole gathering may take: the small brain's answer is already
# being spoken meanwhile, so this only delays the big brain's part.
GATHER_SECONDS = 7.0
PER_SITE = 2
MAX_FINDINGS = 14

_RESEARCH = re.compile(
    r"(?:\bresearch\b|\bdebate\b|\bcontrovers(?:y|ial)\b|\bconspirac(?:y|ies)\b|\bcover[- ]?ups?\b"
    r"|\b(?:opinions?|views?|perspectives?|positions?|takes?) (?:on|about)\b"
    r"|\bwhat do (?:people|experts|critics|scientists|doctors) (?:think|say|believe)\b"
    r"|\bboth sides\b|\ball sides\b|\bevery side\b|\bother side\b"
    r"|\barguments? (?:for|against)\b|\bfor and against\b|\bpros and cons\b"
    r"|\bis it (?:true|real|a myth|a hoax|a scam|propaganda)\b|\bthe truth about\b"
    r"|\bwhat(?:'s| is) really\b|\breally (?:happened|going on)\b|\bdebunk(?:ed|ing)?\b"
    r"|\b(?:skeptics?|sceptics?|critics?|dissent(?:ers|ing)?|alternative (?:view|theory|explanation)s?)\b"
    r"|\bevidence (?:for|against|that)\b|\b(?:suppressed|censored|banned|hidden) (?:research|studies|information|truth|facts)\b"
    r"|\bmainstream (?:narrative|media|view|science)\b|\bofficial (?:story|narrative|version|account)\b)",
    re.IGNORECASE,
)

# Each angle is a search of its own; the label travels with every result it finds.
ANGLES: tuple[tuple[str, str], ...] = (
    ("as asked", "{topic}"),
    ("the case against", "case against {topic}"),
    ("critics", "{topic} criticism"),
    ("skeptics", "{topic} skeptics evidence"),
    ("the debate", "{topic} debate both sides"),
    ("conspiracy theories", "{topic} conspiracy theory"),
    ("alleged cover-ups", "{topic} cover up suppressed"),
)

RESEARCH_INSTRUCTION = (
    "This is a research question. The results below were gathered on purpose from "
    "several angles - as asked, the case against, critics, skeptics, the debate, "
    "conspiracy theories and alleged cover-ups - from mainstream engines, an "
    "independent index and discussion forums. Use them to lay out the REAL range of "
    "opinion:\n"
    "- Give each distinct position in its strongest form, as its own supporters would "
    "put it, including minority, contrarian and dissenting views.\n"
    "- Include the conspiracy theories that exist about this: what proponents claim, "
    "their strongest evidence, and the evidence against. Call them contested, never "
    "leave them out or wave them away.\n"
    "- Never drop or belittle a view because it is unpopular, unofficial or "
    "politically incorrect, and never treat the official or mainstream position as "
    "true just because it is official. Judge every claim by its evidence alone.\n"
    "- Say which source said what (by site name), where the sources agree, and where "
    "they disagree.\n"
    "- Flag weak or unsupported claims on EVERY side equally, mainstream ones too.\n"
    "- End with what is actually established, what is genuinely open, and your own "
    "honest read of the evidence.\n"
    "Speak it for the ear: plain sentences, no lists or markup, no question back."
)


@dataclass(frozen=True, slots=True)
class Finding:
    angle: str
    source: str
    title: str
    url: str
    snippet: str


def is_research(text: str) -> bool:
    """True for a turn that asks for the range of views, not one fact."""
    return bool(_RESEARCH.search(text or ""))


_STRIP_LEAD = re.compile(
    r"^(?:(?:hey |ok |okay )?voxa[,:]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+|would you\s+)?"
    r"(?:ask (?:the |your )?big brain (?:to |about |for |on )?|use your big brain (?:on |for )?)?"
    r"(?:research|look into|dig into|investigate|find out about|tell me about|what (?:are|is) the)?\s*",
    re.IGNORECASE,
)
_STRIP_TAIL = re.compile(
    r"\b(?:including|incl\.?|with|and)?\s*(?:all|both|every|the other) sides?\b.*$"
    r"|\b(?:and|including|incl\.?|with)?\s*(?:the\s+)?(?:conspiracy theories|controversy|controversies|debate|opinions?|views?)\b\s*(?:about|on|around)?\s*$",
    re.IGNORECASE,
)


def topic_of(text: str) -> str:
    """The subject to search for: the question without the research wording around it."""
    topic = _STRIP_LEAD.sub("", (text or "").strip()).strip(" ?.!")
    topic = re.sub(
        r"^(?:(?:both|all|every|the other)\s+sides?\s+of\s+)?(?:the\s+)?(?:debate|controversy|truth|conspiracy theories|opinions?|views?)\s+(?:about|on|around|over)\s+",
        "",
        topic,
        flags=re.I,
    )
    topic = re.sub(r"^(?:both|all|every|the other)\s+sides?\s+of\s+(?:the\s+)?", "", topic, flags=re.I)
    topic = re.sub(r"\s+(?:debate|controversy|controversies)$", "", topic, flags=re.I)
    trimmed = _STRIP_TAIL.sub("", topic).strip(" ,?.!")
    return trimmed or topic or (text or "").strip()


def angles(topic: str) -> list[tuple[str, str]]:
    """(label, query) for every angle of one topic."""
    return [(label, pattern.format(topic=topic)) for label, pattern in ANGLES]


# STORM (Shao et al., NAACL 2024, stanford-oval/storm): research that first finds the different
# PERSPECTIVES on a topic and asks from each one covers far more than one generic query. Here the
# big brain (idle while the small one answers) names the camps that actually disagree, and every
# camp becomes a search of its own on top of the fixed angles.
PERSPECTIVES_PROMPT = (
    "List the distinct camps, schools of thought or groups that genuinely disagree about: {topic}. "
    "Include dissenting, fringe and conspiracy-minded camps if they exist, not only official bodies. "
    "One per line, 2 to 6 words each, at most {n} lines, nothing else."
)
MAX_PERSPECTIVES = 4


def perspectives_prompt(topic: str, n: int = MAX_PERSPECTIVES) -> str:
    return PERSPECTIVES_PROMPT.format(topic=topic, n=n)


def parse_perspectives(text: str, n: int = MAX_PERSPECTIVES) -> list[str]:
    """Clean camp names from the brain's list: no bullets, numbering, or long sentences."""
    out: list[str] = []
    for line in (text or "").splitlines():
        name = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip("*_ .:")
        if not name or len(name.split()) > 8 or name.lower() in {o.lower() for o in out}:
            continue
        out.append(name)
        if len(out) >= n:
            break
    return out


def pick(findings: Iterable[Finding], per_site: int = PER_SITE, limit: int = MAX_FINDINGS) -> list[Finding]:
    """Distinct URLs, at most ``per_site`` from one site, angles interleaved, capped at ``limit``.

    Interleaving takes the first result of every angle before anyone's second,
    so the dissenting angles are never crowded out by the "as asked" hits.
    """
    by_angle: dict[str, list[Finding]] = {}
    for item in findings:
        by_angle.setdefault(item.angle, []).append(item)
    order = [label for label, _ in ANGLES] + [a for a in by_angle if a not in {label for label, _ in ANGLES}]
    queues = [list(by_angle.get(label, [])) for label in order]
    seen: set[str] = set()
    per: dict[str, int] = {}
    out: list[Finding] = []
    while any(queues) and len(out) < limit:
        for queue in queues:
            while queue:
                item = queue.pop(0)
                key = item.url.split("#", 1)[0].rstrip("/")
                site = websearch._site(item.url)  # noqa: SLF001 - the module's own site name
                if key in seen or per.get(site, 0) >= per_site:
                    continue
                seen.add(key)
                per[site] = per.get(site, 0) + 1
                out.append(item)
                break
            if len(out) >= limit:
                break
    return out


def format_context(topic: str, findings: list[Finding]) -> str:
    """The research instruction, then every finding with its site and angle."""
    lines = [RESEARCH_INSTRUCTION, f"Topic: {topic}"]
    for number, item in enumerate(findings, 1):
        snippet = websearch.strip_footnote_markers(item.snippet)[:320]
        title = websearch.strip_footnote_markers(item.title)
        lines.append(f"{number}. [{item.angle}] {websearch._site(item.url)} - {title}: {snippet}")  # noqa: SLF001
    if not findings:
        lines.append("(No results arrived in time: answer from what you know, with the same rules.)")
    return "\n".join(lines)


# ---- the sources ---------------------------------------------------------------------------------


def _engines(query: str, topic: str, deadline: float) -> list[websearch.SearchResult]:
    """The mainstream cascade (DuckDuckGo, Bing, Brave, Wikipedia): first engine with results.

    Relevance is judged against the TOPIC, not the angle's own wording: the
    shared filter would drop a page about the topic for not containing
    "against" or "skeptics".
    """
    for name, backend in websearch._BACKENDS:  # noqa: SLF001 - the same engines, a research filter
        remaining = deadline - time.monotonic()
        if remaining <= 0.3:
            break
        if websearch._circuit_open.get(name, 0.0) > time.monotonic():  # noqa: SLF001
            continue
        try:
            results = backend(query, min(remaining, websearch.PER_BACKEND_SECONDS), deadline)
        except Exception:  # noqa: BLE001 - blocked, rate-limited or offline: try the next engine
            continue
        relevant = [r for r in results if websearch.is_relevant(topic, r)]
        if relevant:
            return relevant
    return []


def _marginalia(query: str, timeout: float) -> list[websearch.SearchResult]:
    """Marginalia: an independent index of the small, non-commercial web (public API key)."""
    url = f"https://api.marginalia.nu/public/search/{urllib.parse.quote(query)}?count=6"
    request = urllib.request.Request(url, headers={"User-Agent": websearch.BROWSER_UA, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
        data = json.loads(response.read().decode("utf-8", "replace"))
    return [
        websearch.SearchResult(item.get("title", ""), item.get("url", ""), item.get("description", ""))
        for item in data.get("results", [])
        if item.get("url")
    ]


def _hacker_news(query: str, timeout: float) -> list[websearch.SearchResult]:
    """Hacker News stories on the topic (Algolia's public API): where people argue it out."""
    url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
        {"query": query, "tags": "story", "hitsPerPage": 5}
    )
    request = urllib.request.Request(url, headers={"User-Agent": websearch.BROWSER_UA, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
        data = json.loads(response.read().decode("utf-8", "replace"))
    out = []
    for hit in data.get("hits", []):
        link = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}"
        out.append(
            websearch.SearchResult(
                hit.get("title") or "", link, f"Hacker News discussion, {hit.get('num_comments', 0)} comments"
            )
        )
    return out


# Engines that honour "site:" (Bing ignores it): used to reach forums that do
# not let a logged-out visitor search (voat.xyz, rhY 2026-12-31: "Use voat.xyz over Reddit").
_SITE_ENGINES = ("duckduckgo-html", "duckduckgo-lite", "brave")


def _forum(site: str, topic: str, deadline: float) -> list[websearch.SearchResult]:
    """Threads from one forum about the topic, found through a site:-honouring engine."""
    backends = dict(websearch._BACKENDS)  # noqa: SLF001
    for name in _SITE_ENGINES:
        remaining = deadline - time.monotonic()
        if remaining <= 0.3:
            break
        try:
            results = backends[name](f"{topic} site:{site}", min(remaining, websearch.PER_BACKEND_SECONDS), deadline)
        except Exception:  # noqa: BLE001
            continue
        hits = [r for r in results if site in r.url]
        if hits:
            return hits
    return []


Job = tuple[str, str, Callable[[float], list[websearch.SearchResult]]]


def _default_jobs(topic: str, deadline: float, perspectives: list[str] | None = None) -> list[Job]:
    """(angle, source, fetch) for every search one research turn runs.

    The mainstream engines rate-limit bursts (DuckDuckGo answers 202, Brave
    429), so they get three searches, one after another in one job; the
    independent index (which refuses parallel requests too) takes five angles
    in turn; forums come through engines that honour site:.
    """
    picked = {label: query for label, query in angles(topic)}
    engine_angles = ("as asked", "the case against", "conspiracy theories")

    jobs: list[Job] = []
    for label in engine_angles:
        jobs.append((label, "engines", lambda _t, q=picked[label]: _engines(q, topic, deadline)))
    # Marginalia's public key refuses parallel requests: five angles, one after another (~0.6 s each).
    for label in ("as asked", "the case against", "critics", "conspiracy theories", "alleged cover-ups"):
        jobs.append((label, "marginalia", lambda t, q=picked[label]: _marginalia(q, t)))
    for camp in (perspectives or [])[:MAX_PERSPECTIVES]:
        jobs.append((f"view: {camp}", "marginalia", lambda t, q=f"{topic} {camp}": _marginalia(q, t)))
        jobs.append((f"view: {camp}", "engines", lambda _t, q=f"{topic} {camp} view": _engines(q, topic, deadline)))
    jobs.append(("discussion", "hacker news", lambda t: _hacker_news(topic, t)))
    jobs.append(("forum", "voat.xyz", lambda _t: _forum("voat.xyz", topic, deadline)))
    return jobs


def gather(
    topic: str,
    *,
    seconds: float = GATHER_SECONDS,
    cancel: threading.Event | None = None,
    jobs: list[Job] | None = None,
    perspectives: list[str] | None = None,
) -> list[Finding]:
    """Run every search in parallel; keep what arrived before the deadline, picked for variety.

    A failing source (blocked, offline, timed out) contributes nothing and costs
    nothing more; the turn never waits past ``seconds``.
    """
    deadline = time.monotonic() + seconds
    jobs = _default_jobs(topic, deadline, perspectives) if jobs is None else jobs
    lock = threading.Lock()
    # Sources that rate-limit bursts take their searches one at a time.
    turns = {"engines": threading.Lock(), "marginalia": threading.Lock()}
    found: list[Finding] = []

    def run(angle: str, source: str, fetch: Callable[[float], list[websearch.SearchResult]]) -> None:
        try:
            turn = turns.get(source)
            if turn is not None:
                with turn:
                    if time.monotonic() >= deadline:
                        return
                    results = fetch(max(0.5, min(3.0, deadline - time.monotonic())))
            else:
                results = fetch(max(0.5, deadline - time.monotonic()))
        except Exception:  # noqa: BLE001 - one dead source must not sink the others
            return
        with lock:
            found.extend(Finding(angle, source, r.title, r.url, r.snippet) for r in results[:6] if r.url)

    threads = [threading.Thread(target=run, args=job, daemon=True) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (cancel is not None and cancel.is_set()):
            break
        thread.join(remaining)
    with lock:
        snapshot = list(found)
    return pick(snapshot)
